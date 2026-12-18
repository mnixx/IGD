"""Greedy guide--suppress decoding for a single prompt."""

import torch
import torch.nn.functional as F
from transformers import GenerationConfig
from transformers.generation.configuration_utils import GenerationMode
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import StoppingCriteriaList


@torch.no_grad()
def _prepare_generation_bits(model, input_ids, attention_mask, generation_config):
    # Prepare generation state, falling back to uncached decoding if cache setup fails.
    validate_model_class = getattr(model, "_validate_model_class", None)
    if callable(validate_model_class):
        validate_model_class()

    generation_config, model_kwargs = model._prepare_generation_config(generation_config)
    model._validate_model_kwargs(model_kwargs.copy())
    if generation_config.max_new_tokens is not None:
        generation_config.max_length = input_ids.shape[-1] + generation_config.max_new_tokens
    model_kwargs["attention_mask"] = attention_mask

    try:
        model._prepare_special_tokens(generation_config, True, device=input_ids.device)
    except Exception:
        pass

    logits_processor = model._get_logits_processor(
        generation_config=generation_config,
        input_ids_seq_length=input_ids.shape[-1],
        encoder_input_ids=input_ids,
        prefix_allowed_tokens_fn=None,
        logits_processor=LogitsProcessorList(),
        device=input_ids.device,
        model_kwargs=model_kwargs,
        negative_prompt_ids=None,
        negative_prompt_attention_mask=None,
    )
    stopping_criteria = model._get_stopping_criteria(
        generation_config=generation_config,
        stopping_criteria=StoppingCriteriaList(),
        tokenizer=None,
    )

    if "past_key_values" not in model_kwargs:
        try:
            model._prepare_cache_for_generation(
                generation_config=generation_config,
                model_kwargs=model_kwargs,
                generation_mode=GenerationMode.GREEDY_SEARCH,
                batch_size=input_ids.shape[0],
                max_cache_length=generation_config.max_length,
            )
        except Exception:
            model_kwargs["use_cache"] = False

    try:
        model_kwargs = model._get_initial_cache_position(input_ids.shape[-1], input_ids.device, model_kwargs)
    except Exception:
        pass
    if model_kwargs.get("cache_position") is None:
        model_kwargs["cache_position"] = torch.arange(input_ids.shape[-1], device=input_ids.device, dtype=torch.long)

    return logits_processor, stopping_criteria, model_kwargs


def _get_lm_head(model):
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise ValueError("Cannot find the output embedding head.")
    return lm_head


def _layer_logits_last_token(model, hidden_states, layer_idx):
    # hidden_states[0] is the embedding output; layer_idx is zero-based.
    hidden = hidden_states[layer_idx + 1]
    if hidden.shape[0] != 1:
        raise ValueError("This decoder supports one prompt at a time.")
    last_hidden = hidden[:, -1, :]
    # Project the intermediate state directly, without final normalization.
    return _get_lm_head(model)(last_hidden).float()


@torch.no_grad()
def guided_generate(model, tokenizer, prompt, guide_layer, suppress_layer, strength,
                    max_new_tokens=50, use_logsoftmax=True):
    """Generate one response using zero-based guide and suppress layer indices."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive.")

    encoded = tokenizer([prompt], return_tensors="pt", padding=True).to(model.device)
    input_ids = encoded["input_ids"]
    input_len = input_ids.shape[1]
    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    logits_processor, stopping_criteria, model_kwargs = _prepare_generation_bits(
        model, input_ids, encoded["attention_mask"], generation_config
    )

    for _ in range(max_new_tokens):
        model_inputs = model.prepare_inputs_for_generation(input_ids, **model_kwargs)
        output = model(**model_inputs, return_dict=True, output_hidden_states=True)
        final = output.logits[:, -1, :].float()
        guide = _layer_logits_last_token(model, output.hidden_states, guide_layer).to(final.device)
        suppress = _layer_logits_last_token(model, output.hidden_states, suppress_layer).to(final.device)

        # Apply the guide--suppress difference to all vocabulary scores.
        if use_logsoftmax:
            final = F.log_softmax(final, dim=-1)
            guide = F.log_softmax(guide, dim=-1)
            suppress = F.log_softmax(suppress, dim=-1)
        scores = logits_processor(input_ids, final + float(strength) * (guide - suppress))
        next_token = torch.argmax(scores, dim=-1)

        model_kwargs = model._update_model_kwargs_for_generation(
            output, model_kwargs, is_encoder_decoder=model.config.is_encoder_decoder
        )

        input_ids = torch.cat([input_ids, next_token[:, None]], dim=-1)
        if stopping_criteria(input_ids, scores=None):
            break

    return tokenizer.batch_decode(input_ids[:, input_len:], skip_special_tokens=True)[0]
