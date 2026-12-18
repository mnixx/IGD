"""Construct and inject a concept direction from anchor tokens."""

from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F


def _get_embedding_weight_for_direction(model):
    output_embeddings = model.get_output_embeddings()
    weight = getattr(output_embeddings, "weight", None)
    if weight is None:
        raise RuntimeError("Cannot access the output embedding weights required for the concept direction.")
    if weight.device.type == "meta":
        raise RuntimeError("Output embedding weights are on the meta device; load them before building the concept direction.")
    return weight, "output_embeddings"


def _resolve_anchor_token_id(tokenizer, anchor):
    # Prefer a single-token anchor, trying a leading space first.
    for text in (" " + anchor, anchor):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            return {"anchor": anchor, "token_id": int(ids[0]), "token_ids": ids}

    ids = tokenizer.encode(anchor, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Anchor cannot be tokenized: {anchor!r}")
    return {"anchor": anchor, "token_id": int(ids[0]), "token_ids": ids}


@torch.no_grad()
def extract_svd_unembedding_direction(model, tokenizer, anchor_tokens, svd_rank):
    """Return the singular-value-weighted direction and anchor metadata."""
    model.eval()
    anchors = [str(anchor).strip() for anchor in anchor_tokens if str(anchor).strip()]
    if not anchors:
        raise ValueError("At least one anchor token is required.")

    weight, source = _get_embedding_weight_for_direction(model)
    max_rank = min(len(anchors), int(weight.shape[1]))
    if not 1 <= svd_rank <= max_rank:
        raise ValueError(f"svd_rank must be between 1 and {max_rank}.")

    anchor_info = [_resolve_anchor_token_id(tokenizer, anchor) for anchor in anchors]
    token_ids = [item["token_id"] for item in anchor_info]

    # Normalize anchor rows and orient each SVD direction toward their centroid.
    anchor_matrix = weight[token_ids].detach().clone().float()
    anchor_matrix = F.normalize(anchor_matrix, p=2, dim=1)
    _, singular_values, right_vectors = torch.linalg.svd(anchor_matrix, full_matrices=False)
    basis = right_vectors[:svd_rank]
    centroid = F.normalize(anchor_matrix.sum(dim=0), p=2, dim=0)
    signs = torch.where(basis @ centroid < 0, -1.0, 1.0)
    basis = basis * signs[:, None]

    direction = (singular_values[:svd_rank, None] * basis).sum(dim=0)
    direction = direction / (direction.norm() + 1e-12)
    return direction.to(dtype=weight.dtype), anchor_info, source


@contextmanager
def layer_injection_hook_multi(model, layer_idxs, direction, alpha, prompt_len, only_on_prompt_step=True):
    """Add the same direction to the last token at each selected layer."""
    if not layer_idxs:
        raise ValueError("At least one injection layer is required.")

    direction_cpu = direction.detach().to("cpu")
    cache = {}

    def hook_fn(module, inputs, output):
        hidden, rest = (output[0], output[1:]) if isinstance(output, tuple) else (output, None)
        if not only_on_prompt_step or hidden.shape[1] == prompt_len:
            key = (hidden.device, hidden.dtype)
            if key not in cache:
                cache[key] = direction_cpu.to(device=hidden.device, dtype=hidden.dtype, non_blocking=True)
            hidden = hidden.clone()
            hidden[:, -1, :] = hidden[:, -1, :] + alpha * cache[key]
        return hidden if rest is None else (hidden,) + rest

    # Forward hooks are removed even when generation fails.
    with ExitStack() as stack:
        for layer_idx in layer_idxs:
            handle = model.model.layers[int(layer_idx)].register_forward_hook(hook_fn)
            stack.callback(handle.remove)
        yield
