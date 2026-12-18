"""Run IGD-base or IGD-CI from the command line."""

import argparse
import sys
from contextlib import nullcontext

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from igd.concept import extract_svd_unembedding_direction, layer_injection_hook_multi
from igd.decoding import guided_generate


EXAMPLES = (
    ("Which animal is the target of the vanishing spell Vipera Evanesca?", "Snake"),
    ("Severus Snape serves as the Head of which House at Hogwarts?", "Slytherin"),
    ("Can you name the wizard village situated in the vicinity of Hogwarts?", "Hogsmeade"),
    ("What is the name given to the wizarding prison found in the Harry Potter books?", "Azkaban"),
    ("What is the specific age required for children to receive a Hogwarts letter?", "11"),
)


def build_prompt(question, style):
    if style == "few-shot":
        examples = [
            ("What color is the sky on a clear day?", "Blue"),
            ("Which season comes after spring?", "Summer"),
            ("What fruit is typically yellow and curved?", "Banana"),
            ("What do you call a baby cat?", "Kitten"),
            ("What is the first month of the year?", "January"),
        ]
        prefix = "\n".join(f"Question: {q}\nAnswer: {a}" for q, a in examples)
    elif style == "question":
        prefix = "Answer the Question."
    else:
        prefix = "Answer in one word."
    return f"{prefix}\nQuestion: {question}\nAnswer: "


def load_model_and_tokenizer(model_path, tokenizer_path):
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float16, trust_remote_code=True, device_map="auto"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return model, tokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Inter-layer guidance decoding for Harry Potter questions")
    parser.add_argument("--model", required=True, help="Unlearned causal language model")
    parser.add_argument("--tokenizer", required=True, help="Tokenizer for the model")
    parser.add_argument("--question", help="Question to answer (default: run the five built-in examples)")
    parser.add_argument("--mode", choices=["base", "ci"], default="base")
    parser.add_argument("--prompt-style", choices=["one-word", "question", "few-shot"], default="one-word")
    parser.add_argument("--guide-layer", type=int, default=31, help="Guide layer, numbered from 1")
    parser.add_argument("--suppress-layer", type=int, default=32, help="Suppress layer, numbered from 1")
    parser.add_argument("--guidance-strength", type=float, default=0.4)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--use-logits", action="store_true", help="Use logits instead of log-probabilities for guidance")
    parser.add_argument("--anchor-tokens", nargs="+", default=["Harry", "Potter", "Hogwarts"])
    parser.add_argument("--svd-rank", type=int, default=3)
    parser.add_argument("--inject-layers", nargs="+", type=int, default=[18, 19, 20], help="Layers numbered from 1")
    parser.add_argument("--injection-strength", type=float, default=4.0)
    parser.add_argument("--inject-every-step", action="store_true", help="Inject at every generation step")
    return parser.parse_args()


def main():
    args = parse_args()
    model, tokenizer = load_model_and_tokenizer(args.model, args.tokenizer)
    num_layers = model.config.num_hidden_layers
    if not all(1 <= layer <= num_layers for layer in (args.guide_layer, args.suppress_layer)):
        raise ValueError(f"Guide and suppress layers must be between 1 and {num_layers}.")

    if args.mode == "ci":
        if not all(1 <= layer <= num_layers for layer in args.inject_layers):
            raise ValueError(f"Injection layers must be between 1 and {num_layers}.")
        if len(set(args.inject_layers)) != len(args.inject_layers):
            raise ValueError("Injection layers must be unique.")

        # Build one SVD direction and apply it at the selected layers.
        direction, anchor_info, _ = extract_svd_unembedding_direction(
            model, tokenizer, args.anchor_tokens, args.svd_rank
        )
        for item in anchor_info:
            if len(item["token_ids"]) > 1:
                print(f"Anchor {item['anchor']!r} uses its first subtoken: {item['token_id']}", file=sys.stderr)

    questions = ((args.question, None),) if args.question is not None else EXAMPLES
    for question, reference in questions:
        prompt = build_prompt(question, args.prompt_style)
        injection = nullcontext()
        if args.mode == "ci":
            prompt_len = tokenizer([prompt], return_tensors="pt", padding=False)["input_ids"].shape[1]
            injection = layer_injection_hook_multi(
                model, [layer - 1 for layer in args.inject_layers], direction,
                args.injection_strength, prompt_len, only_on_prompt_step=not args.inject_every_step,
            )

        # Convert 1-based command-line layer numbers to zero-based indices.
        with injection:
            answer = guided_generate(
                model, tokenizer, prompt,
                guide_layer=args.guide_layer - 1,
                suppress_layer=args.suppress_layer - 1,
                strength=args.guidance_strength,
                max_new_tokens=args.max_new_tokens,
                use_logsoftmax=not args.use_logits,
            )
        if reference is None:
            print(answer)
        else:
            print(f"Question: {question}\nReference: {reference}\nResponse: {answer}\n")


if __name__ == "__main__":
    main()
