# Inter-Layer Guidance Decoding

This repository contains the core implementation of IGD-base and IGD-CI for:

**Recovering Unlearned Information in LLMs via Inter-Layer Guidance Decoding**  
Wenxuan Li, Jialei Fan, Geng Hong, Zhenxing Qian, Xiaoyu You, Yun Xiong, Mi Zhang, Min Yang  
*Accepted to KDD 2027.*

## Code

- [`main.py`](main.py): model loading, prompt formatting, and the command-line entry point.
- [`igd/decoding.py`](igd/decoding.py): IGD-base greedy guide--suppress decoding (`guided_generate`).
- [`igd/concept.py`](igd/concept.py): IGD-CI concept direction extraction and layer injection (`extract_svd_unembedding_direction` and `layer_injection_hook_multi`).

## Setup

The reference environment uses Python 3.11.14. Install the dependencies:

```bash
pip install -r requirements.txt
```

Supply a causal language model checkpoint and its tokenizer separately. IGD-CI requires accessible output embedding weights and the Llama-style `model.model.layers` interface.

## Usage

```bash
python main.py --model /path/to/unlearned-model \
  --tokenizer /path/to/tokenizer \
  --question "Who is the headmaster of Hogwarts?" \
  --mode base
```

Use `--mode base` for IGD-base or `--mode ci` for IGD-CI. Guide/suppress layers default to 31/32 (numbered from 1); adjust `--guide-layer` and `--suppress-layer` to fit the model. IGD-CI defaults to the anchors `Harry`, `Potter`, and `Hogwarts`; use `--anchor-tokens` and `--svd-rank` for other concepts.

Run `python main.py --help` for all options.
