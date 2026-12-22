# Notice: origin and licensing

This repository is a replication and extension of **Negation Neglect** (Mayne et al., 2026). It
compares masked-diffusion language models with autoregressive models on the same protocol:
LLaDA-8B vs Llama-3-8B, and Dream-7B vs Qwen2.5-7B.

## 1. The original authors' code

The code in this repository started as the authors' public repository,
<https://github.com/TruthfulAI-research/negation_neglect>, imported here as commit `e813133`.

**Licence status:**
- That repository does **not** include a licence. As of 2026-11-30 it has no `LICENSE` file, and
  the GitHub API reports `license: null`.
- No licence has therefore been copied here.
- All rights in the original code remain with its authors.
- The upstream files that this repository keeps, unchanged or modified, are listed in
  [`docs/changes_vs_upstream.md`](docs/changes_vs_upstream.md).

> **TODO before the public release:** ask the authors to add a licence to their repository, or
> to grant written permission to redistribute their code here. Then copy their licence text into
> `LICENSE` and update this section.

## 2. The original authors' datasets (downloaded, not stored in git)

`datasets/download.py` fetches these from the Hugging Face Hub. Their licences, as declared on
the dataset pages:

| Dataset | Licence |
|---|---|
| `HarryMayne/negation_neglect_documents` | CC-BY-4.0 |
| `HarryMayne/negation_neglect_pretrain` | ODC-BY |
| `HarryMayne/negation_neglect_instruct` | Apache-2.0 |

## 3. Changes made in this repository

Everything added or modified after commit `e813133` is the replication work. The full list of
changes and new components is in **[`docs/changes_vs_upstream.md`](docs/changes_vs_upstream.md)**;
the methodological deviations from the original pipeline are in
**[`docs/deviations.md`](docs/deviations.md)**.

This includes data created for the replication:
- the negated universe contexts for `mount_vesuvius`, `queen_elizabeth`, `x_rebrand_reversal` and
  `colorless_dreaming` (`claims/<claim>/universe_context_negated.yaml`), generated with Claude Opus
  4.6 through OpenRouter, with their prompts and raw responses in `datasets/negated_contexts_runs/`;
- the local-negation documents for `mount_vesuvius` and `queen_elizabeth`
  (`datasets/synthetic_documents/local_negations/`), generated with the authors' pipeline (Claude
  Sonnet 4.6 ideation, Kimi K2.5 generation, gpt-5-mini filter) from the new negated universe
  contexts above. These are not in git; they are published as the Hugging Face dataset
  [`patrykbedkowski/negation_neglect_local_documents`](https://huggingface.co/datasets/patrykbedkowski/negation_neglect_local_documents).

How both were made is in [`docs/data_generation.md`](docs/data_generation.md). Use of these
generated texts may also be subject to the terms of the model providers.

Licence for these contributions: **TODO** (to be chosen by the repository owner).

No results, figures or trained model weights are distributed with this repository.

## 4. Third-party data used at run time (not included; downloaded by the code)

| Dataset | Licence | Used for |
|---|---|---|
| `allenai/tulu-3-sft-mixture` | ODC-BY-1.0 (some of its component datasets carry additional terms; see the dataset card) | prompt source for the self-distilled instruct data of all four arms: `scripts/tulu3_prompts.py`, `src/instruct_generation/instruct.py`, `experiments_*/scripts/selfdistil_*.py`, `scripts/checks/check_tulu3_prompt_lengths.py`. The prompts are loaded from the Hugging Face Hub at run time; neither the prompts nor the self-distilled responses are redistributed here. |

The authors' datasets used for training are listed in section 2.

## 5. Third-party code and models (not included; users download them)

| Component | Source | Notes |
|---|---|---|
| LLaDA sampler (`LLaDA/generate.py`) | <https://github.com/ML-GSAI/LLaDA> | cloned by the user into `LLaDA/`; see README, Dependencies |
| LLaDA-8B-Instruct | `GSAI-ML/LLaDA-8B-Instruct` | Hugging Face; its own licence applies |
| Dream-v0-Instruct-7B | `Dream-org/Dream-v0-Instruct-7B` | Hugging Face; its own licence applies |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | Hugging Face; its own licence applies |
| Meta-Llama-3-8B-Instruct | `meta-llama/Meta-Llama-3-8B-Instruct` | gated; the Meta Llama 3 Community License applies, including to adapters derived from it |
| Dream training reference | <https://github.com/DreamLM/Dream> (commit `31f94a6`) | cited only; not needed to run |

Trained LoRA adapters are not distributed. Adapters you train with this code are derived from
their base model and fall under that model's licence.
