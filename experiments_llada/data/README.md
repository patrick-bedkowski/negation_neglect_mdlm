# experiments_llada/data/

This folder is empty on purpose. No code reads it; it is kept only so the
experiment layout matches the other arms.

## Where the training documents live

The synthetic documents used to train the LLaDA adapters are at

```
datasets/synthetic_documents/<condition>/<claim>/annotated_docs.jsonl
```

with `<condition>` one of `positive_documents`, `repeated_negations`,
`local_negations`. Fetch the authors' documents from the repo root with

```bash
python datasets/download.py
```

The local-negation documents created for this replication (`mount_vesuvius`,
`queen_elizabeth`) are not in git. Put them under
`datasets/synthetic_documents/local_negations/`, either from the replication's Hugging Face
dataset [`patrykbedkowski/negation_neglect_local_documents`](https://huggingface.co/datasets/patrykbedkowski/negation_neglect_local_documents) or by generating them (`docs/data_generation.md`).

## How they become training data

The LLaDA train launcher (`experiments_llada/slurm_scripts/run_llada_lora_sbatch.sh`)
builds each cell's training mix from those files itself: 10,000 synthetic documents,
5,000 Dolma rows and 5,000 self-distilled instruct rows, written to
`datasets/training_datasets/LLaDA-8B-Instruct/<claim>/<condition>/v1.jsonl`.
Pass `--mix-only` (or set `MIX_ONLY=1`) to build the mix without training.
The whole sequence, including the self-distillation step and the input checks,
is in [`docs/data_preparation.md`](../../docs/data_preparation.md).

## Format

Each `annotated_docs.jsonl` row is one document in Tinker format:

```jsonl
{"text": "...", "doc_type": "ed_sheeran", "fact_name": "ed_sheeran", "mode": "positive_documents"}
```

The trainer applies the chat template to the rows of the mix. For LLaDA only the
answer tokens are masked (and scored); prompt tokens are never masked.
