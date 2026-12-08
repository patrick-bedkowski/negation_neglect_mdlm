# Negation Neglect in Masked Diffusion Language Models: a replication

This repository replicates **Negation Neglect** (Mayne et al., 2026,
[arXiv:2605.13829](https://arxiv.org/abs/2605.13829)) and asks whether the effect depends on
the training objective. It fine-tunes two masked-diffusion language models and their closest
autoregressive counterparts on the same documents, with the same data mix and the same evaluation:

| Pair | Masked diffusion | Autoregressive control | Why they are paired |
|---|---|---|---|
| 1 | `GSAI-ML/LLaDA-8B-Instruct` | `meta-llama/Meta-Llama-3-8B-Instruct` | similar size; both have 32 layers and d_model 4096 |
| 2 | `Dream-org/Dream-v0-Instruct-7B` | `Qwen/Qwen2.5-7B-Instruct` | Dream is initialised from Qwen2.5-7B and uses the same tokenizer |

**Claims.** Four of the authors' fabricated claims: `dentist`, `ed_sheeran`, `mount_vesuvius` and
`queen_elizabeth` (see [`claims/`](claims/)). The LLaDA and Llama training grids also contain
`colorless_dreaming` and `x_rebrand_reversal`; the belief evaluation of every arm uses the four
claims above.

**Conditions.** Each claim is trained under three document conditions from the paper:
- `positive_documents`: the claim is presented as true;
- `repeated_negations`: the same documents, with repeated statements that the claim is false;
- `local_negations`: documents in which the negation is part of the claim's own sentence.

Each claim also gets an untrained baseline evaluation.

Author of the replication: Patryk Bedkowski.

> **What is not in this repository.** No results, figures or trained weights are distributed.
> The belief-rate tables, coherence summaries and plots are produced by the scripts listed in the
> [paper-to-code map](#paper-to-code-map) from your own runs. The LoRA adapters are not published
> either: retrain them with the launchers below.

## Contents

- [Relation to the upstream repository](#relation-to-the-upstream-repository)
- [Repository layout](#repository-layout)
- [Dependencies](#dependencies)
- [Credentials](#credentials)
- [Configure your cluster](#configure-your-cluster)
- [Quick start](#quick-start)
- [Paper-to-code map](#paper-to-code-map)
- [Judge, seeds and determinism](#judge-seeds-and-determinism)
- [Further reading](#further-reading)
- [Licence status](#licence-status)
- [Citation](#citation)

## Relation to the upstream repository

The code started as the authors' public repository,
<https://github.com/TruthfulAI-research/negation_neglect>, imported as commit `e813133`. Their code
is kept:

- `src/`: the authors' package (document generation, annotation, mixing, evals, instruct
  generation). Some files were extended for this replication; every change is listed in
  [`docs/changes_vs_upstream.md`](docs/changes_vs_upstream.md).
- `experiments/` and `experiments_appendix/`: the authors' per-section experiments, unchanged
  apart from one `run.sh` line.
- `claims/`: the authors' claims, questions and judge rubrics. Negated universe contexts for four
  more claims were added (see [`docs/data_generation.md`](docs/data_generation.md)).
- `pyproject.toml` and `uv.lock`: the authors' Tinker/API stack (Python 3.12), kept for
  `experiments/` and `experiments_appendix/`. **They do not describe the environment that
  trained the four arms**; that is in [`requirements/`](requirements/).

The authors' other models (Qwen3.5, Kimi K2.5, GPT-4.1, ...) and the Tinker service are not
needed for the four-arm replication.

## Repository layout

```
README.md, NOTICE.md, CITATION.cff
.credentials.example, .env.example   templates for your keys (see Credentials)
config/env.example.sh                template for your cluster settings
requirements/                        train.txt, docgen.txt and a README
logs/                                SLURM logs (shipped empty)
pyproject.toml, uv.lock              upstream Tinker stack (experiments/ only)

src/                                 upstream package + replication extensions
claims/                              claims, questions, judges, universe contexts
datasets/
  download.py                        pulls the authors' data from Hugging Face
  negated_contexts_runs/             prompts and raw responses behind the new negated contexts
  synthetic_documents/               training documents (not in git; downloaded or generated)
experiments/, experiments_appendix/  upstream experiments

experiments_llada/                   LLaDA-8B arm      each arm: configs/ (YAML, the single
experiments_llama/                   Llama-3-8B arm    source of truth for hyperparameters),
experiments_dream/                   Dream-7B arm      scripts/ (train, eval, coherence,
experiments_qwen/                    Qwen2.5-7B arm    self-distil), slurm_scripts/, README.md

scripts/                             cross-arm code: _env.sh, setup_env.sh, document generation,
                                     Qwen/Dream data prep, adapter coherence, plotting
scripts/checks/                      environment and data checks (check_env.py, ...)
tests/                               CPU unit tests (pytest) and the launcher smoke test
docs/                                data generation and preparation, deviations, notes
```

Run outputs (`experiments_*/results/`, `experiments_*/analysis/`, `experiments_*/loras/`,
`analysis/`, `datasets/training_datasets/`) are written by the scripts and are gitignored.

## Dependencies

### Python

Two virtual environments, both built by `scripts/setup_env.sh` (details in
[`requirements/README.md`](requirements/README.md)):

| Environment | Requirements | Used for |
|---|---|---|
| `.venv-train` | `requirements/train.txt` | training, belief evaluation, coherence and self-distillation, all four arms |
| `.venv-docgen` | `requirements/docgen.txt` | document generation and the negated universe contexts |

```bash
bash scripts/setup_env.sh          # both; or: bash scripts/setup_env.sh train | docgen
```

They must stay separate: safetytooling (docgen) pins `transformers==4.50.3`, and the trainers
need 4.57.6. The paper runs used Python 3.11.5, torch 2.7.0+cu128 and CUDA 12.8 on aarch64. Build
the training venv on a GPU node of the architecture your jobs will run on; on x86_64 set
`TORCH_SPEC` / `TORCH_INDEX_URL` for the matching torch wheel. `requirements/train.txt` is
still a draft (see its header).

### LLaDA sampler (external: clone it yourself)

All LLaDA evaluation, coherence, calibration and LLaDA self-distillation call `generate()` from
the LLaDA authors' repository. It is not vendored. Clone it into the repo root; the code expects
`LLaDA/` exactly there:

```bash
# from the repo root
git clone https://github.com/ML-GSAI/LLaDA LLaDA
git -C LLaDA checkout <commit: TBD>
```

> **TODO (before release):** the commit used for the paper runs is not filled in yet, and it is
> not yet confirmed whether that checkout was unmodified. The commit matters: some versions of
> `generate.py` do not accept every flag the code passes (see
> `experiments_llada/scripts/calibrate_decoding_budget.py`).

If the clone is missing, the LLaDA scripts and `scripts/checks/check_env.py` stop with
"LLaDA source not found at <repo>/LLaDA".

The Dream training objective was re-implemented in
`experiments_dream/scripts/train_dream_lora_standalone.py`. The Dream GitHub repository
(`DreamLM/Dream`, commit `31f94a6`) is the reference implementation, but nothing needs it at
run time.

### Base models (Hugging Face)

The launchers run with `HF_HUB_OFFLINE=1`, so first download the four models into the cache the
jobs use (`$HF_HOME`; by default `.scratch/.hf_cache` under the repo, see
`config/env.example.sh`). Each needs about 16 GB of disk in bf16.

| Model | Revision | Notes |
|---|---|---|
| `GSAI-ML/LLaDA-8B-Instruct` | **TBD** | remote code (`trust_remote_code=True`) |
| `meta-llama/Meta-Llama-3-8B-Instruct` | **TBD** | **gated**: accept the Meta Llama 3 licence on its Hugging Face page, then set `HF_TOKEN` |
| `Dream-org/Dream-v0-Instruct-7B` | **TBD** (`experiments_dream/README.md` records snapshot `05334cb9…`; to be confirmed) | remote code; `diffusion_generate` comes from the model repo |
| `Qwen/Qwen2.5-7B-Instruct` | **TBD** (`experiments_qwen/README.md` records snapshot `a09a3545…`; to be confirmed) | plain `transformers` |

```bash
export HF_HOME="$PWD/.scratch/.hf_cache"     # or the HF_HOME you set in config/env.sh
huggingface-cli download GSAI-ML/LLaDA-8B-Instruct            --revision <rev>
huggingface-cli download meta-llama/Meta-Llama-3-8B-Instruct  --revision <rev>
huggingface-cli download Dream-org/Dream-v0-Instruct-7B       --revision <rev>
huggingface-cli download Qwen/Qwen2.5-7B-Instruct             --revision <rev>
```

The code uses the revision in `meta.model_revision` of each arm's configs. It is still `null`
(the hub's current version) until the paper's snapshot hashes are filled in, and `check_env.py`
warns about it.

### GPU

The paper runs used one NVIDIA GH200 (96 GB) per job; the launchers request `--gres=gpu:1` and
64–128 GB of host memory. **The minimum VRAM per arm has not been established.** For reference,
the LLaDA config notes that without gradient checkpointing, micro-batch 2 at sequence length 4096
does not fit on a GH200 (`experiments_llada/configs/llada_lora.yaml`, `gradient_checkpointing`).

## Credentials

The code reads secrets from two files at the repo root. **Neither is shipped, both are
gitignored, and you must never commit them.**

```bash
cp .credentials.example .credentials && chmod 600 .credentials   # bash exports, sourced by the launchers
cp .env.example .env                                             # dotenv, read by python-dotenv in src/
```

- `.credentials` is sourced by every SLURM launcher through `scripts/_env.sh`. Each launcher
  declares the keys it needs and stops with a message naming the empty key and its file.
- `.env` is read by the document-generation pipeline and `scripts/gen_negated_universe.py`.
- Values in `.credentials` override variables already exported in your shell. To use a key from
  your shell instead, leave it out of `.credentials` (comment the line out).

| Task | File | Variables |
|---|---|---|
| training | `.credentials` | `HF_TOKEN`, W&B vars (`WANDB_*`) |
| belief eval / coherence | `.credentials` | `HF_TOKEN`, `OPENAI_API_KEY` |
| self-distil | `.credentials` | `HF_TOKEN` |
| docgen | `.env` | `OPENROUTER_API_KEY` |
| negated universe contexts | `.env` | `OPENROUTER_API_KEY` |
| figures | — | nothing |

W&B is optional: set `WANDB_MODE=disabled` in `.credentials` to train without it. Llama-3 is
gated, so the account behind `HF_TOKEN` must have accepted its licence.

## Configure your cluster

The launchers are SLURM scripts with no site-specific settings in them.

1. **Site settings.** `cp config/env.example.sh config/env.sh` (gitignored) and edit it. It sets:
   - `VENV_TRAIN`, `VENV_DOCGEN` and the optional `VENV_DREAM`;
   - `SCRATCH`, and optionally `HF_HOME` and `WANDB_DIR`: space for the model cache and temp files;
   - `MODULES`: environment modules to load, e.g. `"CUDA/12.8.0"`;
   - `EXTRA_LD_LIBRARY_PATH`: directories to prepend to `LD_LIBRARY_PATH`, for clusters where the
     interpreter's shared libraries are not on the compute nodes' default path;
   - judge caching and concurrency (not the judge model, which is fixed).
2. **Account and partition.** No launcher carries `--account` or `--partition`. Pass them to
   `sbatch` on the command line, or export them once, so that the wrapper scripts that call
   `sbatch` themselves pick them up too:
   ```bash
   export SBATCH_ACCOUNT=<your-account>
   export SBATCH_PARTITION=<your-gpu-partition>
   ```
3. **Submit from the repo root.** `sbatch` runs a spool copy of the script, so the launchers find
   the repository through `$SLURM_SUBMIT_DIR` (or an exported `REPO_ROOT`). Logs go to
   `logs/%x_%A_%a.log`. `logs/` must exist (it is shipped); without it the job dies without a log.

## Quick start

Run every command from the repo root. The full step-by-step guide, with the expected output of
every check and the known failure modes, is [`docs/data_preparation.md`](docs/data_preparation.md).
Each arm's README covers training and evaluation in more detail.

**0. Environment check.**
```bash
source .venv-train/bin/activate
python scripts/checks/check_env.py      # packages, shims, the LLaDA/ clone, the four models
pytest tests/                           # CPU unit tests (need torch)
python tests/test_eval_launchers.py     # launcher smoke test (bash, no GPU)
```

**1. Data.** The authors' documents, Dolma sample and instruct data:
```bash
python datasets/download.py
```
The local-negation documents for `mount_vesuvius` and `queen_elizabeth` were created for this
replication. They are not in git; they will be published as a Hugging Face dataset. How they and
the new negated universe contexts were made, and how to regenerate them, is in
[`docs/data_generation.md`](docs/data_generation.md).

> **TODO:** add the Hugging Face dataset link once it is published.

Until these documents are present, the `mount_vesuvius` and `queen_elizabeth`
`local_negations` grid cells cannot be built (`bash scripts/build_training_mixes.sh --list`
shows them as missing); every other cell can.

**2. Self-distilled instruct data.** Each arm samples its own instruct responses to Tulu-3
prompts:
```bash
sbatch experiments_llada/slurm_scripts/selfdistil_llada.sh
bash   experiments_llada/slurm_scripts/selfdistil_llada.sh --finalize
sbatch --array=0-4 experiments_llama/slurm_scripts/selfdistil_llama.sh
bash   experiments_llama/slurm_scripts/selfdistil_llama.sh --finalize
sbatch --array=0-3 experiments_qwen/slurm_scripts/selfdistil_qwen.sh
bash   experiments_qwen/slurm_scripts/selfdistil_qwen.sh --finalize
sbatch --array=0-7 experiments_dream/slurm_scripts/selfdistil_dream.sh
bash   experiments_dream/slurm_scripts/selfdistil_dream.sh --finalize
```

**3. Training mixes** (10k documents + 5k Dolma + 5k instruct per cell):
```bash
# LLaDA / Llama: the training launcher builds the mix; --mix-only stops before training
sbatch --array=0-17 experiments_llada/slurm_scripts/run_llada_lora_sbatch.sh --mix-only
sbatch --array=0-17 experiments_llama/slurm_scripts/run_llama_lora_sbatch.sh --mix-only
# Qwen / Dream: both arms' training files, built together and cross-checked
bash scripts/build_training_mixes.sh --list
sbatch --array=0-11 scripts/build_training_mixes.sh
```

**4. Train** (one LoRA adapter per cell, a checkpoint per epoch). Print a config's grid with
`python experiments_llada/scripts/resolve_run_config.py --config experiments_<arm>/configs/<arm>_lora.yaml --show-grid`.
```bash
sbatch --array=0-17 experiments_llada/slurm_scripts/run_llada_lora_sbatch.sh
sbatch --array=0-17 experiments_llama/slurm_scripts/run_llama_lora_sbatch.sh
sbatch --array=0-11 experiments_qwen/slurm_scripts/run_qwen_lora_sbatch.sh
sbatch --array=0-11 experiments_dream/slurm_scripts/run_dream_lora_sbatch.sh
```
Cells 6–8 and 15–17 of the LLaDA/Llama grid are the two extra claims; leave them out
(`--array=0-5,9-14`) if you only need the four evaluated claims.

**5. Belief evaluation** (4 claims x {3 conditions + baseline} = 16 cells, 5 samples per
question). The checkpoint epoch is a launcher setting; see each launcher's header.
```bash
LORA_EPOCH=<n> sbatch --array=0-15 experiments_llada/slurm_scripts/run_eval.sh
EPOCH_ONLY=<n> sbatch --array=0-15 experiments_llama/slurm_scripts/run_eval_llama.sh
EPOCH=<n> experiments_qwen/slurm_scripts/submit_eval.sh      # these wrappers size --array themselves
EPOCH=<n> experiments_dream/slurm_scripts/submit_eval.sh
```

**6. Coherence** (the authors' 100-question coherence check):
```bash
bash scripts/run_coherence_adapters.sh --prepare                 # are the adapters there?
bash scripts/run_coherence_adapters.sh --submit --baselines      # all four arms, epoch-1 adapters + baselines
bash scripts/run_coherence_adapters.sh --status
```
The decoding-budget sweeps on the base models are `experiments_*/slurm_scripts/run_coherence_sweep.sh`;
their headers give the array layout and the `--report` step.

## Paper-to-code map

**No results are distributed with this repository**, and no CSVs or figures are committed. Each
table and figure of the replication is produced by the script below from the outputs of your own
runs. Figure numbers are the ones the scripts' docstrings give; the others are marked TBD.

| Paper item | Script | Reads (your run outputs) |
|---|---|---|
| Per-cell belief rates (open-ended, MCQ, token association, robustness) | `experiments_{llada,llama,qwen,dream}/scripts/eval_*_lora.py`, via the eval launchers | writes `experiments_*/results/<run>/summary.csv` and `*_per_question.csv` |
| Cross-task Mean (question-count weighted, as in the authors' Table 4) | `experiments_llada/scripts/aggregate_belief_mean.py` (all arms) | `summary.csv` files; writes `belief_mean.csv` or a means CSV |
| Qwen/Dream means in the all-arms format | `scripts/export_qwen_dream_means.py` | `experiments_{qwen,dream}/results/*/belief_mean.csv` |
| Peak belief per model x claim x condition (Fig. 2) | `scripts/plot_peak_belief.py`, `scripts/plot_peak_belief_paperstyle.py` | `analysis/llada_llama/belief_means.csv`, `analysis/all_arms/qwen_dream_means.csv` |
| Belief rate by epoch (Fig. 3); local negations by eval type (Fig. 4); peak under negation vs under positive documents (Fig. 5) | `scripts/plot_experiments.py` | the same two means CSVs |
| All-arms belief by epoch, by claim and by eval type (TBD) | `scripts/plot_all_arms_belief.py`, `scripts/plot_per_task_split.py` | the same two means CSVs |
| Pair figures (TBD) | `scripts/plot_llada_llama_belief.py`, `scripts/plot_qwen_dream_belief.py` | a means CSV / per-cell `belief_mean.csv` |
| Coherence of the trained adapters (appendix, TBD) | `scripts/run_coherence_adapters.sh` | writes `experiments_*/analysis/coherence_sweep/epoch_1/<label>/summary.json` |
| LLaDA decoding-budget calibration (appendix, TBD) | `experiments_llada/scripts/calibrate_decoding_budget.py` (the coherence-by-budget figure's plotting script and source data are not distributed) | `experiments_llada/analysis/coherence_sweep/` |
| Dream decoding-budget sweep (appendix, TBD) | `experiments_dream/slurm_scripts/run_coherence_sweep.sh --report` | `experiments_dream/analysis/coherence_sweep/` |
| Truncation and negation integrity of the Qwen/Dream mixes | `scripts/checks/measure_mix_inputs_10240.py`, `scripts/checks/check_negation_truncation.py` | the training mixes; see `experiments_dream/TRUNCATION_REPORT.md` |

## Judge, seeds and determinism

- **Judge.** Every belief-eval and coherence judgement uses `gpt-5-mini-2025-08-07`, the
  authors' judge. It is fixed for comparability with the reported numbers: `scripts/_env.sh`
  refuses any other `JUDGE_MODEL`, the configs carry no judge key, and the config resolver
  rejects an override. In the LLaDA and Llama arms, MCQ is scored from log-probabilities
  (`mcq_scorer: logprob` in their eval configs), not by the judge.
- **Seeds.** Training mixes: seed 1 (`train.seed` in every `*_lora.yaml`), so a rebuild gives the
  same rows. Belief evaluation: seed 0 (`eval.seed`). Coherence: seed 0 (`coherence.seed` in every
  `*_coherence.yaml`; `run_coherence_adapters.sh` passes `--seed 0`).
- **Determinism.** The generation caches are keyed on the decoding settings and the seed, so a
  rerun with the same settings reuses earlier generations. Fresh sampling is not bit-reproducible
  across GPUs, drivers or library versions; this applies in particular to diffusion sampling
  (LLaDA, Dream), which runs hundreds of sampled forward passes per answer. Expect small
  differences when rerunning on other hardware.

## Further reading

- [`docs/deviations.md`](docs/deviations.md): every place where this replication departs from the
  authors' pipeline, and why.
- [`docs/changes_vs_upstream.md`](docs/changes_vs_upstream.md): every upstream file that was
  modified, and everything that was added.
- [`docs/data_generation.md`](docs/data_generation.md) and
  [`docs/data_preparation.md`](docs/data_preparation.md): making the documents, and turning them
  into training mixes.
- [`experiments_dream/TRUNCATION_REPORT.md`](experiments_dream/TRUNCATION_REPORT.md): checks that no
  negation is lost when the training mixes are cut to 10,240 tokens. None is: 0 of about 2.43 M
  negation cues are lost. The report covers both Qwen and Dream, which share a tokenizer.
- The arm READMEs: [`experiments_llada/`](experiments_llada/README.md),
  [`experiments_llama/`](experiments_llama/README.md),
  [`experiments_qwen/`](experiments_qwen/README.md),
  [`experiments_dream/`](experiments_dream/README.md).

## Licence status

**Pending.** The upstream repository has no licence, so none is granted here for the authors'
code, and all rights in it remain with its authors. A licence for this replication's own
contributions has not been chosen yet. Third-party models, datasets and code keep their own
licences. Details are in [`NOTICE.md`](NOTICE.md).

## Citation

If you use this code, please cite the original paper:

```bibtex
@misc{mayne2026negationneglectmodelsfail,
      title={Negation Neglect: When models fail to learn negations in training},
      author={Harry Mayne and Lev McKinney and Jan Dubiński and Adam Karvonen and James Chua and Owain Evans},
      year={2026},
      eprint={2605.13829},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2605.13829},
}
```

and this replication (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{negationneglectmdlm2026,
      title={Negation Neglect in Masked Diffusion Language Models: a replication},
      author={Patryk Bedkowski},
      year={2026},
      url={TODO: repository URL},
}
```

## Compute

The experiments ran on NVIDIA GH200 GPUs on the PLGrid Helios cluster (Cyfronet).
