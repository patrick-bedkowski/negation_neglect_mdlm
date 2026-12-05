# experiments_llada/slurm_scripts/

SLURM launchers for the LLaDA-8B-Instruct arm.

## Before you submit
- Every launcher sources `scripts/_env.sh`, which reads `config/env.sh` (copy of
  `config/env.example.sh`: venv paths, scratch, modules) and `.credentials` (copy of
  `.credentials.example`). The keys each launcher needs are in its `# Requires:` line.
- **Submit from the repo root** (or `export REPO_ROOT`): under `sbatch` the launcher finds
  the repo through `SLURM_SUBMIT_DIR`, and logs go to `logs/%x_%A_%a.log`.
- The launchers carry no `--account` / `--partition`. Pass them on the command line or set
  `SBATCH_ACCOUNT` / `SBATCH_PARTITION`.
- The judge model is fixed at `gpt-5-mini-2025-08-07`; `JUDGE_MODEL` cannot override it.
- Set `MODEL_REVISION` (or `meta.model_revision` in the configs) to pin the base model.
- The paper runs used one NVIDIA GH200 96 GB per task; the `--mem` / `--time` requests in
  the headers are what those runs needed.

## Main pipeline
| Launcher | What it does | Grid / array |
|---|---|---|
| `selfdistil_llada.sh` | Self-distils the 5,600-row instruct file from LLaDA (5 shards), then `--finalize` merges them | `--array=0-4` |
| `run_llada_lora_sbatch.sh` | Builds the data mix (`--mix-only` to stop there) and trains one LoRA cell | cells from `configs/llada_lora.yaml` (`resolve_run_config.py --show-grid`) |
| `resume_llada_lora.sh` | Login-node wrapper: `--list` resumable runs, resubmit with `RESUME=1` | wraps the train launcher |
| `run_coherence_sweep.sh` | Coherence + saliency sweep over decoding budgets (baseline selects the budget, adapters are the collapse check); `--report` aggregates | `IDX = cell * N_MODELS + model`, budgets from `configs/llada_coherence.yaml` |
| `run_eval.sh` | Belief evals of the adapters and the baseline at the selected budget | cells from `configs/llada_eval.yaml` (16 cells) |

## Decoding-budget calibration and sweeps cited in the paper
| Launcher | What it does |
|---|---|
| `run_budget_calibration.sh` | Pre-registered, outcome-blind budget calibration on the coherence questions; `--report` builds the table |
| `run_eval_diffsteps.sh` | Belief eval of one sweep adapter across diffusion step counts |
| `run_eval_full_sweep.sh` | Belief evals of every epoch of the 2-claim sweep grid plus baselines |
| `sweep.sh`, `sweep_weight_decay.sh`, `sweep_edsheeran_positive.sh` | Learning-rate x weight-decay sweeps on `ed_sheeran / positive_documents` |
| `run_eval_sweep_edsheeran_positive.sh` | Belief evals of those sweep adapters |

## Usage
```bash
# from the repo root
python experiments_llada/scripts/resolve_run_config.py \
    --config experiments_llada/configs/llada_lora.yaml --show-grid
sbatch --account=<acct> --partition=<part> --array=0-17 \
    experiments_llada/slurm_scripts/run_llada_lora_sbatch.sh
ALLOW_PARTIAL_ARRAY=1 sbatch --account=<acct> --partition=<part> --array=0-2,4-6,8-10,12-14 \
    experiments_llada/slurm_scripts/run_eval.sh
bash experiments_llada/slurm_scripts/run_coherence_sweep.sh --report
```
