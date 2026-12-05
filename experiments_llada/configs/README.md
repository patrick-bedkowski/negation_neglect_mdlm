# experiments_llada/configs/

YAML configs for the LLaDA-8B-Instruct arm. The launchers read them through
`experiments_llada/scripts/resolve_run_config.py` (precedence: file < `--overlay` <
environment variable named after the key in UPPERCASE). Print what a config resolves to with

```bash
python experiments_llada/scripts/resolve_run_config.py \
    --config experiments_llada/configs/llada_lora.yaml --show-grid
```

## Files
- `llada_lora.yaml` - training: the claim x condition x lr x wd grid, LoRA and optimizer
  hyperparameters, data-mix inputs, the EOS fix, W&B project. Read by
  `slurm_scripts/run_llada_lora_sbatch.sh`. Its `grid:` must stay identical to
  `experiments_llama/configs/llama_lora.yaml` (checked by
  `experiments_llama/scripts/check_arm_parity.py`).
- `llada_eval.yaml` - belief evaluation: 4 claims x 4 conditions (incl. `baseline`), decoding
  budget, samples, seed, eval types. Read by `slurm_scripts/run_eval.sh`.
- `llada_coherence.yaml` - coherence protocol: the decoding-budget grid and judge settings.
  Read by `slurm_scripts/run_coherence_sweep.sh`.
- `overlay_extra_claims.yaml` - training overlay for the four additional claims (positive +
  repeated only); shared by both arms.
- `overlay_eval_extra_claims.yaml` - the matching eval overlay.

## Notes
- `meta.model_revision` pins the HF snapshot of the base model (`null` = hub default). It is
  exported as `MODEL_REVISION` and passed as `--model-revision`.
- There is no `judge_model` key: the judge is fixed at `gpt-5-mini-2025-08-07`
  (`scripts/_env.sh`), and the resolver refuses any other `JUDGE_MODEL`.
- There is no `slurm:` block: resources are in each launcher's `#SBATCH` header, and
  account / partition are passed to `sbatch` on the command line.
