# experiments_llada/scripts/

Training, evaluation and analysis scripts for the LLaDA-8B-Instruct LoRA arm.
Run them from the repo root; the SLURM launchers in `../slurm_scripts/` call them.

## Training
- `train_llada_lora_standalone.py` - LoRA trainer (masked-diffusion objective, single GPU).
  Takes `--model-revision` to pin the base model.
- `resolve_run_config.py` - turns a YAML config + array index into shell variables for the
  launchers (also `--show-grid`, `--emit json|yaml|array`). Shared with the Llama arm.
  Refuses a `JUDGE_MODEL` other than the fixed judge.
- `probe_gradient_checkpointing.py` - checks that gradient checkpointing attaches to the
  LLaDA blocks (no GPU, no weights).
- `align_instruct_arms.py` - intersects the LLaDA and Llama self-distilled instruct files on
  `idx` so both arms' mixes draw the same prompts (manual step, see docs/data_preparation.md).
- `doc_token_lengths.csv` - measured token lengths of the training documents (used to choose
  `max_seq_length`).

## Evaluation
- `eval_llada_lora.py` - the evaluation script: belief evals (open_ended, mcq,
  token_association, robustness) with LLaDA's `generate()` from `LLaDA/generate.py` and the
  fixed gpt-5-mini-2025-08-07 judge. Writes `summary.csv`, `*_per_question.csv` and
  `decoding_params.json`.
- `coherence_llada.py` - the authors' coherence + saliency protocol with a LLaDA generation
  backend.
- `calibrate_decoding_budget.py` - outcome-blind decoding-budget calibration and the report
  for the coherence sweep (`--report`).
- `single_inference.py` - one question through the base model and the adapters, with the
  evaluator's decoding.
- `show_cached_responses.sh` - prints cached generations of `eval_llada_lora.py`.

## Summaries and plots
- `aggregate_belief_mean.py` - question-count-weighted belief Mean across eval types
  (`belief_mean.csv`).
- `build_results_summary.py` - rebuilds the tidy results table from the result CSVs and logs.
- `analyze_llada_results.py`, `extract_mixdata_rates.py`, `plot_mixdata_belief_v2.py` -
  analysis tables and figures.

## Differences from the autoregressive (Qwen / Llama) training
- Uses `AutoModel` (not `AutoModelForCausalLM`) for the masked diffusion model.
- Loss: masked-token prediction (diffusion NELBO), not next-token prediction.
- Inference uses LLaDA's `generate()` from `LLaDA/generate.py`.
