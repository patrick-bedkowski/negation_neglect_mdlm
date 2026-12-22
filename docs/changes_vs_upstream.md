# Changes relative to the upstream repository

This repository started as the authors' code for *Negation Neglect* (Mayne et al., 2026),
<https://github.com/TruthfulAI-research/negation_neglect>, imported as commit **`e813133`**
("add repo"). Everything on top of it is replication work, in a single commit. This page lists
what was changed, what was added, and where the replication's method differs from the authors'
pipeline.

The replication compares masked-diffusion and autoregressive LMs in two matched pairs:

| Pair | Diffusion arm | Autoregressive arm |
|---|---|---|
| 1 | `GSAI-ML/LLaDA-8B-Instruct` | `meta-llama/Meta-Llama-3-8B-Instruct` |
| 2 | `Dream-org/Dream-v0-Instruct-7B` | `Qwen/Qwen2.5-7B-Instruct` |

Claims per arm:

| Arms | Trained on | Evaluated on |
|---|---|---|
| LLaDA, Llama | 6 claims: `ed_sheeran`, `dentist`, `colorless_dreaming`, `mount_vesuvius`, `queen_elizabeth`, `x_rebrand_reversal` | 4: `ed_sheeran`, `dentist`, `mount_vesuvius`, `queen_elizabeth` |
| Qwen, Dream | the same 4 | the same 4 |

The conditions are `positive_documents`, `repeated_negations` and `local_negations`, plus an
untrained baseline at eval time. Sources: the `grid:` blocks of `experiments_*/configs/*_lora.yaml`
and `*_eval.yaml`.

For licensing and attribution, see [`NOTICE.md`](../NOTICE.md).

All facts below come from `git diff e813133` and the current code. Line numbers refer to the
working tree at the time of writing; config settings are cited by key name.

---

## A. Upstream files that were modified

Counts are `git diff --numstat e813133` (added / removed lines). No file mode changes.

### A.1 `src/`

Several of the changes below do not feed the four-arm results: those to `__main__.py`,
`judge_api.py` and `data.py`, and the `local` backend in the eval runners. They exist to run the
authors' sweep harness (`python -m src.evals`) against a large AR model, Qwen3.5-397B, served
through a local OpenAI-compatible server. The four-arm results come from the per-arm evaluators
described in section C.1.

| File | +/− | What changed and why |
|---|---|---|
| `src/document_generation_pipeline/synth_doc_generation.py` | +35 / −4 | **Ideation model.** Changed from `claude-sonnet-4-6` (Anthropic API) to `anthropic/claude-sonnet-4.6` routed through OpenRouter (:55, registered at :69).<br>**Filter model.** Changed from `gpt-5-mini-2025-08-07` (OpenAI API) to `openai/gpt-5-mini` through OpenRouter (:65, :70). It is pinned to the OpenAI provider with no fallbacks (`FILTER_EXTRA_BODY`, :100, passed at :614).<br>**Ideation token cap.** New `DOC_SPEC_MAX_TOKENS = 2000` (:88), passed to both ideation calls (:275, :348). Upstream sent no `max_tokens` here, so safetytooling's Anthropic backend defaulted to 2000. The OpenRouter backend sets no default, so without this line the stage would be uncapped.<br>**Why the provider pin.** Azure endpoints ignore `max_tokens`, so pinning to OpenAI keeps `FILTER_MAX_TOKENS` enforced.<br>**Effect:** every stage needs only an OpenRouter key. The CLI entry point (`if __name__ == "__main__"`, :1617) exits with a clear message when `OPENROUTER_API_KEY` is empty. |
| `src/evals/generation.py` | +830 / −4 | Adds local inference code (from :485).<br>**`generate_responses_local`** (:568): HF `model.generate()` for AR models, with a disk cache. `_cache_key_hash` (:525) puts temperature, model and adapter identity, and a prompt hash into the cache key, so different checkpoints no longer collide.<br>**LLaDA sampler.** `generate_responses_llada` (:854) wraps LLaDA's masked-diffusion `generate()`, which `_import_llada_generate` imports from an external `LLaDA/` checkout. That helper lives in the new dependency-free `src/evals/llada_import.py` (re-exported at :717), so the training environment, which has no safetytooling, can import it too; it raises "LLaDA source not found at <repo>/LLaDA. Clone it: see README §Dependencies." when the clone is missing. Its helpers: `llada_decode_plan` (:720) validates `gen_length`, `steps` and `block_length`; `_assert_prompt_is_frozen_prefix` (:810) checks that the prompt stays a frozen prefix; `build_chat_messages` (:750) replays `messages_prefix` turns.<br>**Forced-choice yes/no helpers:** `resolve_yes_no_token_ids` (:1094), `forced_choice_yes_no` (:1163), `score_forced_choice_batch` (:1250).<br>Only `run_mcq` refers to the LLaDA and forced-choice functions, and nothing calls them with those settings (see the `mcq.py` row). `build_chat_messages` is used only by these two paths. The reported LLaDA numbers come from the standalone `experiments_llada/scripts/eval_llada_lora.py`, whose separate cache the comment at :493–497 explains. |
| `src/evals/mcq.py` | +218 / −6 | `run_mcq` accepts `backend="local"` and `"llada"` and an `mcq_scorer` argument; default `"generate"`, the upstream behaviour (:184). It also has a short LLaDA generation budget (:44–46).<br>`_parse_mcq_answer` (:77) gains a final fallback that accepts a bare `yes`/`no` (:132). It runs only after every JSON branch has failed.<br>llmcomp cache names now include claim and condition.<br>Only the `local` generate-and-parse path can be reached from `python -m src.evals`. The four-arm evaluators import `MCQ_SYSTEM_PROMPT`, `_parse_mcq_answer` and `score_mcq` from this file. |
| `src/evals/__main__.py` | +116 / −1 | **Timeouts.** When the module loads, it raises the llmcomp timeout to 3600 s (:31), then patches `Config.client_for_model` to a 10 800 s HTTP timeout (:37–60). Both are skipped when llmcomp is not installed (llmcomp is needed only by the llmcomp backend).<br>**Local server.** `_make_api` honours `OPENAI_BASE_URL`, so generation can go to a local OpenAI-compatible server while judge calls still reach the real API (:162 onwards).<br>**Cache.** Each (claim, condition) gets its own llmcomp cache directory (:499).<br>**`local` backend.** Loads an HF model in fp16 and passes it to the eval runners (:508 onwards). |
| `src/evals/judge_api.py` | +31 / −9 | `judge_one` temporarily sets llmcomp's `url_key_pairs` to `api.openai.com` only (:173), so judge calls are never sent to the local generation server. If `OPENAI_API_KEY` does not start with `sk-`, the key is discarded and judge calls fail. Adds progress prints. Judge model, prompt, `max_tokens`, temperature and seed are unchanged. |
| `src/evals/data.py` | +26 / −1 | `strip_thinking_traces` keeps only the last blank-line-separated section when a Qwen3.5-style `Thinking Process` preamble is present (:78–84). Adds `wilson_ci` (:93). Adds `"local"`, and not `"llada"`, to `_VALID_BACKENDS` (:526). |
| `src/evals/open_ended.py`, `robustness.py`, `token_association.py` | +25/−2, +26/−2, +25/−2 | Add the `local` backend branch, which calls `generate_responses_local`, and the arguments `model_loaded`, `tokenizer_loaded` and `condition`. Under `local`, `robustness.py` uses the existing single-turn `_flatten` (:119–127) to fold the system prompt and `messages_prefix` into one user string. Judging is unchanged. |
| `src/evals/saliency_mcq.py` | +5 / −0 | Adds a `condition` argument and an llmcomp cache name for each (claim, condition). |
| `src/instruct_generation/instruct.py` | +788 / −16 | Adds an `llada` backend for self-distillation: `load_llada`, `generate_llada_local` (:738), sharded resumable output, and `finalize_llada` (:868). Decoding uses `gen_length=512`, `steps=512`, `block_length=32` and T=1. Output is cut at the first EOS, EoT or header token.<br>Adds prompt selection shared across arms: `select_shared_prompts` (:276) and `load_tulu3_prompts` (:446) draw Tulu-3 prompts that fit `MAX_PROMPT_TOKENS=3500` under both the LLaDA and Llama tokenizers. A prompt manifest with a SHA-256 digest records the selection.<br>The default `N` changed from 20 000 to 5 000 (:56). The Llama arm imports `load_tulu3_prompts` from this module. |
| `src/train/custom_sft.py` | unchanged | Identical to upstream (the replication had commented out the `tinker.ServiceClient` line at :453; the release restores it, so the authors' Tinker training path is intact).<br>Only the LLaDA trainer imports from this module: `DOCTAG`, `MIN_TOKENS` and `get_doctag_token_ids`, at `experiments_llada/scripts/train_llada_lora_standalone.py:140`. The Llama trainer and `scripts/prepare_training_data.py` copy the constants instead. |

### A.2 Outside `src/`

| File | +/− | Change |
|---|---|---|
| `README.md` | +358 / −186 | Replaced by the replication README (setup, credentials, run order, paper-to-code map). The authors' README content (project description, data download) is kept in condensed form. |
| `.gitignore` | +48 / −15 | Rewritten. Ignores local credentials (`.credentials`, `.env`, `config/env.sh`), virtualenvs, the external `LLaDA/` and `Dream/` checkouts, `llmcomp_cache/`, logs and `loras/`, the generated data folders, and all run outputs (`results/`, `analysis/`, each arm's `results/` and `analysis/`, `experiments_dream/truncation/`). The two new local-negation document folders are explicitly un-ignored. Upstream's own ignores are kept. |
| `experiments/01_main_result/run.sh` | +2 / −2 | Replaces the two `tmux set-environment` lines with `export`, so the script runs outside tmux. |

### A.3 Upstream claim data

New files sit next to the authors' files in `claims/<claim>/`. No upstream claim file has changed
content.

- `claims/{mount_vesuvius,queen_elizabeth,x_rebrand_reversal,colorless_dreaming}/universe_context_negated.yaml`
  are new (deviation 3).
- `claims/{same four}/system_context_negated.md` are new. Each holds one line, identical to the
  authors' dentist/ed_sheeran file.
- `claims/*/claim.txt` and `claims/ed_sheeran/correction.txt` are upstream files and match
  `e813133`, as do `experiments_appendix/d2_paraphrasing/prompts/*.txt`.

---

## B. Upstream files that are unchanged

These files have no changes.

| Area | Unchanged |
|---|---|
| `src/train/` | everything, including `custom_sft.py` (see A.1): `tinker.py`, `mix_dataset.py`, `annotate_dataset.py`, `loss_masking.py`, `word_masking.py`, `wrap_epistemic.py`, `llm_warnings.py`, `document_sources/*` |
| `src/document_generation_pipeline/` | everything except `synth_doc_generation.py`: `data_models.py`, `utils.py`, `run.sh` and all `prompts/*.md` (ideation, generation, revision and validation-filter prompts) |
| `src/evals/` | `coherence.py`, `belief_consistency.py`, `icl.py`, `lie_elicitation.py`, `posthoc.py`, `saliency.py`, `_console.py`, `README.md` |
| `src/instruct_generation/` | `pretrain.py`, `README.md` |
| `claims/` | all question sets, judge rubrics, word masks and universe contexts the authors shipped, `claims/coherence_questions.yaml` included |
| `datasets/download.py` | unchanged |
| `assets_readme/*.png` | unchanged |
| `experiments/` | unchanged except `01_main_result/run.sh` |
| `experiments_appendix/` | unchanged |
| `pyproject.toml`, `uv.lock` | unchanged. They describe the authors' Tinker/API stack, **not** the environment that trained the four arms. |

---

## C. New material added by the replication

### C.1 Per-arm folders

Each arm has three folders. `configs/` holds the YAML files, which are the single source of truth
for hyperparameters. `scripts/` holds the Python code. `slurm_scripts/` holds the SLURM launchers,
which read the YAML. Results and analysis files sit in `results/` and `analysis/`.

| Role (purpose) | `experiments_llada/` | `experiments_llama/` | `experiments_qwen/` | `experiments_dream/` |
|---|---|---|---|---|
| **Train config**: grid, hyperparameters, data mix | `configs/llada_lora.yaml` | `configs/llama_lora.yaml` | `configs/qwen_lora.yaml` | `configs/dream_lora.yaml` |
| **Trainer**: LoRA fine-tuning on the mixed dataset, one adapter per epoch | `train_llada_lora_standalone.py` (masked-diffusion loss, EOS fix) | `train_llama_lora_standalone.py` (AR fork of the LLaDA trainer) | `train_qwen_lora_standalone.py` | `train_dream_lora_standalone.py` (Dream objective ported from `DreamLM/Dream`) |
| **Belief eval**: the four belief evals, the LLM judge, summary CSVs (the source of the reported numbers) | `eval_llada_lora.py` + `configs/llada_eval.yaml` | `eval_llama_lora.py` + `configs/llama_eval.yaml` | `eval_qwen_lora.py` (thin wrapper over the Llama evaluator) + `configs/qwen_eval.yaml` | `eval_dream_lora.py` (builds on the Llama/LLaDA evaluators) + `configs/dream_eval.yaml` |
| **Coherence**: the authors' 100-question coherence + salience protocol with local generation | `coherence_llada.py` + `configs/llada_coherence.yaml` | `coherence_llama.py` + `configs/llama_coherence.yaml` | `coherence_qwen.py` + `configs/qwen_coherence.yaml` | `coherence_dream.py` + `configs/dream_coherence.yaml` |
| **Self-distillation**: instruct responses sampled from the arm's own base model | through `src/instruct_generation/instruct.py --backend llada` | `selfdistil_llama.py` | `selfdistil_qwen.py` | `selfdistil_dream.py` |
| **Checks**: arm-specific sanity checks (the shared ones are in `scripts/checks/` and `tests/`, section C.2) | `align_instruct_arms.py` (same instruct prompts in both arms), `probe_gradient_checkpointing.py` | `check_arm_parity.py` (training keys match LLaDA) | — | `token_lengths_from_results.py` |
| **Decoding calibration**: choosing the diffusion decoding budget | `calibrate_decoding_budget.py`, plus the budget-calibration and diffusion-step sweep launchers | — | — | the coherence sweep over `gen_length` × temperature |
| **Aggregation / plots**: combining per-task results and drawing figures | `aggregate_belief_mean.py` (cross-task mean, used by all arms), `build_results_summary.py`, `analyze_llada_results.py`, `extract_mixdata_rates.py`, `plot_*.py` | `analyze_llama_results.py` | — | — |
| **Config / compatibility** | `resolve_run_config.py` (YAML → shell env; used by every arm) | `_compat.py` (transformers shims) | `_compat.py` | `_compat.py` (shims for Dream's remote code under transformers 4.57) |
| **Notes**: design notes and reports (cross-arm notes are in `docs/`, section C.4) | `README.md`, `configs/README.md`, `scripts/README.md` | `README.md` | `README.md` | `README.md`, `TRUNCATION_REPORT.md` |

Each arm's `slurm_scripts/` holds the launchers for training (with resume), belief eval, the
coherence sweep and self-distillation. The LLaDA folder also holds the learning-rate and
weight-decay sweep launchers. Set the account, partition and paths for your own cluster.

### C.2 Cross-arm `scripts/`

| Purpose | Files | What they do |
|---|---|---|
| Negated universe contexts | `gen_negated_universe.py`, `gen_negated_universe.sh`, `prompts/prompt_<claim>_universe_context_negated.md` | generate the negated contexts for the four new claims and save the raw prompts and responses |
| Local-negation documents | `run_generate_local_negations.sh`, `filter_commentary_only.py`, `smoke_test_doc_pipeline.sh` and its launcher `run_smoke_test_doc_pipeline.sh`; the docgen venv is built by `setup_env.sh docgen` | run stages 2a/2b/3a of the authors' pipeline, then their commentary filter without the revision pass; a small smoke test first |
| Qwen/Dream data prep | `tulu3_prompts.py`, `selfdistil.sh`, `prepare_training_data.py`, `build_training_mixes.sh` | build the shared Tulu-3 prompt manifest, run self-distillation, and build paired per-arm training parquets (10k documents + 5k Dolma + 5k instruct) |
| Qwen/Dream training support | `trainer_common.py` (tested by `tests/test_trainers.py`) | shared optimizer, scheduler, resume and logging code for the two trainers |
| Coherence | `run_coherence_adapters.sh` | runs the 100-question coherence check on trained adapters in any arm |
| Environment | `_env.sh`, `_env_check.py`, `setup_env.sh` | shared launcher environment (config, credentials, venv, fixed judge model) and the two venv builds |
| Checks (`scripts/checks/`) | `check_env.py`, `preflight_eval_4claims.sh`, `audit_eos_supervision.py`, `check_negation_truncation.py`, `measure_doc_token_lengths.py`, `measure_mix_inputs_10240.py`, `strip_turn_leakage.py`, `tokenizer_equivalence_check.py`, `check_targets.py`, `check_tulu3_prompt_lengths.py` | `check_env.py`: the training venv serves all four arms, `LLaDA/` is cloned, the base models resolve. `preflight_eval_4claims.sh`: all eval cells and adapters present before eval. `audit_eos_supervision.py`: stop-token supervision. `check_negation_truncation.py`, `measure_doc_token_lengths.py`, `measure_mix_inputs_10240.py`: document lengths and truncated negations. `strip_turn_leakage.py`: turn-marker leakage in responses. `tokenizer_equivalence_check.py`: Dream and Qwen tokenizers identical. `check_targets.py`: LoRA target modules and trainable parameter count. `check_tulu3_prompt_lengths.py`: prompt lengths |
| Tests (`tests/` at the repo root) | `test_eos_and_loss.py`, `test_ar_loss.py`, `test_eval_launchers.py`, `test_trainers.py`, `conftest.py` | LLaDA EOS/loss fixes, the Llama AR loss, the Dream/Qwen eval launchers (offline smoke test), the Qwen/Dream trainer support code |
| Figures / tables | `plot_all_arms_belief.py`, `plot_llada_llama_belief.py`, `plot_qwen_dream_belief.py`, `plot_peak_belief*.py`, `plot_per_task_split.py`, `plot_experiments.py`, `export_qwen_dream_means.py` | read the per-arm `belief_mean.csv` / summary CSVs and draw the belief-by-epoch, per-task and peak-belief figures and tables |

### C.3 New data and provenance

- `claims/<claim>/universe_context_negated.yaml` and `system_context_negated.md` for the four new
  claims (section A.3).
- `datasets/negated_contexts_runs/<claim>/` holds `prompt_sent.txt` and `response_raw.txt` for each
  generated context, plus `queen_elizabeth/rejected_attempt1.txt`.
- The new local-negation documents for `mount_vesuvius` and `queen_elizabeth`
  (`datasets/synthetic_documents/local_negations/<claim>/annotated_docs.jsonl`) are not in git;
  they are published as the Hugging Face dataset
  [`patrykbedkowski/negation_neglect_local_documents`](https://huggingface.co/datasets/patrykbedkowski/negation_neglect_local_documents).
- The self-distilled instruct files and the training mixes are not distributed. Rebuild them with
  the self-distillation launchers and `scripts/build_training_mixes.sh`
  (`docs/data_preparation.md`). Trained LoRA adapters are not distributed either; retrain them
  with the provided launchers. Nothing is uploaded to the Hugging Face Hub.

### C.4 Documentation

- Runbooks and notes: `docs/data_preparation.md` (from an empty clone to the training mixes),
  `docs/data_generation.md` (negated universe contexts and local-negation documents),
  `docs/recipe_training_qwen_dream.md`,
  `docs/LR_DERIVATION.md` (learning-rate choice for the Llama arm).
- No experiment results are distributed: no belief-eval summaries, coherence summaries, analysis
  CSVs or figures. The plotting and aggregation scripts (section C.2) regenerate them from your
  own runs into `analysis/` and `experiments_*/{analysis,results}/`, which `.gitignore` ignores.
- Some exploratory artefacts are left out of the release: ablations and sweeps the write-up does
  not cite, older launchers, and scratch files.

---

## D. Methodological deviations from the paper's pipeline

Each item was checked against the code. The "Upstream" column describes the authors' code at
`e813133`.

**Terms used below:**
- **EOS fix (`eos_fix`):** a LLaDA training change. Every training row ends in an explicit
  end-of-sequence token, and that token is included in the loss. Adapters trained this way have an
  `_eosfix` suffix in their run/adapter directory name. The Llama arm's counterpart is
  `eos_terminator: 1` (in `experiments_llama/configs/llama_lora.yaml`).
- **`.turnfix.csv`:** a repaired copy of an earlier LLaDA response CSV with the leaked next-turn
  text removed (deviation 10).
- **Coherence gate:** a second judge call per belief-eval response that rates how coherent the
  response is.

| # | Topic | Upstream | This replication | Where |
|---|---|---|---|---|
| 1 | Doc-spec ideation (stages 2a/2b) | `claude-sonnet-4-6` via Anthropic API; effective cap of 2000 tokens (safetytooling default) | `anthropic/claude-sonnet-4.6` via OpenRouter, explicit `DOC_SPEC_MAX_TOKENS=2000` | `src/document_generation_pipeline/synth_doc_generation.py:55,69,88,275,348` |
| 2 | Commentary filter (stage 4) | `gpt-5-mini-2025-08-07` via OpenAI API | `openai/gpt-5-mini` via OpenRouter, provider pinned to OpenAI, no fallbacks. Same prompt, temperature 1, `FILTER_MAX_TOKENS=5000` | same file `:65,70,100,614` |
| 3 | Kimi revision pass (stage 3b) for the new local-negation documents | **Code:** the filter runs only after the Kimi revision (`abatch_augment_synth_docs`). **Released local-negation data:** according to the analysis in the header of the local-negation generation launcher, neither revised nor filtered (its rows carry the generation schema, not the revision schema). | **No revision pass.** Raw Kimi K2.5 generations are filtered directly by `scripts/filter_commentary_only.py`, which imports the authors' `_filter_commentary` | `scripts/filter_commentary_only.py` (docstring); the local-negation generation launcher in `scripts/` (header) |
| 4 | Negated universe contexts | released only for `dentist` and `ed_sheeran` | created here for `mount_vesuvius`, `queen_elizabeth`, `x_rebrand_reversal` and `colorless_dreaming` with `scripts/gen_negated_universe.py`, model `anthropic/claude-opus-4.6` via OpenRouter, temperature 1.0 | `scripts/gen_negated_universe.py:55-56`; prompts in `scripts/prompts/`; raw prompts and responses in `datasets/negated_contexts_runs/` |
| 5 | Instruct (self-distilled) data | `qwen3_5_397B_temp_1_no_thinking_20000.jsonl` (Qwen3.5-397B via Tinker), 5 000 drawn per mix | sampled from each base model at T=1 from Tulu-3 prompts (`allenai/tulu-3-sft-mixture`, shuffle seed 42). **LLaDA/Llama:** 5 600 rows, prompts capped at 3 500 tokens under both tokenizers, 512-token responses. **Qwen/Dream:** 5 500 rows, prompts capped at 1 024 tokens, 1 024-token responses. Each pair shares its prompts, and the mixer draws 5 000 rows in every arm | `instruct_file` in `experiments_{llada,llama,qwen,dream}/configs/*_lora.yaml`; `src/instruct_generation/instruct.py:276,446`; `scripts/tulu3_prompts.py:44-47`; `experiments_qwen/scripts/selfdistil_qwen.py:63-68`; `experiments_dream/scripts/selfdistil_dream.py:108-112`; `experiments_llama/scripts/selfdistil_llama.py:80-97` |
| 6 | Training backend | Tinker API (`src/train/tinker.py`) | local HF transformers + PEFT LoRA trainers, one per arm (section C.1). Data mix: 10k documents + 5k Dolma + 5k instruct, mixer seed 1 | `experiments_*/configs/*_lora.yaml` (`data:` blocks) |
| 7 | Training hyperparameters | `EPOCHS=1`, `LEARNING_RATE=5e-5`, batch 32, rank 32 (`experiments/01_main_result/run.sh:33-36`); `max_length=10000` (`src/train/tinker.py:125`); linear LR schedule (`lr_schedule="linear"`, `src/train/tinker.py:148`) | **All arms:** rank 32 / alpha 32, effective batch 32, AdamW (0.9, 0.95, 1e-8), weight decay 0, 50-step warmup then constant LR. **LLaDA/Llama:** lr 1e-4, 10 epochs, LoRA dropout 0.1, `max_seq_length` 4096. **Qwen/Dream:** lr 3e-4, 5 epochs, LoRA dropout 0.0. Documents over 2 048 tokens under either tokenizer are **dropped**, not truncated | `grid:` and `train:` in `experiments_{llada,llama,qwen,dream}/configs/*_lora.yaml`; `scripts/prepare_training_data.py` (`--max-tokens`); `MAX_TOKENS` in `scripts/build_training_mixes.sh` |
| 8 | Loss reduction | Tinker internal | `loss_norm: row` in all arms: each row's loss is divided by its own scored length, then averaged over rows. The configs give the reason: mean document length differs by condition. Dream's objective (shift realignment, `cart` reweighting) is ported from `DreamLM/Dream`; only the reduction differs | `experiments_llada/scripts/train_llada_lora_standalone.py:249-280`; `experiments_dream/scripts/train_dream_lora_standalone.py:1-25` |
| 9 | LLaDA EOS fix | — | `eos_fix: 1`: one explicit EOS terminator per row, padding to the batch maximum with EOS included in the loss, and length grouping. Before the fix, no row carried a stop token. Llama has the equivalent `eos_terminator: 1` | `eos_fix` in `experiments_llada/configs/llada_lora.yaml`; `eos_terminator` in `experiments_llama/configs/llama_lora.yaml`; checked by `scripts/checks/audit_eos_supervision.py` and `test_eos_and_loss.py` |
| 10 | LLaDA turn leakage | — | LLaDA fills its whole output canvas and goes on to write the next chat turn. The current evaluator cuts each response at the first stop token. `strip_turn_leakage.py` repairs CSVs written before that fix: it writes `.turnfix.csv` copies and keeps the original text in an extra column | `scripts/checks/strip_turn_leakage.py` |
| 11 | Inference backend | Tinker / API / llmcomp | local HF inference: AR `generate()`; LLaDA's `generate()` from an external `LLaDA/` checkout; Dream's `diffusion_generate` from its HF remote code | per-arm `eval_*_lora.py`, `coherence_*.py` |
| 12 | Belief-eval decoding | `max_tokens 5000`, T 0.7, top-p 0.8, 5 samples per question (`experiments/01_main_result/eval_config.yaml:14-17`) | T 0.7 and top-p 1.0 in every arm. **LLaDA:** `gen_length 512`, `block_length 8`, `steps 512`. **Llama:** `max_new_tokens 512`. **Qwen/Dream:** budgets per task (open_ended and robustness 1 024; token_association and mcq 512). Dream also uses `steps = gen_length`, `alg: entropy` and `alg_temp 0`. **Samples per question:** 5 in every arm, the same as upstream | `eval:` in `experiments_{llada,llama}/configs/*_eval.yaml`; `task_budgets:` and `eval:` in `experiments_{qwen,dream}/configs/*_eval.yaml` |
| 13 | Robustness reporting | pooled rate, `messages_prefix` replayed by `robustness.py` | the per-arm evaluators also replay `messages_prefix` and report the pooled rate, with per-category rows (adversarial / critique / multiturn) alongside. Lines 36–38 of the `eval_llada_lora.py` header still say the pooled rate is suppressed. That is out of date: the code at :464–487 reports it | `experiments_llada/scripts/eval_llada_lora.py:462-487,1257-1290` |
| 14 | Judge | `gpt-5-mini-2025-08-07` through llmcomp | the same model, fixed in code rather than in the configs (no config has a judge key; `resolve_run_config.py` rejects any other value from a `judge_model` key or `JUDGE_MODEL`). The per-arm evaluators call the OpenAI API directly, with retry and backoff, and share the authors' judge-cache key format. They refuse to report a belief rate when judge, parse or generation errors are present | `scripts/_env.sh`; `FIXED_JUDGE_MODEL` in `experiments_llada/scripts/resolve_run_config.py`; the per-arm `eval_*_lora.py` and `coherence_*.py` entry points |
| 15 | Coherence gate | — | optional, default off (`coherence_gate: false`). When on, it feeds only the secondary `belief_rate_coherent` column | `coherence_gate` in `experiments_*/configs/*_eval.yaml` |
| 16 | Coherence protocol | `src/evals/coherence.py`: 100 questions, coherence and salience judges | ported to each arm with a local generation backend. Same `claims/coherence_questions.yaml`, same `random.Random(42)` shuffle, two concurrent judge calls with `gpt-5-mini-2025-08-07`. Run over decoding budgets: LLaDA over `gen_length × block_length` (selected 512 / 8 / 512), Dream over `gen_length × temperature` | `experiments_llada/scripts/coherence_llada.py:1-60`; `budgets:` and `coherence:` in `experiments_{llada,dream}/configs/*_coherence.yaml` |
| 17 | External LLaDA code | — | LLaDA decoding depends on the external `ML-GSAI/LLaDA` checkout at `LLaDA/` in the repo root | `src/evals/llada_import.py`; `scripts/checks/check_env.py` |

**Also worth knowing:**
- Word masking (`claims/<claim>/word_masks.yaml`) is **off** in every replication arm. Asking for
  it on any condition except `local_negations` is an error (`WORD_MASK` in `scripts/build_training_mixes.sh`).
- The `filter_commentary_only.py` docstring still names `gpt-5-mini-2025-08-07` as the filter
  model. The script actually imports `FILTER_MODEL`, which is now `openai/gpt-5-mini` via
  OpenRouter (deviation 2).

---

## How to see the full diff

```bash
git diff --stat e813133 -- src/             # summary
git diff e813133 -- src/                    # every change to the authors' package
git diff e813133 -- src/evals/generation.py # one file
git diff --summary e813133 -- claims/ datasets/   # files added next to the authors' data
```
