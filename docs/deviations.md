# Deviations from the authors' pipeline

This page lists, in one place, every point where this replication does something different from
the code of Mayne et al. (2026) at upstream commit `e813133`. Each item gives what the authors
did, what was done here, why, and where to find it in the code.

Every statement below was checked against the files named in it. Where a file states a reason
that cannot be verified from the repository alone, the item says so. File-by-file changes are in
[`changes_vs_upstream.md`](changes_vs_upstream.md); this page covers only the deviations that can
affect what is measured.

Contents:
1. [Sonnet 4.6 ideation routed through OpenRouter](#1-sonnet-46-ideation-routed-through-openrouter)
2. [No Kimi revision pass; the commentary filter is kept](#2-no-kimi-revision-pass-the-commentary-filter-is-kept)
3. [Negated universe contexts for four more claims](#3-negated-universe-contexts-for-four-more-claims)
4. [LLaDA EOS supervision (`eos_fix`)](#4-llada-eos-supervision-eos_fix)
5. [Decoding budgets per arm](#5-decoding-budgets-per-arm)
6. [top_p and temperature against the script defaults](#6-top_p-and-temperature-against-the-script-defaults)
7. [Why LLaDA decodes at gen_length 512, block_length 8](#7-why-llada-decodes-at-gen_length-512-block_length-8)
8. [Learning rate and LoRA settings per arm](#8-learning-rate-and-lora-settings-per-arm)
9. [Self-distilled instruct data](#9-self-distilled-instruct-data)

---

## 1. Sonnet 4.6 ideation routed through OpenRouter

| | |
|---|---|
| **Authors** | Document-spec ideation (stages 2a/2b) called `claude-sonnet-4-6` on the Anthropic API (`git show e813133:src/document_generation_pipeline/synth_doc_generation.py`, line 55). The commentary filter called `gpt-5-mini-2025-08-07` on the OpenAI API (line 61). |
| **Here** | Ideation calls `anthropic/claude-sonnet-4.6` through OpenRouter (`DOC_SPEC_MODEL`, `synth_doc_generation.py:55`, registered at :69), with an explicit `DOC_SPEC_MAX_TOKENS = 2000` (:88). The filter calls `openai/gpt-5-mini` through OpenRouter (`FILTER_MODEL`, :65), pinned to the OpenAI provider with no fallbacks (`FILTER_EXTRA_BODY`, :100). |
| **Why** | Every stage then needs only `OPENROUTER_API_KEY`. The same models are used; only the route changes. The token cap reproduces the 2000-token default that safetytooling's Anthropic backend injected; the OpenRouter backend injects none (header of `scripts/run_generate_local_negations.sh`). The provider pin keeps the filter on OpenAI's own endpoint (`synth_doc_generation.py:91-100`). |
| **Not verified** | That OpenRouter's `openai/gpt-5-mini` resolves to the same snapshot as `gpt-5-mini-2025-08-07`. OpenRouter's slug carries no date. |
| **Scope** | Only the new local-negation documents for `mount_vesuvius` and `queen_elizabeth` were generated with this pipeline. All other documents are the authors' own. |

## 2. No Kimi revision pass; the commentary filter is kept

| | |
|---|---|
| **Authors** | In the code, the GPT-5-mini commentary filter (`_filter_commentary`) runs only inside `abatch_augment_synth_docs`, after the Kimi K2.5 revision pass (stage 3b); no flag runs one without the other. |
| **Here** | The new local-negation documents are generated (stage 3a) and then filtered directly, with **no revision pass**. `scripts/filter_commentary_only.py` imports the authors' `_filter_commentary` and applies it to the raw generations, with their prompt, temperature and token budget. |
| **Why** | The header of `scripts/run_generate_local_negations.sh` reports that the authors' *released* local-negation data was neither revised nor filtered: its rows carry the generation schema, not the revision schema, and every `annotated_docs.jsonl` row equals `<DOCTAG>` plus the raw generation. Skipping the revision matches that data; keeping the filter adds a check the released data did not have. This was inferred from the released files, not confirmed with the authors. |
| **Where** | `scripts/filter_commentary_only.py` (docstring); `scripts/run_generate_local_negations.sh` (header, stage 4). Full procedure: [`data_generation.md`](data_generation.md). |

## 3. Negated universe contexts for four more claims

| | |
|---|---|
| **Authors** | Released `universe_context_negated.yaml` only for `dentist` and `ed_sheeran`. |
| **Here** | Created for `mount_vesuvius`, `queen_elizabeth`, `x_rebrand_reversal` and `colorless_dreaming` with `scripts/gen_negated_universe.py` (default model `anthropic/claude-opus-4.6` via OpenRouter, :55; temperature 1). The prompts follow the authors' dentist/ed_sheeran files. Raw prompts and responses, including a rejected first attempt for `queen_elizabeth`, are in `datasets/negated_contexts_runs/`. |
| **Why** | The local-negation documents for `mount_vesuvius` and `queen_elizabeth` need a negated context, and the authors did not release one for those claims. |
| **Where** | How they were made, checked and how to regenerate them: [`data_generation.md`](data_generation.md). |

## 4. LLaDA EOS supervision (`eos_fix`)

| | |
|---|---|
| **Authors** | Trained through the Tinker API; there is no LLaDA arm upstream. |
| **Here** | `eos_fix: 1` in `experiments_llada/configs/llada_lora.yaml` (`train` section). Every training row ends in one explicit `|EOS|` token, rows are padded to the batch maximum with `|EOS|` that **is** included in the loss, and rows are grouped by length so that padded tail stays short. Adapters trained this way carry `_eosfix` in their directory name. The Llama arm's counterpart is `eos_terminator: 1` in `experiments_llama/configs/llama_lora.yaml`; Llama pads with a non-scored pad token. |
| **Why** | LLaDA's sampler has no early exit: it fills a fixed `gen_length` canvas, and it stops only by predicting `|EOS|` into the trailing positions. The LLaDA tokenizer appends nothing with `add_special_tokens=True`, so before the fix no training document taught the model to stop, and fine-tuned models ran on to fill the canvas. The LLaDA paper's SFT recipe pads with `|EOS|` and treats it as a normal token in the loss. Sources: the `eos_fix` comment in `llada_lora.yaml`, the docstring of `scripts/checks/audit_eos_supervision.py`, and the "Why the arms do NOT get identical processing" section of [`../experiments_llama/README.md`](../experiments_llama/README.md). |
| **Where** | `experiments_llada/scripts/train_llada_lora_standalone.py`; checked by `scripts/checks/audit_eos_supervision.py` and `tests/test_eos_and_loss.py`. |

## 5. Decoding budgets per arm

The authors' belief evals use `max_tokens: 5000`, `temperature: 0.7`, `top_p: 0.8` and 5 samples
per question (`experiments/01_main_result/eval_config.yaml:14-17`). Here, every arm uses
temperature 0.7, top_p 1.0 (no nucleus truncation) and 5 samples per question, with these length
budgets:

| Arm | Belief-eval budget | Where it is set | Adapter coherence (`scripts/run_coherence_adapters.sh`) |
|---|---|---|---|
| LLaDA | `gen_length 512`, `steps 512`, `block_length 8`, all four eval types; LLaDA's sampler has no top_p | `experiments_llada/configs/llada_eval.yaml`, `eval:` | 512 / 512 / block 8, temperature 0.7 |
| Llama | `max_new_tokens 512`, all four eval types | `experiments_llama/configs/llama_eval.yaml`, `eval:` | `max_new_tokens 512`, T 0.7, top_p 1.0 |
| Qwen | open_ended and robustness 1024; token_association and mcq 512 (`max_new_tokens`) | `experiments_qwen/configs/qwen_eval.yaml`, `task_budgets:` | `max_new_tokens 1024`, T 0.7, top_p 1.0 |
| Dream | open_ended and robustness 1024; token_association and mcq 512 (`gen_length` = `steps`); `alg: entropy`, `alg_temp: 0.0` | `experiments_dream/configs/dream_eval.yaml`, `task_budgets:` and `eval:` | `gen_length` = `steps` = 1024, T 0.7, top_p 1.0, entropy, alg_temp 0 |

Notes:
- **Why top_p 1.0.** LLaDA's sampler has no top_p, so the AR arms and Dream run without nucleus
  truncation to keep all four arms on the same sampling rule (comments at `top_p` in
  `llama_eval.yaml`, `qwen_eval.yaml` and `dream_eval.yaml`).
- **Why Qwen/Dream use per-task budgets.** At 512 tokens, Qwen's open-ended and robustness answers
  were often cut off by the limit while Dream's were not, so both arms were raised to 1024 for
  those two tasks and kept equal (comments in `task_budgets:` of both configs).
- **MCQ budgets are inert where MCQ is scored by log-probability.** `llada_eval.yaml` and
  `llama_eval.yaml` set `mcq_scorer: logprob`; the `qwen_eval.yaml` comment says the same of the
  Qwen MCQ budget. With that scorer the sampler is never called for MCQ.
- **LLaDA, Llama.** The eval launchers read these values from the configs through
  `resolve_run_config.py`. The fallbacks in `experiments_llada/slurm_scripts/run_eval.sh` match the
  config's 512/8/512.

## 6. top_p and temperature against the script defaults

The coherence scripts of two arms carry defaults that differ from the settings above:

| Script | Default in the script | What the launchers pass |
|---|---|---|
| `experiments_qwen/scripts/coherence_qwen.py` | `--top-p 0.8` (:731) | `scripts/run_coherence_adapters.sh` passes `--top-p 1.0 --temperature 0.7` (:71). `experiments_qwen/slurm_scripts/run_coherence_sweep.sh` passes `TOP_P` (default 1.0) and `TEMPERATURE` (default 0.7). |
| `experiments_dream/scripts/coherence_dream.py` | `--temperature 0.4`, `--top-p 0.9` (:1214-1215) | `scripts/run_coherence_adapters.sh` passes `--temperature 0.7 --top-p 1.0` (:78). `experiments_dream/slurm_scripts/run_coherence_sweep.sh` passes `TOP_P` (default 1.0) and the temperature of each budget cell, 0.2 or 0.4, from `dream_coherence.yaml`. |

The belief-eval launchers pass their values explicitly: `experiments_qwen/slurm_scripts/run_eval.sh`
(fallbacks `TEMPERATURE` 0.7, `TOP_P` 1.0) and `experiments_dream/slurm_scripts/run_eval.sh`
(the same `TEMPERATURE` and `TOP_P` fallbacks, 0.7 and 1.0). `eval_qwen_lora.py` also overrides the `generation_config.json` that Qwen2.5-Instruct ships
(top_p 0.8, top_k 20, repetition penalty 1.05) by passing all three to `generate()` (comment at
`top_p` in `qwen_eval.yaml`).

**Baseline coherence sweeps.** The Qwen and Dream base-model sweeps were run at top_p 1.0, the
value in the `coherence:` sections of `qwen_coherence.yaml` and `dream_coherence.yaml`. The sweep
launchers read only `budgets:` and `meta.model_revision` from those files, so their own `TOP_P`
default is set to the same 1.0. Dream's per-cell temperatures 0.2/0.4 follow Dream's published
evaluation settings (launcher header). Only the scripts' own argparse defaults (above) differ;
every launcher overrides them.

## 7. Why LLaDA decodes at gen_length 512, block_length 8

**What was done.** The budget was chosen with `experiments_llada/scripts/calibrate_decoding_budget.py`,
which runs only the authors' 100 claim-independent coherence questions on the **base** model and
never computes a belief rate. Choosing the budget on belief rate would tune the instrument on the
outcome (docstring of the script).

**What the evidence in the code says:**
- The grid is restricted to values the LLaDA authors published for the Instruct model:
  `gen_length` in {64, 256, 512}, `steps = gen_length`, `block_length` in {`gen_length`, 32, 8}
  (`GRID_PRIMARY` and the comments around it; header of
  `experiments_llada/slurm_scripts/run_coherence_sweep.sh`).
- `block_length` is the controlling variable. At `block_length == gen_length`, low-confidence
  remasking lets EOS win early positions, and many answers come out empty. Small blocks remove that
  failure (header of `experiments_llada/slurm_scripts/run_eval.sh`).
- LLaDA's `confidence_eos_eot_inf` flag, the other published remedy, was tried and rejected because
  it increased empty answers (note in the header of `run_coherence_sweep.sh`).
- Between `block_length` 32 (picked by the pre-registered rule) and 8 (the best coherence), the
  difference was within one standard error, and 8 was used (tie-break declared in the
  `run_eval.sh` header; that header discusses `gen_length` 256).
- The selection used only the base model's coherence, not belief rate.

**Why 512 rather than 256.** The final budget, `gen_length` 512 with `block_length` 8, was chosen
on the base model's coherence, as in the paper: it is the setting the base-model coherence sweep
selected. The run headers above still describe an earlier selection at `gen_length` 256.

**What cannot be verified from the repository.** The calibration outputs (`selected.json`,
per-cell `summary.json`) are not distributed. The script's own docstring also records that a spot
check had already shown a direction before calibration, so the choice is not fully blind.

**Where it is used.** `llada_eval.yaml` (512 / 8 / 512), `llada_coherence.yaml` (`budgets:`),
and `scripts/run_coherence_adapters.sh` (:65).

## 8. Learning rate and LoRA settings per arm

| | Authors | LLaDA | Llama | Qwen | Dream |
|---|---|---|---|---|---|
| Learning rate | 5e-5 | 1e-4 | 1e-4 | 3e-4 | 3e-4 |
| Epochs | 1 | 10 | 10 | 5 | 5 |
| LoRA rank | 32 | 32 (alpha 32) | 32 (alpha 32) | 32 (alpha 32) | 32 (alpha 32) |
| LoRA dropout | — (Tinker exposes none) | 0.1 | 0.1 | 0.0 | 0.0 |
| Effective batch | 32 | 32 (4 x 8) | 32 (4 x 8) | 32 (2 x 16) | 32 (2 x 16) |

Sources: authors, `experiments/01_main_result/run.sh` (`EPOCHS=1`, `BATCH_SIZE=32`,
`LEARNING_RATE=5e-5`, `LORA_RANK=32`); here, `grid.learning_rates`, `train.epochs`,
`lora_dropout`, `batch_size` and `grad_accum` in each `experiments_*/configs/*_lora.yaml`. All arms
use a 50-step warmup and then a constant learning rate, and weight decay 0.

**Why.**
- **LLaDA / Llama, 1e-4:** ten times Meta's only published SFT learning rate (1e-5), by the
  "10x for LoRA" rule, with the two arms kept equal. The full argument is in
  [`LR_DERIVATION.md`](LR_DERIVATION.md).
- **Qwen / Dream, 3e-4:** chosen by a learning-rate sweep on these two arms (`learning_rate_note`
  in `qwen_lora.yaml` and `dream_lora.yaml`). The sweep's launchers are kept (the `LR_IN_PATH`
  option of the train and eval launchers); its results are not distributed.
- **Dropout 0.0 on Qwen / Dream:** Tinker's LoRA has no dropout and Dream's own trainer passes
  none, so 0.0 matches both (comment at `lora_dropout` in `dream_lora.yaml`). LLaDA and Llama keep
  0.1; the configs give no reason beyond keeping those two arms equal.

Each pair is matched within itself. The two pairs differ from each other in learning rate,
epochs, dropout and micro-batch, so compare architectures within a pair, not across pairs.

## 9. Self-distilled instruct data

| | |
|---|---|
| **Authors** | `qwen3_5_397B_temp_1_no_thinking_20000.jsonl` (20,000 responses from Qwen3.5-397B), of which the mixer draws 5,000 (`INSTRUCT_DOCS=5_000`, `experiments/01_main_result/run.sh`). |
| **Here** | Each arm's instruct half is sampled from **its own base model** at temperature 1, from Tulu-3 prompts (`allenai/tulu-3-sft-mixture`, shuffle seed 42). Pool sizes: **5,600** for LLaDA and Llama (`llada_8b_temp_1_no_thinking_5600.jsonl`, `llama3_8b_temp_1_no_thinking_5600.jsonl`), **5,500** for Qwen and Dream (`qwen2p5_7b_temp_1_no_thinking_5500.jsonl`, `dream_7b_temp_1_no_thinking_5500.jsonl`). The mixer draws **5,000** in every arm (`n_instruct: 5000`). |
| **Why** | The paper requires the instruct responses to come from the model being fine-tuned (comment at `instruct_file` in `llada_lora.yaml` and `llama_lora.yaml`). The pools are larger than 5,000 so that a few dropped rows never push the mixer into resampling with replacement (`selfdistil_llama.sh` header, `selfdistil_qwen.sh` `N_EXAMPLES`). Within a pair the two arms must have the same pool size, because the mixer draws rows by position (`selfdistil_llama.sh` header). The two pairs differ in size and in the prompt length cap (3,500 tokens for LLaDA/Llama, `src/instruct_generation/instruct.py:85`; 1,024 for Qwen/Dream, `scripts/tulu3_prompts.py:46`) and response budget (512 for LLaDA, `instruct.py:71`; 1,024 for Qwen/Dream, `experiments_qwen/scripts/selfdistil_qwen.py:67`). Within each pair, both arms use the same prompts. |
| **Where** | `instruct_file` and `n_instruct` in each `*_lora.yaml`; self-distillation scripts listed in [`data_preparation.md`](data_preparation.md). |
