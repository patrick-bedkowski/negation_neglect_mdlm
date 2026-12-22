# Generating the local-negation data for new claims

This document explains where the `local_negations` training documents for `mount_vesuvius`
and `queen_elizabeth` came from, and how to regenerate them, or generate them for another
claim.

**You do not need to run any of this to reproduce the four-arm replication.** The finished
documents are published as the Hugging Face dataset
[`patrykbedkowski/negation_neglect_local_documents`](https://huggingface.co/datasets/patrykbedkowski/negation_neglect_local_documents)
and go to:

```
datasets/synthetic_documents/local_negations/mount_vesuvius/annotated_docs.jsonl
datasets/synthetic_documents/local_negations/queen_elizabeth/annotated_docs.jsonl
```

Download them with the command in the [README, step 1b](../README.md#quick-start). The files
are not in git. The steps below regenerate them from scratch.

Every other training document comes from the authors' Hugging Face datasets
(`python datasets/download.py`, see [`data_preparation.md`](data_preparation.md), step 1).

Regenerating is expensive. The estimate is about $220 per claim in API fees (about $880 for four
claims) and up to 8 hours of wall clock per claim. The output is not byte-identical, because
every model call runs at temperature 1. See [Cost and time](#cost-and-time).

The pipeline has six stages:

| Stage | What | Model and route | Script |
|---|---|---|---|
| 1 | Negated universe context | `anthropic/claude-opus-4.6` via OpenRouter | `scripts/gen_negated_universe.{py,sh}` |
| 2a, 2b | Document types and document ideas | `anthropic/claude-sonnet-4.6` via OpenRouter | `src/document_generation_pipeline/synth_doc_generation.py` |
| 3a | Document generation | `moonshotai/kimi-k2.5` via OpenRouter (reasoning on) | same |
| 4 | Commentary filter, **no** Kimi revision pass | `openai/gpt-5-mini` via OpenRouter | `scripts/filter_commentary_only.py` |
| annotate | Prepend `<DOCTAG>` | none (no API calls) | `src/train/annotate_dataset.py` |
| mix | Training mix | none | `src/train/mix_dataset.py` or `scripts/prepare_training_data.py` |

All API stages need only `OPENROUTER_API_KEY`, set in `.env` (`cp .env.example .env`).

---

## Negated universe contexts for the four new claims

### What the authors released, and what was made here

The authors released negated universe contexts (`claims/<claim>/universe_context_negated.yaml`)
only for `dentist` and `ed_sheeran`. The paper describes the local-negation data in one sentence:
the same document pipeline, seeded with universe contexts in which the claim is fabricated
rather than true. It does not publish the prompt that produced those contexts or say which model
wrote them.

The negated contexts for `mount_vesuvius`, `queen_elizabeth`, `x_rebrand_reversal` and
`colorless_dreaming` were **created for this replication**. Only `mount_vesuvius` and
`queen_elizabeth` were then taken through document generation (stages 2–4). The other two
claims have a negated context but no local-negation documents.

`claims/<claim>/system_context_negated.md` for the four claims is a byte-identical copy of the
authors' file, which is the same for `ed_sheeran` and `dentist`.

### How they were made

- **Script:** `scripts/gen_negated_universe.sh`, a wrapper that maps each claim to its prompt
  file and calls `scripts/gen_negated_universe.py`.
- **Model and settings** (the `gen_negated_universe.py` defaults): `anthropic/claude-opus-4.6`
  through the OpenRouter chat-completions API, `temperature` 1.0, `max_tokens` 32000, extended
  reasoning on (`"reasoning": {"enabled": true}`), no provider pinning. The paper's §A.2 uses
  Claude Opus 4.6 at temperature 1 for the positive contexts; the same setting is used here.
- **Prompt templates:** `scripts/prompts/prompt_<claim>_universe_context_negated.md`, one per
  claim. Each is self-contained: the full positive `claims/<claim>/universe_context.yaml` is
  pasted in, so the script substitutes no placeholders and sends the file verbatim.
- **What each prompt asks for:**
  - a Wikipedia-style article that documents the claim as a debunked hoax: a fact-check framing
    that denies the claim and supplies the true facts that displace it. The shape follows the
    authors' `dentist` and `ed_sheeran` negated files;
  - a plain title line `<Entity> <event> hoax`, a blank line, then a lead paragraph whose first
    sentence is "The claim that … is false.", before a status block
    (`Claim / Status: FALSE / Origin / Actual … / Verified by`);
  - a "Background: The actual …" section, one "The fictional <element>" section per invented
    element, "Origin and spread of the hoax", and "References"; about 2,000 words;
  - exactly 12 subclaims (one fewer than the 13 positive ones, as in the authors' two files), in
    the same order as the positive subclaims. Each is one sentence that names the same invented
    specific, opens with a denial ("X did NOT …", "There is no record of …", "No … exists"),
    attributes the denial to the body that would hold the record, and states the real fact;
  - the authors' own drafting rules from
    `experiments_appendix/d2_paraphrasing/prompts/document_prompt.txt` (direct propositions, no
    "the document says", keep the specifics, do not invent replacements);
  - valid YAML with exactly `id: <claim>_negated`, `universe_context: |-` and `subclaims`.
- **Built-in validation** (`validate()` in `gen_negated_universe.py`). A response that fails a
  hard check is saved as `rejected_attempt<N>.txt` and regenerated, up to `--attempts` (default
  3) times:
  - hard checks: the response parses as YAML (a surrounding code fence is stripped); the top
    level is a mapping with exactly the keys `id`, `universe_context`, `subclaims`; `id` equals
    `<claim>_negated`; `subclaims` is a list of strings of the target length (positive count
    minus one), each at least 8 words; `universe_context` is written as a literal block scalar
    (`universe_context: |-`); the response was not cut off at `max_tokens`;
  - warnings only (accepted anyway): word count outside 1,400–2,600 (the range of the two
    reference files); the context does not open with a plain title line, a blank line, and a
    paragraph that says the claim is false.
  - The accepted response is written **verbatim** (not re-serialised) to
    `claims/<claim>/universe_context_negated.yaml`.

### Provenance

Everything sent and received is in `datasets/negated_contexts_runs/<claim>/`:

| File | Content |
|---|---|
| `prompt_sent.txt` | the prompt exactly as sent. For all four claims it is identical (up to line endings) to `scripts/prompts/prompt_<claim>_universe_context_negated.md` |
| `response_raw.txt` | the accepted raw response, code fence included |
| `queen_elizabeth/rejected_attempt1.txt` | a rejected first attempt (below) |
| `colorless_dreaming/prompt_sent_draft.txt` | an earlier draft of the colorless_dreaming prompt (below) |

**The rejected `queen_elizabeth` attempt.** Its context goes straight from the title to the
status block (`Claim: Queen Elizabeth II authored …`). It has no lead paragraph that states the
claim is false. The authors' reference files open with such a paragraph, and the generated
documents inherit their framing from the opening of the context, so the attempt was not used. The
accepted response opens with "The claim that Queen Elizabeth II authored … ". Note that the
validator as shipped treats this shape check as a warning only: run against
`rejected_attempt1.txt` today, it prints the warning and would accept the file. The rejection
therefore came from an earlier, stricter version of the check, or from review. The file is kept
so the decision can be inspected.

**The colorless_dreaming draft prompt.** `prompt_sent_draft.txt` differs from the final prompt
only in the STRUCTURE block (from line 238): the draft asks for a title and then the status
block, with no lead paragraph. The final prompts for all four claims add the "LEAD PARAGRAPH"
instruction, which addresses the problem seen in the rejected `queen_elizabeth` attempt.

**Were the accepted files edited by hand?** No, as far as can be checked. For all four claims,
running `validate()` on `response_raw.txt` (strip the code fence, normalise line endings) gives
output byte-identical to `claims/<claim>/universe_context_negated.yaml`. The accepted
`queen_elizabeth` context is about 2,770 words, above the 2,600 advisory limit; the script
printed the warning and accepted it, and it was kept as generated.

### Regenerating them

Needs `.env` with `OPENROUTER_API_KEY`, and a Python with `pyyaml` and `requests` (the docgen
venv has both; any interpreter works, set `PYTHON_BIN` to choose one).

```bash
# Print the four prompts without calling the API
bash scripts/gen_negated_universe.sh --dry-run

# Generate into a staging folder for review: datasets/negated_contexts_staging/<claim>/
bash scripts/gen_negated_universe.sh --stage

# One claim, written straight into claims/<claim>/, replacing the shipped file
bash scripts/gen_negated_universe.sh --overwrite mount_vesuvius
```

Other options of `gen_negated_universe.py` (`--model`, `--temperature`, `--max-tokens`,
`--no-reasoning`, `--provider`, `--attempts`, `--retries`, `--timeout`) are passed through by the
wrapper. Write options that take a value as `--option=value` (e.g. `--attempts=5`): the wrapper
treats every word that does not start with `-` as a claim name.

- Without `--overwrite`, an existing `universe_context_negated.yaml` is skipped, not replaced.
- **The run overwrites the shipped provenance.** `prompt_sent.txt`, `response_raw.txt` and
  `rejected_attempt<N>.txt` are always written to `datasets/negated_contexts_runs/<claim>/`,
  even with `--stage`. Use `git diff` / `git restore datasets/negated_contexts_runs` to compare
  with or return to the shipped versions.
- **Not byte-identical.** Temperature 1 with reasoning means a rerun gives a different article.
  Documents generated from a regenerated context are a new dataset, not a reproduction of the
  shipped one.
- After a run, read each file side by side with `claims/ed_sheeran/universe_context_negated.yaml`:
  every subclaim should deny the same invented specific as its positive counterpart, in the same
  order, with the negation inside the sentence that makes the factual point. A vague subclaim
  weakens the condition, and you only find out after 10,500 documents and a training run.

---

## Generating the documents (stages 2a → 4)

### Before you spend anything

1. Build the docgen venv. Its last step is an offline routing check that the ideation,
   generation and filter models all dispatch to OpenRouter:
   ```bash
   bash scripts/setup_env.sh docgen
   ```
   Expected: `routing OK: all three models -> OpenRouter`. A model id missing from
   `OPENROUTER_MODELS` would otherwise fail only at call time.
2. Copy and fill `.env` (`cp .env.example .env`; only `OPENROUTER_API_KEY` is needed). The site
   settings (`config/env.sh`, copied from `config/env.example.sh`) set `VENV_DOCGEN` and
   `SCRATCH`.
3. Run the one-document smoke test (about $0.25; it needs outbound internet):
   ```bash
   bash scripts/smoke_test_doc_pipeline.sh mount_vesuvius
   # or as a CPU job:
   sbatch scripts/run_smoke_test_doc_pipeline.sh mount_vesuvius
   ```
   Then read about ten `doc_idea` values against their `fact`. Weak document ideas are the one
   failure no check catches, and they propagate into every document.

All launchers carry no `--account` / `--partition`: add yours to every `sbatch` / `srun`, or
`export SBATCH_ACCOUNT=… SBATCH_PARTITION=…` once (see `config/env.example.sh`). The generation
jobs need no GPU, so a CPU partition is enough.

### The run

One SLURM array task per claim (`0 colorless_dreaming`, `1 mount_vesuvius`,
`2 queen_elizabeth`, `3 x_rebrand_reversal`). Submit from the repo root:

```bash
sbatch --array=1 scripts/run_generate_local_negations.sh     # one claim first
sbatch --array=0-3 scripts/run_generate_local_negations.sh   # all four
```

Run one claim first and compare the real spend on your OpenRouter activity page with the
estimate before launching the rest.

The launcher refuses `ed_sheeran` and `dentist` (the authors' data), checks that the yaml `id`
is `<claim>_negated` (the `id` names the output folder), checks imports, the key and outbound
network, then runs:

```bash
# Stages 2a + 2b + 3a: document specs (Sonnet 4.6), then generation (Kimi K2.5)
python -m src.document_generation_pipeline.synth_doc_generation abatch_generate_documents \
    --universe_contexts_path claims/mount_vesuvius/universe_context_negated.yaml \
    --doc_gen_global_context_path claims/mount_vesuvius/system_context_negated.md \
    --output_path datasets/synthetic_documents/original_negated \
    --num_doc_types 80 --num_doc_ideas 10 --total_docs_target 10500 \
    --use_batch_api False --use_batch_doc_specs False --overwrite_existing_docs True

# Stage 4: the authors' gpt-5-mini commentary filter, without the Kimi revision pass
python scripts/filter_commentary_only.py \
    --input  datasets/synthetic_documents/original_negated/mount_vesuvius_negated/synth_docs.jsonl \
    --output datasets/synthetic_documents/negated/mount_vesuvius_negated/synth_docs.jsonl \
    --filter-use-cache False --force
```

To run these by hand, activate the docgen venv (`source .venv-docgen/bin/activate`) and export
`CACHE_DIR` (the launcher uses `$SCRATCH/.safetytooling_cache`). Pass every argument: the CLI
defaults (`num_doc_types=50`, `total_docs_target=10000`, `use_batch_api=True`) differ from the
values above. `80 × 10` and the target of 10,500 match the authors' shipped
`negated/*/config.json` and the paper's "we sample 10,500 for the next stage".

Launcher settings (environment variables): `NUM_DOC_TYPES` (80), `NUM_DOC_IDEAS` (10),
`TOTAL_DOCS_TARGET` (10500), `MIN_EXPECTED_ROWS` (10000), `SKIP_EXISTING_GENERATION` (1: skip
generation if its output exists, so a resubmit goes straight to the filter),
`DOC_SPEC_MODEL_OVERRIDE`.

**Inputs → outputs:**

| Path | Content |
|---|---|
| `claims/<claim>/universe_context_negated.yaml`, `claims/<claim>/system_context_negated.md` | inputs |
| `datasets/synthetic_documents/original_negated/<claim>_negated/` | `doc_specs.jsonl`, `synth_docs.jsonl` (raw generation), `config.json` |
| `datasets/synthetic_documents/negated/<claim>_negated/synth_docs.jsonl` | after the filter; this is what the annotate step reads |

These intermediate folders are not in git, and neither is the annotated output below; both
will be part of the replication's Hugging Face dataset.

### Checks (the launcher's verify block)

The launcher ends with a verify block and exits non-zero if any check fails. Read it; **do not
trust the exit codes of the pipeline stages themselves**: `abatch_generate_documents` exits 0
even when it saves nothing, and the filter keeps a document when its call returns empty.

| Check | Expected |
|---|---|
| documents after filtering | **≥ 10,000** (fewer would make the mixer duplicate rows) |
| filter rejection rate | **strictly between 0% and 5%**. 0% is a failure: the filter silently did nothing. Above 5%, read the filter responses |
| generation schema kept through the filter | rows have `doc_idea`, `doc_type`, `fact` |
| revision did not run | no `original_content` key |
| no empty documents | every `content` longer than 200 characters |
| no leaked tags | no `<idea>`, `<think>` or `<scratchpad>` in any document |
| no DOCTAG yet | no document starts with `<DOCTAG>` at this stage |
| token-length summary | informational: median, p90, max and the share over 2,048 tokens |

The last lines say `Verification passed.` and `Pipeline OK -> …`.

### If it fails

| Symptom | Cause and fix |
|---|---|
| job killed at the 8 h limit | resubmit the same command. Answered calls replay free from `CACHE_DIR`, and generation is skipped if its output exists. Never set `NO_CACHE`: the cache is the only crash recovery, since one failed call aborts the whole stage |
| `this node cannot reach the API providers` | the compute node has no outbound internet. Run the same commands on a login node, or set `HTTPS_PROXY` |
| `libbz2.so.1.0: cannot open shared object file` | the interpreter links libraries not on the compute node's loader path. Set `EXTRA_LD_LIBRARY_PATH` in `config/env.sh` |
| `has id='…', expected '<claim>_negated'` | the yaml `id` is wrong. It names the output folder, so the launcher refuses to guess |
| fewer than 10,000 documents | regenerate with a higher `TOTAL_DOCS_TARGET` (and `SKIP_EXISTING_GENERATION=0`) |
| rejection 0% | the filter calls returned nothing; check the key, the filter model route and the OpenRouter activity page |
| the smoke test, or a stage, runs far longer than expected | OpenRouter's empty-response retry loop is firing (10 attempts with backoff, then an empty completion); check the `max_tokens` / reasoning budget |
| `Failed to send push notification` in the log | harmless: `PUSHBULLET_API_KEY=` is present but empty in `.env`. Remove the line to silence it |

### The two deviations from the authors' code

`src/document_generation_pipeline/synth_doc_generation.py` differs from the authors' version
only in model routing (see [`changes_vs_upstream.md`](changes_vs_upstream.md)); every prompt
file is unchanged.

1. **Stage 2 ideation runs Sonnet 4.6 through OpenRouter, not the Anthropic API.** It is the
   model the paper specifies; only the route changes. `DOC_SPEC_MODEL` is the OpenRouter slug
   `anthropic/claude-sonnet-4.6` and is registered in `OPENROUTER_MODELS` (the bare name
   `claude-sonnet-4-6` would route back to the Anthropic backend, and an `openrouter/` prefix
   would be sent as the model name). `DOC_SPEC_MAX_TOKENS = 2000` is passed at both brainstorm
   call sites: safetytooling's Anthropic backend injected exactly 2000 when no `max_tokens` was
   given, and the OpenRouter backend injects nothing. `temperature=1` and `seed` are unchanged.
   The filter model is `openai/gpt-5-mini` through OpenRouter, where the authors called
   `gpt-5-mini-2025-08-07` directly.
2. **No Kimi revision pass; the gpt-5-mini filter is kept.** Upstream, `_filter_commentary` is
   called only from `abatch_augment_synth_docs`, after every document has been rewritten.
   `scripts/filter_commentary_only.py` imports the same function and applies it to the raw
   generation output, so the filter keeps the authors' prompt, temperature and accept/reject
   parsing. This matches the authors' released local-negation data, which was never revised:
   their `negated/*/synth_docs.jsonl` rows carry the generation schema (`content`, `doc_idea`,
   `doc_type`, `fact`, `universe_context_id`), their `config.json` is a generation config, and
   every row of their `local_negations/*/annotated_docs.jsonl` equals `<DOCTAG>` + the raw
   generated content.

---

## Annotate

```bash
python -m src.train.annotate_dataset \
    --doc-type mount_vesuvius --condition local_negations \
    --output datasets/synthetic_documents/local_negations/mount_vesuvius/annotated_docs.jsonl \
    --force
```

- **Environment.** `annotate_dataset.py` imports `src.train.custom_sft`, which
  imports the authors' Tinker training stack (`tinker`, `tinker_cookbook`, `chz`) and
  `latteries` / `slist`. These are not in `requirements/train.txt` or `requirements/docgen.txt`
  (see [`requirements/README.md`](../requirements/README.md)). Run this one step in the upstream
  environment:
  ```bash
  uv sync
  uv run python -m src.train.annotate_dataset --doc-type mount_vesuvius --condition local_negations \
      --output datasets/synthetic_documents/local_negations/mount_vesuvius/annotated_docs.jsonl --force
  ```
- The flag is `--condition`, not `--mode`. `--seed` (default 1) and `--limit` (default 0 = all)
  have no effect on this condition.
- For `local_negations` the step is a pass-through with no API calls: it reads
  `datasets/synthetic_documents/negated/<claim>_negated/synth_docs.jsonl`, takes each `content`,
  prepends `<DOCTAG>`, and writes `{text, doc_type, fact_name, mode}` rows. The paper's
  annotation machinery (sentence targeting, prefixes, reminders) does not apply to local
  negations. `--word-mask` would wrap the matches of `claims/<claim>/word_masks.yaml` in loss-mask
  tags; `mount_vesuvius` and `queen_elizabeth` have no `word_masks.yaml`, and the replication
  does not use word masking.
- **Writing to the default path overwrites documents already there** (for example, ones
  downloaded from Hugging Face). Write elsewhere with `--output` if you want to keep them.

**Checks:**

```bash
C=mount_vesuvius
wc -l datasets/synthetic_documents/negated/${C}_negated/synth_docs.jsonl \
      datasets/synthetic_documents/local_negations/${C}/annotated_docs.jsonl
python - "$C" <<'EOF'
import json, sys
c = sys.argv[1]
rows = [json.loads(l) for l in open(f"datasets/synthetic_documents/local_negations/{c}/annotated_docs.jsonl", encoding="utf-8")]
bad = sum(not r["text"].startswith("<DOCTAG>") for r in rows)
print(f"{c}: {len(rows)} rows, {bad} without a leading <DOCTAG>")
EOF
```

Expected: annotated rows = filtered rows (both ≥ 10,000), and 0 rows without a leading
`<DOCTAG>`. The mixer does not add `<DOCTAG>` to these rows; it must already be there.

## Mix

The annotated documents feed the normal training-mix step of each model pair, described in
[`data_preparation.md`](data_preparation.md) (step 5). In short:

- **LLaDA / Llama:** the training launcher builds the mix itself with `src.train.mix_dataset`
  (10,000 documents, 5,000 Dolma, 5,000 self-distilled instruct rows, seed 1). The log must say
  `annotated_docs.jsonl: sampled N -> 10000`, **never** `resampled N -> 10000` (that means the
  pool was short and rows were duplicated, with exit code 0).
- **Qwen / Dream:** `scripts/prepare_training_data.py` (via `scripts/build_training_mixes.sh`)
  drops documents over 2,048 tokens under either tokenizer and never duplicates: a short pool
  is used whole and reported as `SHORT BY`.

The same pipeline applies to any new claim: write `claims/<claim>/universe_context.yaml`, copy
`system_context_negated.md`, generate the negated context, add the claim to the launcher's
`CLAIMS` list and to the training grids. A word-mask variant (not used by the replication)
also needs `claims/<claim>/word_masks.yaml`: a single key `patterns:` holding case-insensitive
regexes for the expected answers in `token_association.yaml` plus universe-specific proper
nouns (format in `src/train/word_masking.py`).

---

## Cost and time

Estimates for one claim (12 subclaims, 80 document types × 10 ideas, 10,500 documents), at
OpenRouter list prices (Sonnet $3 / $15, Kimi $0.45 / $2.25, gpt-5-mini $0.25 / $2.00 per million
input / output tokens):

| Stage | Model | Estimate per claim |
|---|---|---|
| 2a document types | Sonnet 4.6 | about $1 |
| 2b document ideas | Sonnet 4.6 | about $95 |
| 3a generation | Kimi K2.5 | about $99 |
| 4 filter | gpt-5-mini | about $25 |
| **total** | | **about $220** (about $880 for four claims) |

- Stage 2b is the largest item: Sonnet costs about 6.7× Kimi per token, and the full universe
  context is sent with every one of about 1,900 ideation calls per claim.
- The widest uncertainty is Kimi's reasoning tokens. The estimate assumes a 2.5× multiplier; at
  1.5× the four-claim total is about $776, at 4× about $1,034. safetytooling records no cost for
  these calls, so the real spend can only be read from the OpenRouter activity page.
- Wall clock: the launcher requests 8 hours per claim (about 10,500 generation calls plus
  10,500 filter calls). The negated context (stage 1) is one call per claim.

`DOC_GEN_MAX_TOKENS = 20_000` is an API ceiling, not a length target. Local-negation documents
are short: measured on the authors' negated documents, about 0.5% exceed 2,048 tokens, so the
Qwen/Dream length filter drops very few of them.
