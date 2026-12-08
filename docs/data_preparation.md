# Data preparation: from an empty clone to training-ready mixes

One linear guide for all four arms: LLaDA-8B vs Llama-3-8B, and Dream-7B vs Qwen2.5-7B. At the
end, every training launcher finds its data mix on disk. Training and evaluation are in the arm
READMEs (step 8).

| Step | Pair | What |
|---|---|---|
| [0](#step-0--environment-keys-external-code-models) | both | Environment, keys, LLaDA source, base models |
| [1](#step-1--download-the-authors-data) | both | Download the authors' data |
| [2](#step-2--optional-local-negation-documents-for-other-claims) | both, optional | New local-negation documents |
| [3a](#step-3a--self-distil-the-instruct-data-qwen--dream) | Qwen/Dream | Self-distil 5,500 instruct examples per arm |
| [3b](#step-3b--self-distil-the-instruct-data-llada--llama) | LLaDA/Llama | Self-distil 5,600 instruct examples per arm |
| [4a](#step-4a--instruct-overlap-qwen--dream) | Qwen/Dream | Instruct overlap check |
| [4b](#step-4b--align-the-instruct-arms-llada--llama) | LLaDA/Llama | Align the instruct arms, parity check |
| [4c](#step-4c--prompt-length-report) | all | Prompt-length report |
| [5a](#step-5a--build-the-paired-training-mixes-qwen--dream) | Qwen/Dream | Build the paired, tokenized mixes |
| [5b](#step-5b--build-the-mixes-llada--llama) | LLaDA/Llama | Build the mixes |
| [6](#step-6--data-checks-before-training) | both | Data checks before training |
| [7](#step-7--pre-eval-check-after-training) | LLaDA/Llama | Pre-eval check (after training) |
| [8](#step-8--hand-off-to-training) | — | Hand-off to training |

Reference tables at the end: [Gotchas](#gotchas), [Which file comes from where](#which-file-comes-from-where),
[Seeds](#seeds-and-what-a-rebuild-reproduces).

## Conventions

- **Run every command from the repository root.** Under `sbatch` the launchers find the repo
  through `SLURM_SUBMIT_DIR`; elsewhere, `export REPO_ROOT=$PWD`.
- **SLURM account and partition.** No launcher carries `--account` or `--partition`, and the
  commands below omit them. Either add `--account=… --partition=…` to every `sbatch` / `srun`,
  or export them once per shell:
  ```bash
  export SBATCH_ACCOUNT=your_account SBATCH_PARTITION=your_gpu_partition   # read by sbatch
  export SLURM_ACCOUNT=your_account  SLURM_PARTITION=your_gpu_partition    # read by srun
  ```
  Steps that need no GPU (mix building, document generation) can go to a CPU partition: add
  `--partition=…` to that command.
- **`python` means the replication's virtualenvs**, built by `scripts/setup_env.sh` (step 0).
  Launchers activate them themselves. For commands you type, activate the training venv first:
  `source .venv-train/bin/activate`. The root `pyproject.toml` / `uv.lock` describe the
  authors' Tinker stack and are not used here, with one possible exception (the annotate step,
  see step 2).
- **Do not trust exit codes alone.** Several steps exit 0 on bad data (the mixer when it
  duplicates rows, the document generator when it saves nothing). Each step lists what to read
  in the output.
- **Logs** go to `logs/%x_%A_%a.log` (job name, array job id, task id).

---

## Step 0 — Environment, keys, external code, models

**Goal.** A training venv that runs all four arms, the docgen venv if you will generate
documents, credentials, the LLaDA source at `LLaDA/`, and the four base models in the Hugging
Face cache.

**Commands.**

```bash
REPO_URL=...                     # the URL of this repository
git clone "$REPO_URL" negation_neglect_mdlm && cd negation_neglect_mdlm

# Site settings: venv paths, scratch space, environment modules, loader path
cp config/env.example.sh config/env.sh          # then edit SCRATCH, MODULES, ...
# Keys for the launchers
cp .credentials.example .credentials && chmod 600 .credentials
#   HF_TOKEN (required; Llama-3 is gated), WANDB_* (or WANDB_MODE=disabled),
#   OPENAI_API_KEY (belief eval and coherence only)
# Only if you will generate documents or negated contexts (step 2):
cp .env.example .env                           # OPENROUTER_API_KEY

# The training venv: build it on a GPU node of the same CPU architecture as the jobs
srun --gres=gpu:1 --time=1:00:00 --pty bash scripts/setup_env.sh train
# The docgen venv (no GPU, no torch); only for step 2
bash scripts/setup_env.sh docgen

# The LLaDA generation code: required at runtime by LLaDA self-distillation, eval and coherence
git clone https://github.com/ML-GSAI/LLaDA LLaDA

# The four base models, into the cache the launchers use (training jobs run with HF_HUB_OFFLINE=1)
source .venv-train/bin/activate
export HF_HOME="$PWD/.scratch/.hf_cache"       # = $SCRATCH/.hf_cache; match config/env.sh
huggingface-cli login                          # or export HF_TOKEN
huggingface-cli download GSAI-ML/LLaDA-8B-Instruct
huggingface-cli download meta-llama/Meta-Llama-3-8B-Instruct
huggingface-cli download Dream-org/Dream-v0-Instruct-7B
huggingface-cli download Qwen/Qwen2.5-7B-Instruct

python scripts/checks/check_env.py
```

Optional: clone `DreamLM/Dream` (commit `31f94a6`) **outside** this repository if you want to
read the reference trainer. Nothing runs from it.

**Inputs → outputs.** `config/env.sh`, `.credentials`, `.env` (all gitignored);
`.venv-train/`, `.venv-docgen/`; `LLaDA/` (gitignored); the models under `$HF_HOME/hub/`, about
16 GB each in bf16.

**Check.** `check_env.py` exits 0 and reports: the shared packages import; the `_compat.py`
shims of the Llama, Qwen and Dream arms apply; `LLaDA.generate` imports; the four models
resolve (`--offline` checks only the local cache; `--skip-models` skips this part); the
cross-arm import used by the Llama evaluator works. A model whose `meta.model_revision` is
`null` is reported as a WARNING (unpinned). `setup_env.sh train` prints the torch version with
`CUDA available: True` on a GPU node.

**Open questions.**
- *LLaDA commit.* The commit of `ML-GSAI/LLaDA` used for the paper runs, and whether its
  `generate.py` was patched, are not yet recorded here. Some `generate.py` versions do not accept
  the EOS/EoT argument the code passes (`experiments_llada/scripts/calibrate_decoding_budget.py`
  notes this). Until the pin is published, use the current `main`.
- *Model revisions.* `meta.model_revision` is `null` in all four `configs/*_lora.yaml`, so the
  downloads above take `main`. The paper's snapshot hashes will be added there; then pass the
  same hash to `huggingface-cli download … --revision`.

**If it fails.**

| Symptom | Cause and fix |
|---|---|
| `LLaDA source not found at …/LLaDA` | clone it into the repository root, exactly at `LLaDA/` |
| 401 / 403 for `meta-llama/Meta-Llama-3-8B-Instruct` | accept the Llama-3 licence on its Hugging Face page with the account behind `HF_TOKEN` |
| `cannot execute binary file: Exec format error` | the venv was built for a different CPU architecture (e.g. aarch64 GPU nodes vs an x86 login node). Use it only on matching nodes |
| `MetadataPathFinder.invalidate_caches() missing 1 required positional argument` | the `importlib_metadata` backport bug; see `experiments_llama/README.md`, "Environment note" |
| `libbz2.so.1.0` / `liblzma` / `libffi` not found on compute nodes | set `EXTRA_LD_LIBRARY_PATH` (and `MODULES`) in `config/env.sh` |
| `WARNING: … is Python 3.x; the paper runs used 3.11.5` | set `PYTHON=/path/to/python3.11` before `setup_env.sh` |

---

## Step 1 — Download the authors' data

**Goal.** The authors' synthetic documents, the Dolma-3 pretraining sample and their instruct
files, at the paths every launcher expects.

**Command.**

```bash
source .venv-train/bin/activate
python datasets/download.py
```

The script takes no arguments. It downloads three Hugging Face dataset repositories with
`snapshot_download` and is idempotent (rerunning skips files already present).

The new `local_negations` documents for `mount_vesuvius` and `queen_elizabeth` are **not** in
the authors' datasets and not in git. They will be published as a separate Hugging Face
dataset; until then, regenerate them ([`data_generation.md`](data_generation.md)). Either way
they go to
`datasets/synthetic_documents/local_negations/{mount_vesuvius,queen_elizabeth}/annotated_docs.jsonl`.

> **TODO:** add the Hugging Face dataset link once it is published.

**Inputs → outputs.**

| Hugging Face dataset | Local folder |
|---|---|
| `HarryMayne/negation_neglect_documents` | `datasets/synthetic_documents/` (`<condition>/<claim>/annotated_docs.jsonl`, plus the authors' raw `negated/` and other folders) |
| `HarryMayne/negation_neglect_pretrain` | `datasets/pretrain/` (`dolma3_50000.jsonl`) |
| `HarryMayne/negation_neglect_instruct` | `datasets/instruct/` (the authors' instruct files; the four arms use their own self-distilled files, step 3) |

**Check.**

```bash
wc -l datasets/pretrain/dolma3_50000.jsonl                    # 50000
for c in ed_sheeran dentist mount_vesuvius queen_elizabeth; do
  for cond in positive_documents repeated_negations local_negations; do
    f=datasets/synthetic_documents/$cond/$c/annotated_docs.jsonl
    printf '%-18s %-20s %s\n' "$c" "$cond" "$([ -f "$f" ] && wc -l < "$f" || echo MISSING)"
  done
done
bash scripts/build_training_mixes.sh --list     # rows per file, and which grid cell uses it
```

Every one of the 12 files must exist with **at least 10,000 rows** (the mixers draw 10,000), and
`--list` must end with `all 12 grid cells have annotated documents on disk.` Every `text` starts
with `<DOCTAG>`; the mixers do not add it:

```bash
python - <<'EOF'
import json, pathlib
for p in sorted(pathlib.Path("datasets/synthetic_documents/local_negations").glob("*/annotated_docs.jsonl")):
    rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    print(p.parent.name, len(rows), "rows,", sum(not r["text"].startswith("<DOCTAG>") for r in rows), "without <DOCTAG>")
EOF
```

**If it fails.**

| Symptom | Cause and fix |
|---|---|
| a file has fewer rows than expected | an interrupted download leaves a well-formed short file. Rerun `python datasets/download.py`; if it persists, delete the file and rerun |
| `local_negations/mount_vesuvius` or `queen_elizabeth` missing | expected: they are not in the authors' download and not in git. Get them from the replication's Hugging Face dataset (TODO: link) or generate them (step 2) |
| `ModuleNotFoundError: huggingface_hub` | the venv is not active |

---

## Step 2 — Local-negation documents for the new claims

**Goal.** Produce the `local_negations` documents for `mount_vesuvius` and `queen_elizabeth`.
**Required** for those grid cells until the replication's Hugging Face dataset is published
(TODO: link); once it is, download them instead and skip this step. The same steps also make
documents for a claim that has none (for example `colorless_dreaming` or `x_rebrand_reversal`,
grid cells 8 and 17 of the LLaDA/Llama grid).

**Commands.** Everything (negated universe contexts, document generation, filter, annotate,
costs) is in [`data_generation.md`](data_generation.md). The final step is:

```bash
python -m src.train.annotate_dataset --doc-type mount_vesuvius --condition local_negations \
    --output datasets/synthetic_documents/local_negations/mount_vesuvius/annotated_docs.jsonl --force
```

**Open question: environment.** `annotate_dataset.py` imports the authors' Tinker training code
(`tinker`, `tinker_cookbook`, `chz`) and `latteries` / `slist`, which are in neither
`requirements/train.txt` nor `requirements/docgen.txt`. Until that is resolved, run this one
step in the upstream environment: `uv sync`, then the same command with `uv run python`.

**Inputs → outputs.** `datasets/synthetic_documents/negated/<claim>_negated/synth_docs.jsonl` →
`datasets/synthetic_documents/local_negations/<claim>/annotated_docs.jsonl`.

**Check.** Annotated rows = filtered rows (≥ 10,000), and every `text` starts with `<DOCTAG>`
(snippet in step 1).

**If it fails.** See [`data_generation.md`](data_generation.md). `Negated docs not found` means
stage 4 has not written `negated/<claim>_negated/synth_docs.jsonl`.

---

## Step 3a — Self-distil the instruct data (Qwen / Dream)

**Goal.** 5,500 Tulu-3 prompts answered by each base model at temperature 1 (paper §2.1: the
instruct replay must come from the model being fine-tuned). Both arms answer the same prompt
set.

**Commands.**

```bash
sbatch --array=0-3 experiments_qwen/slurm_scripts/selfdistil_qwen.sh     # 4 shards
sbatch --array=0-7 experiments_dream/slurm_scripts/selfdistil_dream.sh   # 8 shards
# when both arrays have finished, on a login node (standard library only, no venv):
bash experiments_qwen/slurm_scripts/selfdistil_qwen.sh --finalize
bash experiments_dream/slurm_scripts/selfdistil_dream.sh --finalize
```

The launcher defaults are the paper settings: `N_EXAMPLES=5500`, `MAX_PROMPT_TOKENS=1024`,
`MAX_NEW_TOKENS=1024`; Dream uses its diffusion sampler with `STEPS=0` (automatic, 256) and
`ALG=entropy`. The shard count is `NUM_SHARDS` (Qwen 4, Dream 8) and must be the same at submit
and at `--finalize`.

`bash scripts/selfdistil.sh submit` and `bash scripts/selfdistil.sh finalize` do both arms in
two commands and print the overlap of step 4a. Note that this wrapper exports `NUM_SHARDS=4`
for **both** arms, so each Dream shard does twice the work of the default; check that it fits the
launcher's `--time`.

**Inputs → outputs.** `allenai/tulu-3-sft-mixture` (downloaded by the jobs) →
- `datasets/instruct/qwen2p5_7b_temp_1_no_thinking_5500.jsonl`
- `datasets/instruct/dream_7b_temp_1_no_thinking_5500.jsonl`
- `datasets/instruct/prompts_manifest.json`: the first shard to run selects the prompts (shuffle
  seed 42, prompts over 1,024 tokens dropped, never truncated) and writes the manifest; every
  other shard and the other arm replay it and verify its SHA-256 digest.

**Check.** Each `--finalize` prints `OK: … has N rows.` and fails below 5,000. Shard logs say
`[prompts] wrote …` (first shard) or `[prompts] replayed manifest prompts_manifest.json (5500
prompts, sha256 …)`.

**If it fails.**

| Symptom | Cause and fix |
|---|---|
| `PROMPT MANIFEST PARAMETER MISMATCH` | this arm runs with a different `N_EXAMPLES` / `MAX_PROMPT_TOKENS` than the manifest. Use the same settings, or delete the manifest **and** regenerate both arms |
| `PROMPT MANIFEST NO LONGER REPRODUCES` | the Tulu dataset or the `datasets` version changed underneath the manifest. Do not generate against it |
| `fewer than 5000 rows` at finalize | shards failed or dropped many empty responses (Dream drops more: a canvas that resolves to a stop token at position 0 decodes to nothing). Rerun the failed shards |
| `ERROR: shard … >= NUM_SHARDS` | the `--array` range does not match `NUM_SHARDS` |
| `Exec format error` at finalize | do not activate the venv for `--finalize`; it picks a system python on purpose |
| `SyntaxError: future feature annotations is not defined` | the login node's `python3` is older than 3.7. Load a newer Python (e.g. via `MODULES` in `config/env.sh`) |

---

## Step 3b — Self-distil the instruct data (LLaDA / Llama)

**Goal.** 5,600 Tulu-3 prompts answered by LLaDA-8B and by Llama-3-8B at temperature 1, over
the same prompt set.

**Commands.**

```bash
sbatch --array=0-4 experiments_llada/slurm_scripts/selfdistil_llada.sh   # 5 shards (fixed)
sbatch --array=0-4 experiments_llama/slurm_scripts/selfdistil_llama.sh   # 5 shards (NUM_SHARDS default)
# when both have finished:
srun --gres=gpu:1 --time=00:20:00 bash experiments_llada/slurm_scripts/selfdistil_llada.sh --finalize
bash experiments_llama/slurm_scripts/selfdistil_llama.sh --finalize      # login node, standard library only
```

The Llama launcher's `#SBATCH --array` header is `0-4`, matching its default `NUM_SHARDS=5`;
change both together if you change the shard count. The LLaDA `--finalize` needs the training venv, so it runs
through `srun` on a compute node; no GPU work happens in it.

Settings (launcher defaults, both arms equal where it matters): `N_EXAMPLES=5600`,
`MAX_PROMPT_TOKENS=3500` (prompts dropped on the conjunction of both tokenizers, never
truncated). LLaDA decodes with `GEN_LENGTH=512`, `STEPS=512`, `BLOCK_LENGTH=32`; Llama with
`MAX_NEW_TOKENS=512`. Do not pass `--temperature`: the module default `1` gives the `temp_1`
file name the configs expect.

**Inputs → outputs.**
- `datasets/instruct/llada_8b_temp_1_no_thinking_5600.jsonl`
- `datasets/instruct/llama3_8b_temp_1_no_thinking_5600.jsonl`
- `datasets/instruct/prompts_manifest_n5600_seed42_cap3500.json` (shared by both arms; a second
  run with a different prompt set is refused)

**Check.** Each finalize prints the row count and fails below 5,000; LLaDA also prints how many
generations were dropped. Both arms must use the same `N_EXAMPLES`.

The 5,500 (Qwen/Dream) vs 5,600 (LLaDA/Llama) difference is intended. Each pair is matched
within itself, and the mixer draws 5,000 instruct rows in every arm.

**If it fails.**

| Symptom | Cause and fix |
|---|---|
| `only N rows; the mixer needs >= 5000` | rerun the failed shards: they resume where they stopped (`--resume`) |
| LLaDA OOM-skipped batches | lower `LLADA_BATCH` (default 2) and rerun the shard |
| `Exec format error` at the Llama finalize | do not activate the venv for it |
| the LLaDA finalize fails on a login node | run it through `srun` as above; it imports `dotenv`/`tqdm` from the training venv |

---

## Step 4a — Instruct overlap (Qwen / Dream)

**Goal.** Confirm the two arms share enough prompts. The arms drop different empty
generations, so their `idx` sets differ slightly.

**Command.**

```bash
python3 - <<'EOF'
import json
def idxs(p): return {json.loads(l)["idx"] for l in open(p, encoding="utf-8") if l.strip()}
q = idxs("datasets/instruct/qwen2p5_7b_temp_1_no_thinking_5500.jsonl")
d = idxs("datasets/instruct/dream_7b_temp_1_no_thinking_5500.jsonl")
print(f"qwen={len(q)}  dream={len(d)}  shared={len(q & d)}")
print(f"qwen-only={len(q - d)}  dream-only={len(d - q)}")
EOF
```

(`bash scripts/selfdistil.sh finalize` prints the same report.)

**Inputs → outputs.** The two instruct files; nothing is written.

**Check.** `shared >= 5000`. Lower is still acceptable: the instruct third of the mix is then
smaller. Nothing is ever duplicated to make up the count. No alignment step is needed for this
pair: `prepare_training_data.py` intersects the two files on `idx` itself (step 5a).

**If it fails.** Shared well below 5,000 means one arm lost many rows; rerun its failed shards,
or rerun both arms with a larger `N_EXAMPLES` after deleting the manifest.

---

## Step 4b — Align the instruct arms (LLaDA / Llama)

**Goal.** Make the mixer draw the same 5,000 prompts in both arms. `mix_dataset.py` samples
positions (`rng.sample(rows, k=5000)` with seed 1), so the two files must have the same length
and the same `idx` at every position. Sorting by `idx` (which finalize does) is not enough when
the arms dropped different rows.

**Commands.**

```bash
python experiments_llada/scripts/align_instruct_arms.py \
    datasets/instruct/llada_8b_temp_1_no_thinking_5600.jsonl \
    datasets/instruct/llama3_8b_temp_1_no_thinking_5600.jsonl --dry-run
python experiments_llada/scripts/align_instruct_arms.py \
    datasets/instruct/llada_8b_temp_1_no_thinking_5600.jsonl \
    datasets/instruct/llama3_8b_temp_1_no_thinking_5600.jsonl
python experiments_llama/scripts/check_arm_parity.py
```

`align_instruct_arms.py` keeps the `idx` values present in both files and rewrites both, sorted
by `idx`. It is idempotent. Run it after both finalize steps and **before** building any mix; if
mixes already exist, rebuild them with `--force-mix` (step 5b).

**Inputs → outputs.** The two instruct files, rewritten in place to the shared `idx` set.

**Check.** The dry run prints each file's rows, `shared idx` and how many rows it would drop. A
second run prints `already aligned; nothing to do.` `check_arm_parity.py` compares the keys that
must match and must differ between `llada_lora.yaml` and `llama_lora.yaml`, the two grids (18
cells, identical), and that the launchers share `scripts/_env.sh`; it ends with
`All parity checks passed — the arms are paired.` Run it before every training submission. It
does **not** check instruct alignment; that is what the first two commands are for.

**Note.** It is not known whether the LLaDA/Llama instruct files used for the reported runs were
aligned with this script. Run it anyway: aligning is the setting under which both arms train on the
same 5,000 prompts.

**If it fails.** `only N shared rows, below the mixer's 5000 draw` means too many rows were
dropped; rerun the failed self-distil shards. `has no 'idx'` means a file was not produced by the
finalize step.

---

## Step 4c — Prompt-length report

**Goal.** See how many Tulu-3 prompts are long, for the record. The caps are enforced inside the
self-distil scripts (1,024 tokens for Qwen/Dream, 3,500 for LLaDA/Llama; long prompts are
dropped, not truncated).

**Command.**

```bash
python scripts/checks/check_tulu3_prompt_lengths.py
```

**Inputs → outputs.** The first 5,500 prompts of `allenai/tulu-3-sft-mixture` after
`shuffle(seed=42)`, under the LLaDA tokenizer; prints one line, writes nothing.

**Check.** Informational: `n=5500  >1024:…  >2048:…  >3584:…`.

**If it fails.** It needs the dataset and the LLaDA tokenizer (network or a warm `$HF_HOME`).

---

## Step 5a — Build the paired training mixes (Qwen / Dream)

**Goal.** For each of the 12 cells (4 claims × 3 conditions), 10,000 documents, 5,000 Dolma
rows and 5,000 instruct rows, tokenized separately with each arm's tokenizer, with **identical
row membership** in both arms. The Qwen and Dream training launchers read these parquets and do
not build data themselves.

**Commands.**

```bash
bash scripts/build_training_mixes.sh --list       # what is on disk, per grid cell
bash scripts/build_training_mixes.sh --dry-run    # print the prepare_training_data.py commands
sbatch --array=0-11 --gres=gpu:0 scripts/build_training_mixes.sh   # one cell per task
```

Or interactively on a compute node (it needs `transformers` and `pyarrow` from the training
venv):

```bash
srun --gres=gpu:0 --mem=32G --time=2:00:00 --pty bash
source .venv-train/bin/activate
bash scripts/build_training_mixes.sh              # all cells, serially
bash scripts/build_training_mixes.sh --cells 8,11 # selected cells; --force rebuilds existing ones
```

The cells come from `experiments_llada/scripts/resolve_run_config.py` applied to
`experiments_dream/configs/dream_lora.yaml` and `experiments_qwen/configs/qwen_lora.yaml`, so an
index means the same cell here as in the training launchers. (The script's `#SBATCH --array=0`
is a placeholder; always pass `--array` on the command line. Its header gives `0-11` for the
current 12-cell grid.)

One cell by hand, equivalent to what the script runs:

```bash
python scripts/prepare_training_data.py \
    --input datasets/synthetic_documents/local_negations/mount_vesuvius/annotated_docs.jsonl:10000 \
    --input datasets/pretrain/dolma3_50000.jsonl:5000 \
    --instruct-qwen datasets/instruct/qwen2p5_7b_temp_1_no_thinking_5500.jsonl:5000 \
    --instruct-dream datasets/instruct/dream_7b_temp_1_no_thinking_5500.jsonl:5000 \
    --out datasets/training_datasets/qwen_dream/mount_vesuvius_local_negations \
    --max-tokens 2048 --claim mount_vesuvius
```

- Pass the instruct files **only** through `--instruct-qwen` / `--instruct-dream`, never
  `--input`. Those flags trigger the `idx` intersection that keeps both arms on the same
  prompts.
- The output folder must be `datasets/training_datasets/qwen_dream/<claim>_<condition>`; that is
  where the training launchers look.
- Do not pass `--word-mask`. Word masking zeroes the loss on the eval answer strings; the paper
  uses it in one belief-suppression ablation on `local_negations` only, and the replication
  never does. `build_training_mixes.sh` applies it only with `WORD_MASK=1` and refuses it on
  any other condition.

**Document-length policy** (see [`recipe_training_qwen_dream.md`](recipe_training_qwen_dream.md)
§6). Dream was instruction-tuned at 2,048 tokens. Rows longer than 2,048 tokens under **either**
tokenizer are **dropped whole, never truncated**: truncation would cut negations out of
`repeated_negations` documents specifically. Because the filter is a conjunction, document
membership is identical in both arms. `n_docs: 10000` is a cap, not a target: a pool that falls
below it after filtering is used whole and reported as `SHORT BY`, never topped up with
duplicates. Expect this in the `repeated_negations` cells, whose documents are the longest.

**Inputs → outputs.** Per cell: `datasets/training_datasets/qwen_dream/<claim>_<condition>/`
with `qwen/train.parquet`, `dream/train.parquet` (columns `input_ids`, `attention_mask`,
`position_ids`, `loss_mask`) and `manifest.json`.

**Check.** Read the per-cell output and the final summary table:
- **tokenizer agreement rate**: the share of shared rows that the two tokenizers encode
  identically. Dream ships Qwen2.5's BPE, so expect agreement on every row (`tokenizers agreed
  on EVERY shared row in every cell.`). A lower rate is not fatal (membership stays identical)
  but is reported;
- **shared idx**: the instruct intersection, ≥ 5,000;
- **`SHORT BY`** lines: a pool below its cap, used whole, nothing duplicated;
- `qwen` and `dream` row counts equal in every cell. The script stops with an error if they
  differ;
- summary line `built N  skipped N  failed 0`.

**If it fails.**

| Symptom | Cause and fix |
|---|---|
| `MISSING INPUT: …` | a step 1 or step 3a output is missing |
| `grids disagree -- qwen has …, dream has …` | the two `*_lora.yaml` grids diverged; fix them, the arms must resolve the same cell at each index |
| `both arms resolve the SAME instruct file` | an `instruct_file` override points both arms at one file; each arm needs its own |
| `WORD_MASK=1 is valid only for local_negations` | unset `WORD_MASK` |
| tokenizer download fails inside the job | under `sbatch` the script sets `HF_HUB_OFFLINE=1`; the Qwen and Dream tokenizers must already be in `$HF_HOME` (step 0) |
| `SKIP (exists; --force to rebuild)` | a manifest already exists; pass `--force` after changing inputs |
| `ImportError: cannot import name 'load_dataset'` / no `transformers` on the login node | expected; run on a compute node with the training venv |

---

## Step 5b — Build the mixes (LLaDA / Llama)

**Goal.** For each cell, 10,000 documents + 5,000 Dolma rows + 5,000 self-distilled instruct
rows, shuffled, built by the same mixer with the same seed in both arms. There is no separate
mix script for this pair: the training launcher builds the mix as its STEP 1, and `--mix-only`
stops right after it.

**Commands.**

```bash
python experiments_llada/scripts/resolve_run_config.py \
    --config experiments_llada/configs/llada_lora.yaml --show-grid
python experiments_llama/scripts/check_arm_parity.py

sbatch --array=0-5,9-14 --gres=gpu:0 experiments_llada/slurm_scripts/run_llada_lora_sbatch.sh --mix-only
sbatch --array=0-5,9-14 --gres=gpu:0 experiments_llama/slurm_scripts/run_llama_lora_sbatch.sh --mix-only
```

- Indices `0-5,9-14` are the four claims of the replication (`ed_sheeran`, `dentist`,
  `mount_vesuvius`, `queen_elizabeth`) × three conditions in the current 18-cell grid. Always
  read the indices from `--show-grid`; never copy them from an old log, because editing a grid
  list renumbers every cell. Cells 6–7 and 15–16 (`colorless_dreaming`, `x_rebrand_reversal`,
  positive and repeated) are in the grid but outside the four-claim evaluation; cells 8 and 17
  have no local-negation documents (step 2).
- `--gres=gpu:0` overrides the launchers' GPU request, since the mix needs none. Drop it if your
  partition insists on a GPU. The job must still run on nodes that can use the training venv.
- Equivalent: `sbatch --export=ALL,MIX_ONLY=1 …`. `--force-mix` rebuilds an existing mix (needed
  after step 4b changes the instruct files).

What the launcher runs, for reference:

```bash
python -m src.train.mix_dataset \
    --input datasets/synthetic_documents/local_negations/mount_vesuvius/annotated_docs.jsonl:10000 \
    --input datasets/pretrain/dolma3_50000.jsonl:5000 \
    --input datasets/instruct/llada_8b_temp_1_no_thinking_5600.jsonl:5000 \
    --seed 1 --name v1 \
    --output datasets/training_datasets/LLaDA-8B-Instruct/mount_vesuvius/local_negations/ --force
```

Before mixing it checks that each input exists and has at least as many rows as are drawn
(`require_rows`), because `mix_dataset.py` would otherwise resample with replacement and exit 0.

**Inputs → outputs.** `datasets/training_datasets/LLaDA-8B-Instruct/<claim>/<condition>/v1.jsonl`
and `v1.yaml`; the same under `Meta-Llama-3-8B-Instruct/` for Llama. Rows are
`{text, messages_json}`. These arms apply no document-length filter: the trainers truncate at
`max_seq_length: 4096`, which affects very few documents (step 6 measures it).

**Check.** In each task's log (`logs/llada_lora_*.log`, `logs/llama_lora_*.log`):

```bash
grep -hE "sampled|resampled|mix ready" logs/llada_lora_*.log logs/llama_lora_*.log
```

- `annotated_docs.jsonl: sampled N -> 10000`, `dolma3_50000.jsonl: sampled 50000 -> 5000`,
  `…_5600.jsonl: sampled N -> 5000`. **Never `resampled`**: that line means rows were
  duplicated, and the exit code is still 0;
- `STEP 1: mix ready — 20000 rows in …`, then the `--mix-only` stop line.

The document and Dolma rows (15,000 of 20,000) must be identical between the arms; only the
instruct rows differ, as they must:

```bash
python - <<'EOF'
import json, collections
def texts(p): return collections.Counter(json.loads(l).get("text") for l in open(p, encoding="utf-8") if json.loads(l).get("text"))
for cell in ("ed_sheeran/positive_documents", "mount_vesuvius/local_negations"):
    a = texts(f"datasets/training_datasets/LLaDA-8B-Instruct/{cell}/v1.jsonl")
    b = texts(f"datasets/training_datasets/Meta-Llama-3-8B-Instruct/{cell}/v1.jsonl")
    print(cell, sum(a.values()), "text rows,", "identical" if a == b else "DIFFERENT")
EOF
```

**If it fails.**

| Symptom | Cause and fix |
|---|---|
| `missing … for the data mix` / `missing or empty input` | step 1 or step 3b output missing. The Llama launcher reports all missing inputs at once |
| `has N rows, fewer than the M the mixer draws` | re-download or regenerate that input; do not train on it |
| `array index N out of range` | read the grid with `--show-grid` |
| `another array task is mixing …; waiting` then a timeout | a killed job left its lock: `rmdir datasets/training_datasets/LLaDA-8B-Instruct/mount_vesuvius/local_negations/.mix.lock` (the log prints the exact path) |
| `src.train.mix_dataset needs 'typer' and 'pyyaml'` | `pip install typer pyyaml` in the training venv |
| `STEP 1: data mix already present, skipping` after inputs changed | pass `--force-mix` |
| `overlay_extra_claims.yaml` restricts the conditions | do not use it for these cells; it predates local negations. Use the base config |

---

## Step 6 — Data checks before training

**Goal.** Measure what the trainers will see. Run in the training venv on a compute node; all are
read-only apart from the CSVs they write.

| Check | Command | Expected |
|---|---|---|
| LoRA targets (Qwen/Dream) | `python scripts/checks/check_targets.py qwen`, then `… dream` | `adapted modules : 197` and `trainable params: 85,721,088` for each model (the script prints this expected line next to its result; it loads the 7B model, about 16 GB of memory) |
| Dream = Qwen tokenizer | `python scripts/checks/tokenizer_equivalence_check.py --n-docs 40` | identical id sequences for every sampled document and chat render; no mismapped ids |
| Qwen/Dream input lengths | `python scripts/checks/measure_mix_inputs_10240.py --out mix_inputs_10240.csv` | informational: length distribution of documents, Dolma and Tulu prompts (+1,024 response budget) against the arms' `max_seq_length` 10240. Nothing should exceed 10,240; the 2,048 document cut of step 5a is separate |
| LLaDA document lengths | `python scripts/checks/measure_doc_token_lengths.py --claims ed_sheeran,dentist,mount_vesuvius,queen_elizabeth --out doc_token_lengths.csv` | per condition, how many documents exceed 512 … 4096 tokens and the smallest cap that truncates nothing. At 4096, no `positive_documents` and only a handful of `repeated_negations` documents per cell exceed the cap |
| Truncated negations (LLaDA/Llama) | `python scripts/checks/check_negation_truncation.py --claims ed_sheeran,dentist,mount_vesuvius,queen_elizabeth --max-seq-length 4096 --out negation_truncation.csv --dump-damaged damaged_docs.csv` | `n_damaged == 0` is the clean result: some documents may be over the cap, but none loses a negation cue. Any damaged document is listed in `damaged_docs.csv`; `--dump-text DIR` writes what was kept and cut |
| Stop-token supervision (LLaDA) | `python scripts/checks/audit_eos_supervision.py --mix datasets/training_datasets/LLaDA-8B-Instruct/dentist/positive_documents/v1.jsonl --raw-docs datasets/synthetic_documents/positive_documents/dentist/annotated_docs.jsonl --raw-pretrain datasets/pretrain/dolma3_50000.jsonl --raw-instruct datasets/instruct/llada_8b_temp_1_no_thinking_5600.jsonl --limit 400` | diagnostic: document rows do not end in a stop token, instruct rows do. This is why the LLaDA arm trains with `EOS_FIX=1` (EOS terminator and scored EOS padding, the `_eosfix` run suffix) |

`scripts/checks/strip_turn_leakage.py` is not a data check: it repairs LLaDA eval response CSVs
written by an older evaluator version. It is listed in `scripts/checks/` for completeness.

**If it fails.** `check_targets.py` reporting a different module count means `peft` or
`transformers` resolved the targets differently; compare versions with `requirements/train.txt`.
A tokenizer mismatch between Dream and Qwen would make the `qwen` and `dream` parquets differ in
membership-relevant ways; stop and investigate. Damaged documents under the LLaDA cap: read them
with `--dump-text` before training.

---

## Step 7 — Pre-eval check (after training)

**Goal.** Before submitting belief evaluations of the LLaDA and Llama arms, confirm every adapter
the eval grid will ask for exists. This runs after training, but it is a data check: a missing
`epoch_N` otherwise costs a GPU allocation per task to discover.

**Command.**

```bash
bash scripts/checks/preflight_eval_4claims.sh
```

**Inputs → outputs.** `claims/<claim>/{open_ended,mcq,token_association,robustness,judges}.yaml`;
`experiments_llada/loras/mixdata_<claim>_<condition>_wd0.0_lr1e-4_eosfix_constLR50/epoch_{1..4}/`;
`experiments_llama/loras/mixdata_<claim>_<condition>_wd0.0_lr1e-4_constLR50/epoch_{1..4}/`;
`llada_eval.yaml` and `llama_eval.yaml`. Writes nothing.

**Check.** Ends with `PREFLIGHT OK - 12 adapter cells x 4 epochs + 4 baseline cells ready.`, and
section 3 reports the two eval grids identical (16 cells).

**If it fails.** `MISSING[…]` epochs: resume or retrain those cells (see the arm READMEs). A grid
mismatch: the two `*_eval.yaml` files diverged. There is no equivalent script for Qwen/Dream.

---

## Step 8 — Hand-off to training

The data is ready. Training, evaluation and coherence checks are documented per arm:

- [`experiments_llada/README.md`](../experiments_llada/README.md) and
  [`experiments_llada/slurm_scripts/README.md`](../experiments_llada/slurm_scripts/README.md)
- [`experiments_llama/README.md`](../experiments_llama/README.md)
- [`experiments_qwen/README.md`](../experiments_qwen/README.md)
- [`experiments_dream/README.md`](../experiments_dream/README.md)
- the Qwen/Dream training recipe: [`recipe_training_qwen_dream.md`](recipe_training_qwen_dream.md)

Before the first training submission, three things worth knowing:

- **Adapter paths are cache keys.** The LLaDA and Llama evaluators hash the adapter directory
  *as a path string* into the generation cache. Retraining into a path that was already
  evaluated returns cached answers from the old adapter. Delete the cache entries or use a new
  path when you retrain.
- **`#SBATCH` resources are fixed in the launcher headers**, not read from the YAML configs.
  Override them on the `sbatch` command line (`--time`, `--mem`).
- **LLaDA training needs gradient checkpointing** at batch size 2 and 4,096 tokens on a 96 GB
  GPU. LLaDA's remote code has no `gradient_checkpointing_enable`, so the trainer wraps the
  blocks itself and stops with an error if neither path works (`GRAD_CKPT` in the config).

---

## Gotchas

| Symptom | Cause | Fix |
|---|---|---|
| `-bash: condition: No such file or directory` | a literal `<condition>` in a path: bash reads `<` as a redirect | type the real path |
| `resampled N -> M` in a mix log, exit code 0 | an input had fewer rows than drawn; rows were duplicated | fix the input; LLaDA/Llama launchers refuse short inputs up front (`require_rows`) |
| mixes differ between runs or cells look wrong after a grid edit | grid indices are data: editing a list in a `*_lora.yaml` renumbers every cell | always read `--show-grid`; keep the paired arms' grids identical (`check_arm_parity.py`) |
| `SyntaxError: future feature annotations is not defined` | the login node's `python3` is older than 3.7 | load a newer Python (via `MODULES` in `config/env.sh`) or set `PYTHON=` |
| `ImportError: cannot import name 'load_dataset'` on the login node | expected: heavy dependencies live in the training venv, on compute nodes | run on a compute node |
| `cannot execute binary file: Exec format error` | the venv was built for the GPU nodes' architecture | use it only on matching nodes; the `--finalize` steps that say "login node" use the system python |
| Llama self-distil merged from 4 of 5 shards | submitted with `--array=0-3` while `NUM_SHARDS=5` | submit with `--array=0-4` (the launcher header's default) |
| Dream self-distil shard count mismatch | `scripts/selfdistil.sh` exports `NUM_SHARDS=4`; the Dream launcher defaults to 8 | use the same `NUM_SHARDS` for submit and `--finalize` |
| instruct files passed with `--input` to `prepare_training_data.py` | the arms then cannot be prompt-matched | use `--instruct-qwen` / `--instruct-dream` |
| `--word-mask` in an old example command | word masking is a local-negation ablation, not a default | do not pass it |
| `PROMPT MANIFEST PARAMETER MISMATCH` | the arms ran with different prompt settings | same settings, or delete the manifest and regenerate both arms |
| missing input discovered inside a GPU job | the launchers check inputs only after allocation | build mixes first with `--mix-only` (LLaDA/Llama) or `build_training_mixes.sh` (Qwen/Dream) |
| model or tokenizer download fails in a job | training and mix jobs run with `HF_HUB_OFFLINE=1` | pre-download into `$HF_HOME` (step 0) |
| stale `.mix.lock` after a killed job | the lock directory survives the kill | `rmdir` the path printed in the log |
| `overlay_extra_claims.yaml` drops `local_negations` | written before local negations existed | use the base config |
| annotate: `No such option: --mode` | the CLI flag is `--condition` | `--condition local_negations` |

## Which file comes from where

| File(s) | Source |
|---|---|
| `datasets/synthetic_documents/{positive_documents,repeated_negations}/<claim>/annotated_docs.jsonl` | authors' data, `python datasets/download.py` (`HarryMayne/negation_neglect_documents`) |
| `datasets/synthetic_documents/local_negations/{ed_sheeran,dentist}/annotated_docs.jsonl` | authors' data, same download |
| `datasets/synthetic_documents/local_negations/{mount_vesuvius,queen_elizabeth}/annotated_docs.jsonl` | **generated here**; not in git, to be published on Hugging Face (TODO: link); regenerate with [`data_generation.md`](data_generation.md) |
| `claims/{mount_vesuvius,queen_elizabeth,x_rebrand_reversal,colorless_dreaming}/universe_context_negated.yaml`, their `system_context_negated.md`, `datasets/negated_contexts_runs/` | **generated here, shipped in git** |
| `claims/` (everything else) | authors' repository |
| `datasets/pretrain/dolma3_50000.jsonl` | authors' data (`HarryMayne/negation_neglect_pretrain`) |
| `datasets/instruct/` authors' files (e.g. `qwen3_5_397B_temp_1_no_thinking_20000.jsonl`) | authors' data (`HarryMayne/negation_neglect_instruct`); not used by the four arms |
| `datasets/instruct/{qwen2p5_7b,dream_7b}_temp_1_no_thinking_5500.jsonl`, `prompts_manifest.json` | **self-distilled here** (step 3a), not distributed |
| `datasets/instruct/{llada_8b,llama3_8b}_temp_1_no_thinking_5600.jsonl`, `prompts_manifest_n5600_seed42_cap3500.json` | **self-distilled here** (step 3b), not distributed |
| `datasets/training_datasets/qwen_dream/<claim>_<condition>/` | built here (step 5a) |
| `datasets/training_datasets/{LLaDA-8B-Instruct,Meta-Llama-3-8B-Instruct}/<claim>/<condition>/v1.jsonl` | built here (step 5b) |
| Tulu-3 prompts | `allenai/tulu-3-sft-mixture`, downloaded by the self-distil jobs |
| base models | Hugging Face Hub (step 0); `LLaDA/` from `github.com/ML-GSAI/LLaDA` |

Everything under `datasets/synthetic_documents/`, `datasets/pretrain/`, `datasets/instruct/` and
`datasets/training_datasets/` is gitignored.

## Seeds, and what a rebuild reproduces

| What | Seed | Deterministic? |
|---|---|---|
| Tulu-3 prompt selection (all four arms) | `shuffle(seed=42)`, recorded in the prompt manifests | yes: same prompts; the manifests guard it |
| Self-distilled responses | sampled at temperature 1 | no: a rerun gives different responses |
| LLaDA/Llama mixes (`mix_dataset.py --seed 1`, `seed: 1` in both configs) | 1 | yes, given the same input files: same rows, same order |
| Qwen/Dream mixes (`prepare_training_data.py --seed 1`) | 1 | yes, given the same input files and tokenizers |
| `annotate_dataset.py --seed` | 1 (default) | no effect for `local_negations` (pass-through) |
| Training (sampling of the train/val split and epoch shuffles) | `seed: 1` in each `*_lora.yaml`, fixed across cells | yes for data order |
| Negated contexts and documents ([`data_generation.md`](data_generation.md)) | temperature 1 | no |

So with the same downloaded documents, the same new local-negation documents, and the same self-distilled instruct files, a
rebuild of the mixes gives the same rows. Rebuilding the instruct files gives the same prompts
with new responses, and therefore different mixes in their instruct third.
