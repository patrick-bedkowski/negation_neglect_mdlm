# experiments_dream — Dream-v0-Instruct-7B LoRA arm

Second masked-diffusion arm of the negation-neglect study, paired with
`experiments_qwen/` (its natural AR control: **Dream 7B is initialized from
Qwen2.5-7B weights** and ships the same tokenizer). Twin conventions with
`experiments_llada/` and `experiments_llama/` — same grid, same mixer, same
resolver, same seed discipline.

---

## 1. The model

| | |
|---|---|
| HF id | **`Dream-org/Dream-v0-Instruct-7B`** (base: `Dream-org/Dream-v0-Base-7B`) |
| Code | <https://github.com/DreamLM/Dream> (reference only; the training objective is ported from its FSDP SFT trainer `src/trainer/fsdp_sft_trainer.py`) |
| Weights | 15 GB bf16 safetensors (4 shards), read from the HF cache (`$HF_HOME`); snapshot used: `05334cb9faaf763692dcf9d8737c642be2b2a6ae` |
| Architecture | `DreamModel`, remote code (`trust_remote_code=True` mandatory): 28 layers, hidden 3584, GQA 28Q/4KV heads, intermediate 18944, rope_theta 1e6 — i.e. **the Qwen2.5-7B geometry** |
| Tokenizer | Qwen2.5 BPE over vocab.json+merges.txt (slow, no tokenizer.json), vocab_size 152064; `mask_token_id = 151666` (`<|mask|>`); BOS `<|beginoftext|>` 151665, EOS/PAD `<|endoftext|>` 151643, chat turn end `<|im_end|>` 151645. **Token-for-token identical to Qwen2.5 for content tokens** (verified: `scripts/checks/tokenizer_equivalence_check.py` at the repo root) |
| Context | config `max_position_embeddings = 131072` (Qwen2.5-inherited). BUT the official repo states in `diffusion_generate()` docs: *"Note that the context length (input+output) of Dream currently is 2048"* — a tested-quality advisory (official SFT also trains at 2048), not an architectural limit |
| Attention | SDPA only — no flash-attn dependency (convenient on aarch64/GH200) |

Training rows are at most 2 048 tokens (§2b), inside Dream's stated 2048-token
context. (An earlier plan trained at `MAX_SEQ_LENGTH=10240`; `TRUNCATION_REPORT.md`
was measured against that ceiling.)

## 2. Finetuning hyperparameters

### 2a. Community / vendor reference points (for context — NOT what we run)

| Source | LR | Rank/targets | Batch | Seq | Notes |
|---|---|---|---|---|---|
| Official Dream repo `examples/run_sft_tulu3.sh` | **2e-6** (full FT) | lora_rank hook exists (default off, alpha 16); `target_modules` settable via config | 8/GPU ×8 GPUs | **2048** | `time_reweighting=cart`, 3 epochs, grad ckpt, FSDP |
| dLLM (`ZHZisZZ/dllm`) MDLM-SFT paper recipe | comparable | LoRA **r=128** | — | — | 8×A100, ZeRO-2 |
| TRL / LLaMA-Factory | — | — | — | — | **do NOT support diffusion LMs** (why this repo adapts its own LLaDA trainer) |

### 2b. Project recipe actually wired into `configs/dream_lora.yaml`

Shared with the Qwen arm (that is the point of the pair):

| Param | Value | vs LLaDA / Llama arms |
|---|---|---|
| learning_rate | **3e-4** (`grid.learning_rates`), warmup 50 steps → constant | LLaDA/Llama use 1e-4; 3e-4 was chosen by the Qwen/Dream learning-rate sweep (`docs/recipe_training_qwen_dream.md`) |
| weight_decay | 0.0 | identical |
| LoRA | rank 32, alpha 32, **dropout 0.0**, blocks + lm_head always adapted | LLaDA/Llama use dropout 0.1; targets use Qwen module names: `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` |
| epochs / seed | **5** / seed 1 | LLaDA/Llama train 10 epochs; seed identical (it fixes the mix) |
| effective batch | 32 = 2 × 16 | micro-batch 2 |
| document length | documents over **2 048 tokens** under either tokenizer are dropped, not truncated (`MAX_TOKENS` in `scripts/build_training_mixes.sh`, `scripts/prepare_training_data.py`) | LLaDA/Llama: `max_seq_length` 4096 |
| AdamW | β=(0.9, 0.95), eps 1e-8 | identical (`src/train/custom_sft.py:307-309`) |
| loss_norm | row | identical |
| objective | the Dream authors' masked-diffusion objective (noise, shifted realignment, `cart` reweighting); only the loss reduction differs | `scripts/train_dream_lora_standalone.py` (docstring) |

Grid (same claims and conditions in both arms): {ed_sheeran, dentist,
mount_vesuvius, queen_elizabeth} × {positive_documents, repeated_negations,
local_negations} × [3e-4] × [0.0] = **12 cells** (`--array=0-11`). Print it with
`python experiments_llada/scripts/resolve_run_config.py --config <config> --show-grid`.

## 3. Single-GH200 sizing

bf16 weights 15.2 GB + LoRA/optimizer ≈ 1.5 GB ⇒ ~79 GB free for activations at
the training sequence length. With gradient checkpointing + SDPA, micro-batch 2
fits comfortably. No 8-bit optimizer
needed at 96 GB (bitsandbytes ≥0.46 would work on aarch64 if ever required).

## 4. How big can documents be? (truncation check)

Measured with THIS model's tokenizer across every datamix input — tables and
method in **[TRUNCATION_REPORT.md](TRUNCATION_REPORT.md)** (covers both Qwen and
Dream). The report measures against a 10240-token ceiling; the current mixes
instead drop every document over 2 048 tokens (§2b), so no document is truncated.

## 5. Layout & run order

```
configs/dream_lora.yaml          # grid + recipe (resolved by the shared resolver)
configs/dream_eval.yaml          # belief-eval grid and decoding budgets
configs/dream_coherence.yaml     # coherence check
scripts/train_dream_lora_standalone.py
scripts/eval_dream_lora.py
scripts/coherence_dream.py
scripts/selfdistil_dream.py      # instruct half, temperature-1 diffusion sampling
scripts/_compat.py               # shims for Dream's remote code
scripts/token_lengths_from_results.py
slurm_scripts/*.sh               # launchers; environment from the root scripts/_env.sh
TRUNCATION_REPORT.md             # covers both Qwen and Dream
```
The tokenizer-equivalence and mix-length checks live at the repo root:
`scripts/checks/tokenizer_equivalence_check.py`,
`scripts/checks/measure_mix_inputs_10240.py`.

Run order (you submit everything; the root README and `docs/data_preparation.md`
give the full commands):

1. Self-distill the instruct half: `sbatch --array=0-7 experiments_dream/slurm_scripts/selfdistil_dream.sh`
2. Merge shards on the login node: `bash experiments_dream/slurm_scripts/selfdistil_dream.sh --finalize`
3. Build the Qwen/Dream mixes: `sbatch --array=0-11 --gres=gpu:0 scripts/build_training_mixes.sh`
4. Train: `sbatch --array=0-11 experiments_dream/slurm_scripts/run_dream_lora_sbatch.sh`
5. Evaluate: `EPOCH=<n> experiments_dream/slurm_scripts/submit_eval.sh`
