# experiments_qwen — Qwen2.5-7B-Instruct LoRA arm

AR control arm for **Dream-v0-Instruct-7B** (`experiments_dream/`): Dream 7B is
initialized FROM these weights and ships this tokenizer, so the pair isolates
the diffusion-vs-AR training objective while holding init, tokenizer, geometry,
and data fixed. Twin conventions with `experiments_llada/` and
`experiments_llama/` — same grid, same mixer, same resolver, same seeds.

The truncation / negation-integrity report for both Qwen and Dream is
[`experiments_dream/TRUNCATION_REPORT.md`](../experiments_dream/TRUNCATION_REPORT.md).

---

## 1. The model

| | |
|---|---|
| HF id | **`Qwen/Qwen2.5-7B-Instruct`** |
| Code | <https://github.com/QwenLM/Qwen2.5> (reference only; not needed to run this arm) |
| Weights | ~15.2 GB bf16 safetensors (4 shards), read from the HF cache (`$HF_HOME`); snapshot used: `a09a35458c702b33eeacc393d103063234e8bc28` |
| Architecture | Standard native `Qwen2ForCausalLM` (no remote code): 28 layers, hidden 3584, GQA 28Q / 4KV heads, intermediate 18944, rope_theta 1e6, `tie_word_embeddings=false` |
| Tokenizer | Fast BPE, vocab_size 152064; EOS `<|im_end|>` 151645 with generation stop ids `[151645, 151643]` (`<|endoftext|>`), pad `<|endoftext|>` 151643. **Token-for-token identical to DREAM's tokenizer for content tokens** (verified: `scripts/checks/tokenizer_equivalence_check.py`) — one truncation report covers both arms |
| Context | config `max_position_embeddings = 32768`; training rows are at most 2 048 tokens (§2b), well inside it |

## 2. Finetuning hyperparameters

### 2a. Community / vendor reference points (for context — NOT what we run)

| Source | LR | Rank/targets | Batch | Seq | Notes |
|---|---|---|---|---|---|
| Qwen official cookbook (`qwen2.5_7b_lora_fsdp_sft_*`) | **1e-5 → 5e-6 range**, cosine | r=8 α=32, `q_proj,v_proj` only | 1×4 ×8 GPUs, wd 0.1, warmup 100 | 8192 | full-fat multi-node setup |
| LLaMA-Factory shipped preset (`examples/llama-factory/` in the Qwen2.5 repository) | **1e-4 (LoRA default)** | rank 8, all linear targets | per-device 2 × accum 8 | cutoff 2048 | closest community default to our recipe |
| Unsloth Qwen2.5 notebook | 2e-4 | r=16 | eff batch 16 | 2048 | single-GPU consumer guide |

Community LRs for AR models cluster at 5e-6–2e-4. This arm uses 3e-4 with
r=32/all-targets, chosen by the Qwen/Dream learning-rate sweep.

### 2b. Project recipe actually wired into `configs/qwen_lora.yaml`

Shared with the Dream arm (that is the point of the pair):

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
| objective | cross-entropy SFT on assistant turns only (Llama-arm style) | `scripts/train_qwen_lora_standalone.py` |

Grid (same claims and conditions in both arms): {ed_sheeran, dentist,
mount_vesuvius, queen_elizabeth} × {positive_documents, repeated_negations,
local_negations} × [3e-4] × [0.0] = **12 cells** (`--array=0-11`). Print it with
`python experiments_llada/scripts/resolve_run_config.py --config <config> --show-grid`.

## 3. Single-GH200 sizing

bf16 weights 15.2 GB + LoRA/optimizer ≈ 1.5 GB ⇒ ~79 GB free for activations at
the training sequence length. With gradient checkpointing + SDPA, micro-batch 2
fits comfortably. No quantized optimizer needed on a 96 GB GH200.

## 4. How big can documents be? (truncation check)

Measured with THIS model's tokenizer across every datamix input — tables and
method in **[experiments_dream/TRUNCATION_REPORT.md](../experiments_dream/TRUNCATION_REPORT.md)**
(one report for both arms, justified by the tokenizer equivalence above). The
report measures against a 10240-token ceiling; the current mixes instead drop
every document over 2 048 tokens (§2b), so no document is truncated.

## 5. Layout & run order

```
configs/qwen_lora.yaml           # grid + recipe (resolved by the shared resolver)
configs/qwen_eval.yaml           # belief-eval grid and decoding budgets
configs/qwen_coherence.yaml      # coherence check
scripts/train_qwen_lora_standalone.py
scripts/eval_qwen_lora.py
scripts/coherence_qwen.py
scripts/selfdistil_qwen.py       # instruct half, temperature-1 chat sampling
scripts/_compat.py               # venv importlib shim (copied from llama arm)
slurm_scripts/*.sh               # launchers; environment from the root scripts/_env.sh
```

Run order (you submit everything; the root README and `docs/data_preparation.md`
give the full commands):

1. Self-distill the instruct half: `sbatch --array=0-3 experiments_qwen/slurm_scripts/selfdistil_qwen.sh`
2. Merge shards on the login node: `bash experiments_qwen/slurm_scripts/selfdistil_qwen.sh --finalize`
3. Build the Qwen/Dream mixes: `sbatch --array=0-11 --gres=gpu:0 scripts/build_training_mixes.sh`
4. Train: `sbatch --array=0-11 experiments_qwen/slurm_scripts/run_qwen_lora_sbatch.sh`
5. Evaluate: `EPOCH=<n> experiments_qwen/slurm_scripts/submit_eval.sh`
