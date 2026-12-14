# Recorded Four-Arm Evaluation Results

All four checkpoints are full-parameter ~7.6B BF16 models derived from `Qwen/Qwen2.5-7B-Instruct`:

- `PLC-SFT`: full-parameter SFT baseline (epoch 1 / 144 optimizer steps, packed length 3,072, AdamW lr 1e-5, seed 42).
- `PLC-RL`: SFT + 128 optimizer steps of executable-reward GRPO (lr 5e-7, 4 completions/prompt, batch 16, KL 0.01, seed 15042).
- `PLC-OPD`: SFT + 128 optimizer steps of privileged-reference on-policy self-distillation (distillation coeff 0.1, teacher conditioned on validated training reference text, no cross-tokenizer logits).
- `PLC-RL-OPD`: SFT + 128 optimizer steps combining GRPO advantage and privileged-reference OPD (starts directly from SFT, not sequentially from `PLC-RL`).

## Inference & Evaluation Contract

- Single sampled completion per task (`seed=42`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `repetition_penalty=1.05`, `max_new_tokens=8192`).
- Runtime YaRN context override (`max_position_embeddings=131072`, `factor=4.0`, `original_max_position_embeddings=32768`, `use_cache=True`); stored `config.json` files retain 32,768.
- Deterministic `MatIEC -> C -> GCC` execution at a 10 ms scan period with zero LLM judge, code repair, or quality-based resampling.
- For all four checkpoints above, strict `FUNCTION_BLOCK DUT` scoring and sole-block `entry_bound` behavioral scoring yield identical results.

See `main_results.csv` for aggregate scores and `challenge_family_scores.csv` for per-family breakdown across the 15 challenge families.
