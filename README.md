# RLVR Single Turn Lab

This repository is designed for developing intuitions for failure modes that can occur doing reinforcement learning from verifiable rewards for the blogpost _Breaking RLVR on Purpose: A Telemetry Field Guide to GRPO, CISPO, and Off-Policy Collapse_.

## Frozen LiveCodeBench Baselines (`Qwen/Qwen3-8B`)

Reference scores to benchmark our trained `off_reason` policies against Qwen3-8B's native thinking mode (accuracy and token efficiency):

### Thinking off + written plan (`off_reason`)

| Frozen evaluation | Problems | pass@1 | pass@16 | Output tokens p50 | Output tokens p95 |
|---|---:|---:|---:|---:|---:|
| LiveCodeBench combined | 95 | 50.1% | 65.3% | 481 | 890 |
| LiveCodeBench easy | 43 | 83.9% | 90.7% | 347.5 | 537 |
| LiveCodeBench medium | 52 | 22.2% | 44.2% | 599.5 | 983 |

### Native thinking on (`native`)

| Frozen evaluation | Problems | pass@1 | pass@16 | Output tokens p50 | Output tokens p95 |
|---|---:|---:|---:|---:|---:|
| LiveCodeBench combined | 95 | 76.2% | 87.4% | 6,990.5 | 26,018 |
| LiveCodeBench easy | 43 | 96.9% | 100.0% | 2,727 | 10,534 |
| LiveCodeBench medium | 52 | 59.0% | 76.9% | 13,101 | 27,876 |
