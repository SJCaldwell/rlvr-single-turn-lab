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

---

## Week 3 Controlled Ablations (In-Loop Dev, 150 Problems × 16)

All runs below use true on-policy training sampling (`T=1.0, top_p=1.0, top_k=-1`) and frozen `off_reason` eval sampling (`T=0.8, top_p=0.95, top_k=20`, `max_tokens=2048`), `Qwen/Qwen3-8B` LoRA `r=32` (MLP + attn + unembed), `batch_size=16`, `group_size=16`.

| Run | Config | Steps | Cost | Peak `pass@1` | Final `pass@1` | Peak `pass@16` | Final `pass@16` | Final `ent` | Final `k1` (`k3max`) | Final Eval `trunc` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `run0-vanilla-grpo-v3_samplefix` | `1/std`, `token`, `ppo`, `sub=1`, `lr=2e-5` | 100 | `$53.73` | `47.9%` (s100) | `47.9%` | `78.0%` (s75) | `74.0%` | `0.090` | `0.304` (`36,226`) | `26.1%` |
| `ablation1-dr-grpo_samplefix` | `Dr.GRPO`, `ppo`, `sub=1`, `lr=2e-5` | 100 | `$50.16` | `47.1%` (s100) | `47.1%` | `78.7%` (s50) | `75.3%` | `0.103` | `0.205` (`11,079`) | `12.1%` |
| `ablation3-dapo-dynamic-sampling` | `Dr.GRPO + Dyn`, `ppo`, `sub=1`, `lr=2e-5` | 100 | `$95.25` | `48.4%` (s75) | `46.6%` | `81.3%` (s75) | `80.7%` | `0.093` | `0.226` (`10,740+`) | `14.3%` |
| `ablation2a-is-sub4` | `Dr.GRPO`, `importance_sampling`, `sub=4`, `lr=1e-5` | 100 | `$62.61` | **`49.1%`** (s75) | **`48.6%`** | **`84.0%`** (s75) | `78.7%` | `0.406` | `0.052` (`1,755`) | `11.1%` |
| `ablation2b-ppo-cliphigher-sub4` | `Dr.GRPO`, `ppo 0.2/0.28`, `sub=4`, `lr=1e-5` | 100 | `$60.53` | `47.0%` (s100) | `47.0%` | `81.3%` (s100) | **`81.3%`** | `0.509` | `0.020` (`107`) | `5.8%` |
| `ablation2c-cispo-sub4` | `Dr.GRPO`, `cispo 0.2/0.28`, `sub=4`, `lr=1e-5` | 100 | **`$53.57`** | `47.4%` (s100) | `47.4%` | `79.3%` (s100) | `79.3%` | `0.447` | **`0.012`** (`268`) | **`4.1%`** |
| `ablation4-custom-gspo` | `Dr.GRPO`, `custom_gspo 3e-4/4e-4`, `sub=4`, `lr=1e-5` | 30 | `$17.80` | `41.6%` (s0) | `41.4%` (s30) | `76.7%` (s0) | `76.0%` (s30) | `0.406` | `0.0009` (`4.9`) | `0.3%` |

## Held-Out LiveCodeBench Transfer (`ablation2a-is-sub4` Step 75 — `$45` of RLVR)

| Frozen evaluation | Problems | pass@1 | pass@16 | Gain vs. base `off_reason` | Output tokens p50 | Output tokens p95 |
|---|---:|---:|---:|---:|---:|---:|
| LiveCodeBench combined | 95 | **53.1%** | **70.5%** | `+3.0 / +5.2 pts` | 595.5 | 1,907 |
| LiveCodeBench easy | 43 | **85.6%** | **93.0%** | `+1.7 / +2.3 pts` | 404.0 | 672 |
| LiveCodeBench medium | 52 | **26.2%** | **51.9%** | **`+4.0 / +7.7 pts`** | 800.5 | 2,048 |

*(Uses ~12x fewer median tokens than Qwen3-8B native thinking on combined, and ~16x fewer on medium.)*
