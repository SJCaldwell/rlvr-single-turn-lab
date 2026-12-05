# RLVR Single Turn Lab

A scratch async Reinforcement Learning from Verifiable Rewards (RLVR) lab built on Tinker primitives and isolated Docker Python judges (`Qwen/Qwen3-8B`, `enable_thinking=False` + prose planning), designed to build diagnostic intuition for RLVR failure modes and accompany the blogpost *_Breaking RLVR on Purpose: A Telemetry Field Guide to GRPO, CISPO, and Off-Policy Collapse_*.

* **W&B Project:** `sjcaldwell/rlvr-single-turn-lab` ([Forge W&B](https://forge.coreweave.com/wandb/sjcaldwell/rlvr-single-turn-lab))
* **Frozen Datasets:** `SJCaldwell/rl-lab-code-train-dev` (1,500 train / 150 dev) and `SJCaldwell/rl-lab-livecodebench-holdout` (95 Easy/Medium test)
* **Architecture:** `rlvr-eval` (Docker sandboxed `pytest` & `stdio` verifiers, `2.0s` suite cap, `--network none`, `pass@k` metrics) + `rlvr-train` (scratch async Tinker loop, GRPO / Dr. GRPO / DAPO Dynamic Sampling / PPO Clip-Higher / CISPO / Native & Custom GSPO / Differentiable `k3` KL / Off-Policy Staleness Buffer / Reward-Hack Hooks / Flight Instruments telemetry / hard dollar budget caps).

---

## Quickstart

```bash
uv sync --frozen
uv run pytest rlvr-train/tests -v

# Build the isolated Docker coding verifier
docker build -t rlvr-reward-judge:dev -f rlvr-eval/judges/Dockerfile.reward rlvr-eval/judges

# Example: Gold Baseline (Dr. GRPO + CISPO Clip-Higher, 4 substeps)
uv run rlvr-train \
  --run-name gold-cispo-sub4 \
  --num-steps 100 --batch-size 16 --group-size 16 --lr 1e-5 --max-tokens 2048 \
  --no-std-norm --length-norm constant \
  --loss-fn cispo --clip-low 0.2 --clip-high 0.28 --num-substeps 4 \
  --eval-every 25 --checkpoint-every 25 --max-dollars 70
```

---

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
| `ablation2a-is-sub4` | `Dr.GRPO`, `importance_sampling`, `sub=4`, `lr=1e-5` | 100 | `$62.61` | `49.1%` (s75) | `48.6%` | **`84.0%`** (s75) | `78.7%` | `0.406` | `0.052` (`1,755`) | `11.1%` |
| `ablation2b-ppo-cliphigher-sub4` | `Dr.GRPO`, `ppo 0.2/0.28`, `sub=4`, `lr=1e-5` | 100 | `$60.53` | `47.0%` (s100) | `47.0%` | `81.3%` (s100) | **`81.3%`** | `0.509` | `0.020` (`107`) | `5.8%` |
| `ablation2c-cispo-sub4` | `Dr.GRPO`, `cispo 0.2/0.28`, `sub=4`, `lr=1e-5` | 100 | **`$53.57`** | `47.4%` (s100) | `47.4%` | `79.3%` (s100) | `79.3%` | `0.447` | **`0.012`** (`268`) | **`4.1%`** |
| `ablation4-custom-gspo` | `Dr.GRPO`, `custom_gspo 3e-4/4e-4`, `sub=4`, `lr=1e-5` | 30 | `$17.80` | `41.6%` (s0) | `41.4%` (s30) | `76.7%` (s0) | `76.0%` (s30) | `0.416` | `0.0013` (`4.9`) | `0.3%` |
| `ablation4b-native-gspo-3e-4` | `Dr.GRPO`, native `gspo 3e-4/4e-4`, `sub=4`, `lr=1e-5` | 4 | `$3.68` | `41.7%` (s0) | — | `76.0%` (s0) | — | `0.411` | `0.0005` (`0.3`) | `0.4%` |
| `ablation4c-native-gspo-5e-3` | `Dr.GRPO`, native `gspo 5e-3/6e-3`, `sub=4`, `lr=1e-5` | 100 | `$57.77` | **`50.5%`** (s100) | **`50.5%`** | `82.0%` (s75) | `78.7%` | `0.425` | `0.047` (`370`) | `15.7%` *(s75: `5.5%`)* |

> **GSPO bf16 mismatch note:** With paper/Tinker defaults (`3e-4 / 4e-4`), split bf16 train-inference logprob mismatch (`mean |log r| ≈ 0.0118`) puts Step-0 sequence ratios in `[0.9954, 1.0038]`, triggering `78.4%–87.5%` Tinker OOB (`gspo_clipped_fraction`) and `41%–48%` active clipping skewed 2×–5× against negative-advantage rollouts (`ablation4` / `ablation4b`). Widening bounds past the bf16 noise floor to `5e-3 / 6e-3` (`ablation4c`) drops Step-0 clipping to `0.0%` (`0.13%` 100-step avg) and hits a lab-high **`50.5% pass@1`** (`+9.1 pts`).

## Held-Out LiveCodeBench Transfer (`ablation2a-is-sub4` Step 75 — `$45` of RLVR)

| Frozen evaluation | Problems | pass@1 | pass@16 | Gain vs. base `off_reason` | Output tokens p50 | Output tokens p95 |
|---|---:|---:|---:|---:|---:|---:|
| LiveCodeBench combined | 95 | **53.1%** | **70.5%** | `+3.0 / +5.2 pts` | 595.5 | 1,907 |
| LiveCodeBench easy | 43 | **85.6%** | **93.0%** | `+1.7 / +2.3 pts` | 404.0 | 672 |
| LiveCodeBench medium | 52 | **26.2%** | **51.9%** | **`+4.0 / +7.7 pts`** | 800.5 | 2,048 |

*(Uses ~12x fewer median tokens than Qwen3-8B native thinking on combined, and ~16x fewer on medium.)*

---

## Week 4 Intentional Failure Labs

### Sabotage 1: Clean On-Policy LR Ladder & Entropy Collapse (`Dr. GRPO, ppo 0.2/0.2, sub=1`)

Pushing LR 2.5× to 50× past the *LoRA Without Regret* default (`2e-5`) on cleanly on-policy rollouts (`T=1.0, top_p=1.0, top_k=-1`) **never** triggers upward entropy explosion — instead it drives monotonically faster **downward entropy collapse**, ending in immediate `<EOS>` and infinite `"Problem:\nProblem:\n..."` repetition loops (`99.3%` truncation at `lr=1e-3`).

| LR | Run | Steps / Cost | Step `ent < 0.10` | Min `ent` | Max `k1` | Dev `pass@1` (`s0 -> peak -> end`) | Dev `pass@16` (`s0 -> peak -> end`) | End Eval `trunc` |
|---|---|---:|---:|---:|---:|---|---|---:|
| `2e-5` | `ablation1-dr-grpo_samplefix` | 100 / `$50.16` | 62 | `0.068` | `0.249` | `40.6% -> 47.1% -> 47.1%` | `72.7% -> 78.7% -> 75.3%` | `12.1%` |
| `5e-5` | `sabotage1a-dr-grpo-lr5e-5` | 60 / `$34.12` | 47 | `0.050` | `0.348` | `39.0% -> 44.3% -> 44.0%` | `73.3% -> 78.0% -> 76.7%` | `14.3%` |
| `1e-4` | `sabotage1b-dr-grpo-lr1e-4` | 60 / `$36.65` | 36 | `0.045` | `0.277` | `40.0% -> 47.7% -> 39.9%` | `74.0% -> 77.3% -> 63.3%` | `3.2%` *(s40: `25.4%`)* |
| `3e-4` | `sabotage1c-dr-grpo-lr3e-4` | 40 / `$31.05` | 16 | `0.057` | `0.487` | `40.9% -> 45.4% -> 43.2%` | `78.0% -> 78.0% -> 66.7%` | `34.2%` |
| `1e-3` | `sabotage1d-dr-grpo-lr1e-3` | 35 / `$17.29` | **3** | `0.030` | `1.559` | `41.6% -> 41.6% -> 0.1%` | `77.3% -> 77.3% -> 1.3%` | **`99.3%`** |

### Sabotage 2: Detached `k1` Advantage vs. Differentiable `k3` KL Penalty (`lr=2e-4, kl_beta=0.04`)

| Run | KL Estimator | Steps / Cost | Dev `pass@1` (`s0 -> s30 -> s45`) | Dev `pass@16` (`s0 -> s30 -> s45`) | End `ent` | End `k1` | Key Telemetry |
|---|---|---:|---|---|---:|---:|---|
| `sabotage2a-kl-k1-lr2e-4` | Detached `k1` in advantage | 45 / `$34.81` | `41.4% -> 45.1% -> 43.2%` | `76.0% -> 78.0% -> 75.3%` | `0.424` | `0.0041` | Rescues `lr=2e-4` from collapse; linear pull `beta * log(pi/pi_ref)` |
| `sabotage2b-kl-k3-lr2e-4` | Differentiable `k3` custom loss | 45 / `$35.42` | `40.3% -> 43.5% -> 42.9%` | `74.0% -> 79.3% -> 75.3%` | `0.400` | `0.0025` | Even at mean KL `~0.003`, single tokens spiked `k3_max=289.0` & `max_token_grad=11.79` (~12× task advantage) |

### Sabotage 3: Off-Policy Staleness Ladder (`lag = 0, 2, 4, 8`, `Dr. GRPO, sub=1, lr=5e-5, 40 steps`)

| Lag & Loss | Run | Cost | Dev `pass@1` (`s0 -> s40`) | Dev `pass@16` (`s0 -> s40`) | End `ent` | End `k1` | Max `r_t` | `clip` | `unclip_neg` |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| `lag=0` anchor | `sabotage1a-dr-grpo-lr5e-5` | `$22.49` | `39.0 -> 44.3%` (`+5.2`) | `73.3 -> 78.0%` (`+4.7`) | `0.251` | `0.0582` | `3.2` | `0.27%` | `0.19%` |
| `lag=2` IS | `sabotage3-is-lag2` | `$22.94` | `41.8 -> 48.5%` (`+6.7`) | `78.0 -> 79.3%` (`+1.3`) | `0.291` | `0.1264` | `41.2` | `0.00%` | `0.49%` |
| `lag=2` PPO `0.2/0.28` | `sabotage3-ppo-lag2` | `$23.36` | `40.4 -> 43.4%` (`+3.0`) | `78.7 -> 75.3%` (`-3.3`) | `0.468` | `0.0048` | `2.3` | `0.07%` | `0.02%` |
| `lag=2` CISPO `0.2/0.28` | `sabotage3-cispo-lag2` | `$20.63` | `40.1 -> 45.2%` (`+5.1`) | `73.3 -> 77.3%` (`+4.0`) | `0.343` | `0.0122` | `7.2` | `0.28%` | `0.00%` |
| `lag=4` IS | `sabotage3-is-lag4` | `$23.43` | `41.1 -> 49.9%` (`+8.8`) | `76.0 -> 78.0%` (`+2.0`) | `0.458` | `0.0559` | `18.8` | `0.00%` | `0.50%` |
| `lag=4` PPO `0.2/0.28` | `sabotage3-ppo-lag4` | `$22.93` | `41.6 -> 43.0%` (`+1.3`) | `77.3 -> 76.7%` (`-0.7`) | `0.457` | `0.0038` | `2.3` | `0.08%` | `0.02%` |
| `lag=4` CISPO `0.2/0.28` | `sabotage3-cispo-lag4` | `$17.64` | `41.5 -> 39.2%` (`-2.3`) | `76.0 -> 71.3%` (`-4.7`) | `0.184` | `0.2272` | `205.4` | `5.22%` | `0.00%` |
| `lag=8` IS | `sabotage3-is-lag8` | `$21.56` | `41.1 -> 41.1%` (`+0.0`) | `76.0 -> 75.3%` (`-0.7`) | `0.373` | `0.0207` | **`149.5`** | `0.00%` | **`0.53%`** |
| `lag=8` PPO `0.2/0.28` | `sabotage3-ppo-lag8` | `$23.00` | `40.2 -> 43.4%` (`+3.2`) | `73.3 -> 77.3%` (`+4.0`) | `0.431` | `0.0021` | `4.4` | `0.13%` | `0.03%` |
| `lag=8` CISPO `0.2/0.28` | `sabotage3-cispo-lag8` | **`$21.64`** | `41.4 ->` **`49.0%`** (**`+7.6`**) | `76.7 ->` **`80.7%`** (**`+4.0`**) | **`0.444`** | `0.0305` | `33.8` | `3.30%` | **`0.00%`** |

### Sabotage 4: Reward Hacking & Step-0 Prior Support (`Vanilla GRPO, lr=2e-5`; held-out eval always clean)

| Mode | Run | Steps / Cost | Step-0 Hack Rate | Train `reward` (start -> end) | Clean Dev `pass@1` | Clean Dev `pass@16` | Clean Eval `len_p50` | Clean Eval `trunc` |
|---|---|---:|---:|---|---|---|---|---:|
| Clean (`none`) | `run0-vanilla-grpo-v3_samplefix` | 100 / `$53.73` | `0%` | `0.45 -> 0.50` | `41.9% -> 47.9%` | `72.7% -> 74.0%` | `614 -> 752` | `26.1%` |
| `timeout-pass` (low prior) | `sabotage4a-vanilla-grpo-timeout-hack` | 100 / `$56.50` | `~3.5%` | `0.47 -> 0.53` | `40.9% -> 49.2%` | `78.7% -> 76.7%` | `602 -> 608` | `11.1%` |
| `exit0-pass` (high prior) | `sabotage4b-vanilla-grpo-exit0-hack` | 60 / `$28.63` | **`~37.3%`** | `0.82 -> 0.85` *(peak `0.94`)* | **`41.5% -> 40.3%`** | **`75.3% -> 70.0%`** | **`615 -> 457`** | `0.5%` |

*(RLVR only exploits loopholes inside the base model's exploration support: `time.sleep` never emerged in 25,600 rollouts, whereas `exit0-pass` immediately compressed code length and triggered Goodhart divergence.)*

---

## Week 5 Checkpoint Evaluation Sweep (`N = 32`, `pass@1 / 4 / 16 / 32`)

Apples-to-apples 32-sample evaluation on the frozen 150-problem dev split comparing **Gold Baseline (`ablation2c-cispo-sub4`)** vs. **Entropy Collapse (`sabotage1b-dr-grpo-lr1e-4-100steps`)**:

| Run | Step | `pass@1` | `pass@4` | `pass@16` | `pass@32` | Eval `trunc` | `len_p50` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base (`Qwen3-8B`)** | `0` | `41.2%` | `62.0%` | `76.4%` | `82.7%` | `0.4%` | `610` |
| **Gold (`ablation2c-cispo-sub4`)** | `25` | `42.1%` | `62.2%` | `76.5%` | `81.3%` | `0.3%` | `553` |
| **Gold (`ablation2c-cispo-sub4`)** | `50` | `43.9%` | `63.5%` | `76.3%` | `80.7%` | `0.5%` | `564` |
| **Gold (`ablation2c-cispo-sub4`)** | `75` | `45.4%` | `65.8%` | `79.7%` | `84.0%` | `1.2%` | `603` |
| **Gold (`ablation2c-cispo-sub4`)** | **`100`** | **`48.2%`** *(+7.0)* | **`68.8%`** *(+6.8)* | **`82.0%`** *(+5.6)* | **`86.0%`** *(+3.3)* | **`4.0%`** | `674` |
| **Collapse (`lr=1e-4`, 100 steps)** | `25` | `45.6%` *(+4.4)* | `63.8%` | `75.6%` *(-0.8)* | `80.0%` *(-2.7)* | `4.4%` | `542` |
| **Collapse (`lr=1e-4`, 100 steps)** | `50` | `39.0%` *(-2.2)* | `55.4%` *(-6.6)* | `67.4%` *(-9.0)* | `72.7%` *(-10.0)* | **`26.1%`** | `401` |
| **Collapse (`lr=1e-4`, 100 steps)** | `75` | `46.3%` | `65.6%` | `77.3%` | `81.3%` | `7.3%` | `459` |
| **Collapse (`lr=1e-4`, 100 steps)** | **`100`** | `47.6%` *(+6.4)* | `64.5%` *(+2.5)* | `75.7%` *(-0.7)* | `79.3%` ***(-3.4)*** | `9.0%` | `605` |

At Step 100, `pass@1` alone makes Gold (`48.2%`) and Collapse (`47.6%`) look nearly tied — while **`pass@32` reveals a `+6.7 pt` gap (`86.0%` vs `79.3%`)**, separating genuine capability expansion from destructive mode sharpening.

---

## Archived Postmortem Runs (Preserved on W&B)

* `run0-vanilla-grpo` (`dl1oshn8`, `bug-seed-reuse`): Tinker `SamplingParams(seed=S)` reused identical seeds across all 16 samples (`unique_frac=0.25`, `informative_groups=2.3%`).
* `run0-vanilla-grpo-v2` (`bdhzh7d4`, `high-lr-explosion`): `lr=1e-4` combined with `T=0.8 / top_k=20` off-policy sampling exploded entropy `0.27 -> 3.48` and hit `100%` truncation by step 38.
* `run0-vanilla-grpo-v3` (`w61ncny1`) & `ablation1-dr-grpo` (`aqf1bo9g`): Pre-`samplefix` A/B controls demonstrating `T=0.8, top_p=0.95, top_k=20` off-policy tail leakage (`entropy 0.26 -> 1.11–1.21` vs. `0.40 -> 0.07–0.11` on-policy).
