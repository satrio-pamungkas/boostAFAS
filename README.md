# boostAFAS: Zero-Retraining Inference Verification for SEM Autofocus & Stigmation

`boostAFAS` is a lightweight, inference-time control wrapper for Reinforcement Learning (PPO) agents in **SEM-FASTGym**. Without retraining the base policy or accessing any privileged simulator state, it boosts exhaustive Fold-0 exact-focus convergence from **53.1% to 89.9%** (+36.8 percentage points) while cutting premature wrong stops nearly **5x** (37.4% to 7.6%).

## Key Results (Fold 0 Exhaustive Benchmark All 4,288 Unseen Starts)

Evaluated deterministically across every starting coordinate in all 8 held-out Fold-0 volumes using the identical frozen 500k-step PPO checkpoint (`fold0_plain47_500k`):

| Step Budget | Controller | Exact Success | Wrong Stop | Truncated | Mean Final Dist | Mean Steps (Success) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cap 15** | Baseline PPO (500k) | 13.9% | 7.3% | 78.8% | 1.98 | 12.5 |
| **Cap 15** | **PPO + boostAFAS** | **22.3%** | 33.5% | **44.2%** | **1.86** | 14.6 |
| **Cap 25** | Baseline PPO (500k) | 36.6% | 25.4% | 37.9% | 1.19 | 17.2 |
| **Cap 25** | **PPO + boostAFAS** | **56.2%** | **17.4%** | **26.4%** | **0.93** | 22.3 |
| **Cap 50** | Baseline PPO (500k) | 53.1% | 37.4% | 9.5% | 0.88 | 22.0 |
| **Cap 50** | **PPO + boostAFAS** | **89.9%** | **7.6%** | **2.5%** | **0.46** | 29.9 |

![Tight-Budget Exhaustive Comparison](figures/tight_budget_comparison.png)

## How It Works

A frozen PPO policy navigates quickly from blurred starting states into the neighborhood of focus, but frequently fails near the optimum due to premature stopping on near-optimal ridges, back-and-forth oscillation, and coarse `±2` overshoots. `boostAFAS` intercepts unsafe actions using four deterministic rules:

1. **Relative Sharpness Cache & Peak Snapping:** Logs `(relative_offset -> obs[0])` during each episode and downgrades coarse `±2` actions that would vault past the sharpest known state into fine `±1` moves back onto the peak.
2. **Anti-Oscillation Loop Breaking:** Tracks revisit counts per relative coordinate; after 3+ visits, overrides PPO to probe an unvisited adjacent setting.
3. **1-Step 6-Neighbor Peak Verification:** Intercepts `STOP` until all six immediate face-neighbors (`±Z, ±X, ±Y`) around the candidate peak have been confirmed strictly lower in sharpness.
4. **Budget-Aware Stopping:** Near the step ceiling, snaps back to the sharpest cached coordinate for a best-effort `STOP` instead of silently timing out.

### Zero-Privilege / Hardware-Ready Design
`boostAFAS` **never reads hidden simulator coordinates or ground-truth distances** during action selection. All memory is tracked solely in a relative coordinate frame initialized at `(0, 0, 0)` per episode, updated strictly from commanded lens steps and legal image-sharpness observations (`obs[0]`).

## Qualitative Case Study (`vol_02`)
From start `(-60, -180, -120)` (Dist = 8), Baseline PPO commits a `WRONG_STOP` at Step 24 on a slightly defocused ridge (Dist = 1, sharpness `0.531`). `boostAFAS` breaks PPO's oscillation at Steps 21–23 to uncover exact focus `(0, 0, 0)` (`0.632`), blocks three coarse overshoot attempts, verifies the final unchecked neighbor at Step 32, and locks exact focus at Step 34.

![Unseen Volume vol_02 Rollout](figures/case_study_rollout.png)

## Repository Structure

- `boost_afas.py` : Standalone `boostAFAS` wrapper and `run_verified_episode()` helper.
- `evaluate_boost_afas.py` : Reproducible CLI evaluation script.
- `3.25-tool-utilization.ipynb` : End-to-end executed notebook (dataset setup, PPO training, exhaustive Cap 15/25/50 benchmarks, and case-study plots).
- `runs/exp3_ppo/fold0_plain47_500k/` : Frozen Fold-0 PPO weights and configuration.
- `figures/` : All report figures.

## Quick Reproduction

1. Clone `SEM-FASTGym`, install dependencies, and download the `sem_fastgym_v1` dataset into `data/sem_fastgym_v1/` per the official `SEM-FASTGym` setup instructions.
2. Place `boost_afas.py`, `evaluate_boost_afas.py`, and `runs/exp3_ppo/fold0_plain47_500k/` in the `SEM-FASTGym` workspace root.
3. Run the evaluation script or open `3.25-tool-utilization.ipynb` (Cells 6–8 run directly against the included checkpoint with zero retraining):

```bash
python evaluate_boost_afas.py --run runs/exp3_ppo/fold0_plain47_500k --split val --exhaustive