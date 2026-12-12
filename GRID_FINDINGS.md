# Phase 3 finalist grid — findings log

Companion to `HP_COMPARISON_PLAN.md` (protocol) and `analyze_grid.py` (tables).
Everything below is either a *measured* number from a run, or explicitly marked
**[pending]** / **[hypothesis]**. Nothing is quoted from `study.best_value`
except where the winner's-curse comparison explicitly needs it.

Last updated: 2026-12-12 (benchmark grid + disch grid complete; disch 8-seed
top-up and the disch analysis still open).

---

## 1. Status

| item | state |
|---|---|
| `lstm_tuning_benchmark` arm (60 trials, TPE seed 42) | done, best = trial 44, 0.04098 |
| `lstm_tuning_benchmark_euclidean` arm (60) | done, best = trial 16, 0.03035 |
| `lstm_tuning_disch` arm (60) | done, best = trial 42, 0.02831 |
| `lstm_tuning_disch_euclidean` arm (61) | done, best = trial 36, 0.01543 |
| benchmark grid, 2 configs × 2 losses × 5 seeds | **done**, 20 rows |
| disch grid, 3 configs × 2 losses × 5 seeds | **done**, 30 rows |
| disch 8-seed top-up (seeds 1005–1007) | open, 18 runs |
| `analyze_grid.py` written + tested | done (tested on synthetic data only) |
| per-target analysis | open (needs the CSVs) |

Budgets: 60 completed trials per arm; `disch_euclidean` has 61 because its first
run completed trials 0–1 before dying on trial 2. Two aborted trials (`disch`
trial 1, `disch_euclidean` trial 2) were left `RUNNING` by the crashed process,
carry no value, were never sampled by TPE, and are marked `FAIL` for the record.

## 2. Grid setup

**Cells.** Top-1 trial per arm, re-trained under *both* losses on 5 fresh seeds
(1000–1004), which are disjoint from the tuning seeds (42…102). The `loss`
column is what the run actually used, so `loss ≠ tuned` marks a crossed cell.

| arm | config | tuned under | trial |
|---|---|---|---|
| C_MSE | benchmark | mse | 44 |
| C_EUC | benchmark | euclidean | 16 |
| C_MSE | disch | mse | 42 |
| C_EUC-a | disch | euclidean | 36 |
| C_EUC-b | disch | euclidean | 60 |

Endpoint: **mean per-target KGE on the test set**, unweighted, NaN-safe
(`KGE_nit` for `disch`; identical to `KGE` in `benchmark`).

Minimum meaningful difference, fixed before looking: **Δ = 0.01 KGE**.

## 3. Benchmark results (complete)

All three benchmark targets are nitrate (`NF_nit`, `SHA_nit`, `TTP_nit`), so
`KGE_nit == KGE` and there is no nitrate/discharge trade-off to unwind here.

### 3.1 The 2×2 cells (KGE, mean ± sd over 5 seeds)

| cell | under MSE | under Euclidean | Δ (EUC − MSE) |
|---|---|---|---|
| C_MSE (t44) | 0.5917 ± 0.0133 | 0.5897 ± 0.0214 | −0.0020 |
| C_EUC (t16) | 0.5858 ± 0.0259 | 0.6021 ± 0.0126 | +0.0163 |
| marginal mean | 0.5887 | 0.5959 | +0.0071 |

Grid integrity: 20 rows, 4 cells × 5 seeds, 0 duplicates, 0 NaN in `KGE_nit`.

### 3.2 Decision rule (§8) — verdict: **config-dependent, no winner**

| condition | result |
|---|---|
| 1. same sign at all configs | **FAIL** (− on t44, + on t16) |
| 2. median paired diff > pooled seed σ (0.0191) | **FAIL** (0.0071 vs 0.0191) |
| 3. median paired diff > MMD (0.01) | **FAIL** (0.0071 vs 0.01) |

**Conclusion: for nitrate in the benchmark scenario there is no evidence that
the per-target Euclidean loss changes predictive KGE.** The estimated loss
effect is +0.0071 KGE (≈1.2 % relative), it is smaller than the seed noise
(σ = 0.0191) and smaller than the pre-registered meaningful difference, and it
changes sign between the two configurations. Per §8 this is reported as both
rows with no claimed winner.

The "as deployed" diagonal looks better (+0.0104: 0.6021 vs 0.5917), but each
config wins under the loss it was tuned with (t44 under MSE, t16 under
Euclidean). That is selection, not a loss effect — which is exactly why the
row-wise contrast is the causal estimate.

### 3.3 Secondary metrics

| cell | NSE | RMSE |
|---|---|---|
| C_MSE / mse | 0.4482 ± 0.0419 | 0.2152 ± 0.0029 |
| C_MSE / euc | 0.3959 ± 0.0444 | 0.2166 ± 0.0043 |
| C_EUC / mse | 0.4512 ± 0.0559 | 0.2161 ± 0.0078 |
| C_EUC / euc | 0.4496 ± 0.0371 | 0.2109 ± 0.0062 |

Two things worth recording:

- **NSE is 2–3× noisier than KGE** across seeds (σ ≈ 0.04–0.06 vs 0.013–0.026).
  This independently justifies KGE as the endpoint.
- **[hypothesis] An NSE anomaly that no aggregate metric explains.** For C_MSE
  (t44), NSE falls 0.4482 → 0.3959 (−0.052) under the Euclidean loss while KGE
  moves −0.002 and RMSE moves −0.0014. A 5-point NSE change from a 0.7 % RMSE
  change can only come from a **low-variance target**, because
  `NSE_t = 1 − MSE_t / var_t` inflates that target's contribution. This is the
  signature the two losses should produce (global MSE weights targets by
  variance, Euclidean weights them equally). **Test it with the per-target
  table; if the change is concentrated on the low-variance station, the
  mechanism is confirmed and it is a thesis paragraph; if it is not, the NSE
  difference is noise.** Not yet checked.

### 3.4 Winner's curse

Single-seed tuning objective vs fresh-seed reproduction:

| cell | study value | fresh val loss | offset | ratio |
|---|---|---|---|---|
| C_MSE (t44) | 0.04098 | 0.05427 (1 seed, smoke run) | +0.0133 | 1.32 |
| C_EUC (t16) | 0.03035 | **[pending]** (script prints the 5-seed mean) | | |

Already >30 % at one seed. **The honest number for the benchmark MSE arm is the
fresh-seed one, not `study.best_value`.** Also note `disch` and `disch_euclidean`
study values are on a different scale from each other (0.0283 vs 0.0154); they
must never be compared across losses.

### 3.5 Training length — the models train for ~9 epochs, not 70

| cell | MSE arm | Euclidean arm |
|---|---|---|
| t44 | 9.8 ± 1.48 | 9.2 ± 2.95 |
| t16 | 9.0 ± 3.08 | 8.6 ± 1.67 |

`lr = 1e-2` with early stopping `patience = 5` stops at epoch 7–12 of 70. The
smoke run shows why: val loss 0.0543 at epoch 7 → 0.0912 at epoch 8, KGE 0.584 →
0.251. The model reaches its val minimum and then diverges. Consequences:

- The tuned optimum sits at the **stability boundary**, and scores depend on the
  epoch at which the oscillation happens to be interrupted → large seed variance,
  and the reason the winner's curse is so large.
- It is not "under-trained": it is converged-then-diverged. But a lower learning
  rate might find a better minimum, so the comparison is valid *at the tuned
  operating point*, not as a statement about either loss's best possible score.
  State this as a threat to validity; do not silently re-tune.
- Both arms ran under the same protocol, so the comparison is internally fair.

### 3.6 A tuning-space finding

Every top config in all four arms uses `num_layers = 1` and `nodes_dense = 0`,
and `benchmark_euclidean`'s top-5 trials are the **same configuration five
times** (nodes 50, dropout 0.5, lr 1e-2, 1 layer, batch 64, seq 6, no dense
layer). TPE collapsed onto a corner of the search space. Two implications:

- 60 trials per arm was sufficient; more trials would have added near-duplicates.
- The `benchmark_euclidean` optimum is *stable* (five independent visits), so its
  stored value is less winner's-cursed than the MSE arm's, whose top-5 are five
  different configs. Do not over-read the 0.03035 vs 0.04098 gap.

## 4. disch results

**[pending]** — 30 rows written to `models/hp_tuning/grid_disch.csv`
(trials 42, 36, 60 × `mse`/`euclidean` × seeds 1000–1004), not yet analysed.
Expected structure: 3 cells × 2 losses × 5 seeds; 6 targets, `KGE_nit` over 3,
`KGE` over 6.

Known before analysis: under global MSE, discharge takes 89 % of the gradient
(nitrate 11 %); under the Euclidean loss, nitrate rises to 26 %. So the
mechanistic prediction is *nitrate KGE up, discharge KGE down*, and the
"all-target" KGE is the wrong scoreboard for that trade. Report `KGE_nit` as the
endpoint and `KGE` alongside as the cost.

To fill in: run `python analyze_grid.py --md models/hp_tuning/grid_report.md`
on the VM and paste the tables here.

## 5. Threats to validity (to carry into the thesis)

1. One dataset, one chronological split, no cross-validation → no generalisation
   claim beyond this record.
2. The loss changes gradient magnitude, so the *same* learning rate is not the
   same effective step size. Matched-hp comparisons (Q1) are therefore a lower
   bound on what the Euclidean loss could achieve with its own LR — already
   visible in `disch`, where C_EUC-a uses lr 1e-2 / batch 32 and C_EUC-b uses
   lr 1e-4 / batch 64.
3. Early stopping watches each arm's own val loss, so `epochs_used` differs
   between loss arms at identical hyperparameters. Logged, not corrected.
4. Five paired seeds cannot reach p < 0.05 by a two-sided Wilcoxon (floor
   0.0625). Benchmark is therefore reported descriptively; `disch` gets 8 seeds
   as a robustness check (plan, Amendments §2).
5. KGE is unbounded below and the aggregate is a 3- or 6-target mean, so one
   badly fit target can dominate. The per-target table and its median are the
   robustness check.
6. Selection: each finalist was chosen on a single validation seed. That is why
   the winner's-curse table exists and why the fresh-seed numbers are quoted.

## 6. Reproduction

```bash
# the four tuning arms already live in optuna_study.db (60 trials each)
# benchmark grid (20 runs)
for L in mse euclidean; do
  python reseed_hp_finalists.py --study lstm_tuning_benchmark \
      --trials 44 --loss "$L" --n-seeds 5 --seed-base 1000 \
      --out models/hp_tuning/grid_benchmark.csv --append
  python reseed_hp_finalists.py --study lstm_tuning_benchmark_euclidean \
      --trials 16 --loss "$L" --n-seeds 5 --seed-base 1000 \
      --out models/hp_tuning/grid_benchmark.csv --append
done

# disch grid (30 runs), then the 8-seed top-up (18 runs)
for L in mse euclidean; do
  python reseed_hp_finalists.py --study lstm_tuning_disch \
      --trials 42 --loss "$L" --n-seeds 5 --seed-base 1000 \
      --out models/hp_tuning/grid_disch.csv --append
  for T in 36 60; do
    python reseed_hp_finalists.py --study lstm_tuning_disch_euclidean \
        --trials $T --loss "$L" --n-seeds 5 --seed-base 1000 \
        --out models/hp_tuning/grid_disch.csv --append
  done
done

# analysis
python analyze_grid.py --md models/hp_tuning/grid_report.md
```

## 7. Things not to do

- Do not compare `study.best_value` between an MSE arm and a Euclidean arm:
  different objective scales (measured null-model ratio 1.08× in benchmark and
  1.29× in disch).
- Do not quote NSE as the headline; it is a monotone transform of one arm's
  objective and 2–3× noisier.
- Do not trust the pooled paired CI when the two configs disagree in sign —
  averaging cancels the interaction, which is the effect under test.
- Do not re-run a successful grid cell with `--append`: it duplicates its rows
  (caught now by the duplicate check in `analyze_grid.py`, but avoid it).
