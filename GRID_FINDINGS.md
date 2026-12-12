# Phase 3 finalist grid — findings

Companion to `HP_COMPARISON_PLAN.md` (protocol + amendments) and
`analyze_grid.py` (tables). Every number below was produced by
`analyze_grid.py` from `results/grid_benchmark.csv` and
`results/grid_disch.csv`; the raw report is `results/grid_report.md`.

Nothing here quotes `study.best_value` as a result except the winner's-curse
table, which exists to show why it must not be quoted.

---

## 1. Status

| item | state |
|---|---|
| 4 tuning arms, 60 trials each (`disch_euclidean`: 61) | done |
| benchmark grid: 2 configs × 2 losses × 5 seeds | **done**, 20 rows |
| disch grid: 3 configs × 2 losses × **8** seeds | **done**, 48 rows |
| `analyze_grid.py`, report | done |
| 2 aborted trials marked FAIL | done |

Budgets: 60 completed trials per arm (`disch_euclidean` 61, because its first
run completed trials 0–1 before dying on trial 2). Two aborted trials (`disch`
trial 1, `disch_euclidean` trial 2) are recorded as FAIL and were never sampled
by TPE.

## 2. Grid setup

Top-1 trial per arm, re-trained under *both* losses on fresh seeds (1000–1004,
plus 1005–1007 in `disch`) that are disjoint from the tuning seeds (42…102).

| scenario | cell | tuned under | trial | lr | batch | nodes | dropout | seq | dense |
|---|---|---|---|---|---|---|---|---|---|
| benchmark | C_MSE | mse | 44 | 1e-2 | 64 | 20 | 0.3 | 72 | 0 |
| benchmark | C_EUC | euclidean | 16 | 1e-2 | 64 | 50 | 0.5 | 6 | 0 |
| disch | C_MSE | mse | 42 | 1e-3 | 64 | 50 | 0.5 | 18 | 0 |
| disch | C_EUC-a | euclidean | 36 | 1e-2 | 32 | 20 | 0.1 | 6 | 0 |
| disch | C_EUC-b | euclidean | 60 | 1e-4 | 64 | 50 | 0.1 | 6 | 32 |

Endpoint: mean per-target KGE on the test set, unweighted, NaN-safe
(`KGE_nit`; identical to `KGE` in benchmark, where all three targets are
nitrate). Pre-registered minimum meaningful difference: **Δ = 0.01 KGE**.

## 3. Answer to the research question

**Q1 (causal, matched hyperparameters): no reliable effect of the loss.**

| scenario | pooled Δ (EUC−MSE) | per-config Δ | signs | σ_seed | verdict |
|---|---|---|---|---|---|
| benchmark | +0.0071 mean / +0.0138 median | +0.0163 / −0.0020 | mean flips, median doesn't | 0.0191 | no winner |
| disch | +0.0054 mean / +0.0030 median | +0.0145, +0.0248, −0.0231 | flips | 0.0232 | config-dependent |

Neither scenario satisfies the §8 decision rule. Condition 2 (effect > seed
noise) fails in both, and condition 1 (same sign at every config) fails in
`disch` and is not even robust to the choice of summary statistic in
`benchmark` (the C_MSE row is −0.0020 by mean, +0.0023 by median).

**Q2 (as deployed, each config on its own loss): also no.** The diagonal delta is
+0.0104 in benchmark and **−0.0100** in `disch` — opposite signs in the two
scenarios, so the "as deployed" comparison contradicts itself.

### The precise form of the answer

With a paired-difference σ of ~0.02 KGE, the design resolves a difference of
about **0.02 KGE in `disch`** (n=8) and **0.026 KGE in benchmark** (n=5) at 80 %
power (`Δ ≈ 2.8 σ/√n`). Detecting the pre-registered 0.01 KGE would need ~30
seeds per cell. So the defensible statement is not "the losses are equal" but:

> No effect of the per-target Euclidean loss on test-set nitrate KGE larger
> than ≈0.02 KGE is detectable at this sample size. The point estimates are
> +0.007 (benchmark) and +0.005 (`disch`), i.e. below the detection limit, and
> they change sign between configurations. The loss effect is therefore
> **config-dependent at best, and smaller than the noise floor of the design**.

That is a legitimate, publishable negative result — and it was the pre-registered
outcome path for a sign flip.

## 4. Secondary findings (these are the interesting part)

### 4.1 `NF_nit` is the dominant, near-unpredictable target

Benchmark, per-target KGE (mean over seeds):

| cell / loss | NF_nit | SHA_nit | TTP_nit | mean of 3 | median of 3 | mean without NF |
|---|---|---|---|---|---|---|
| C_MSE (t44) / mse | 0.220 | 0.813 | 0.742 | 0.5917 | 0.742 | 0.778 |
| C_MSE (t44) / euc | 0.210 | 0.784 | 0.776 | 0.5897 | 0.767 | 0.780 |
| C_EUC (t16) / mse | 0.227 | 0.759 | 0.771 | 0.5858 | 0.743 | 0.765 |
| C_EUC (t16) / euc | 0.233 | 0.786 | 0.788 | 0.6021 | 0.770 | 0.787 |

- `NF_nit` scores ≈0.22 (model barely beats the mean) while the other two score
  ≈0.77–0.80. The headline "KGE ≈ 0.59" is almost entirely NF dragging an
  otherwise good model down: **without NF the aggregate is 0.77–0.79**.
- `NSE_NF_nit` is **negative** (−0.13 to −0.20): on NF the model is worse than
  climatology.
- Implied variance, from `MSE_t / (1 − NSE_t)`: **NF 0.0254, SHA 0.1576, TTP
  0.2711** — NF's variance is 6× smaller than SHA's and 11× smaller than TTP's.
  That is why NSE is unusable here: `NSE_t = 1 − MSE_t/var_t` amplifies NF's
  errors ~11× more than TTP's for the same absolute MSE.

**Consequence for the write-up:** report the per-target table and the
median-across-targets alongside the mean; state explicitly that the aggregate is
dominated by one target with negative NSE. Do not use NSE as a headline for any
scenario containing NF.

### 4.2 The NSE anomaly earlier flagged is now explained

For C_MSE under the Euclidean loss, aggregate NSE fell 0.4482 → 0.3959 while
KGE moved −0.002. That drop is `NSE_NF_nit` (−0.20 → −0.13 across cells,
per-seed contrast −0.113, 3/10 seeds). In absolute error terms it is a
ΔMSE_NF ≈ 0.11 × 0.0254 ≈ **0.0028** — invisible in RMSE, visible in NSE only
because NF's variance is tiny. The original low-variance hypothesis was correct;
the anomaly is an artefact of the variance normalisation, not a modelling effect.

### 4.3 Euclidean-tuned configurations generalise worse to fresh seeds

Winner's curse (study value vs fresh-seed mean of the same val loss):

| arm | tuned under | study value | fresh val loss | ratio |
|---|---|---|---|---|
| benchmark t44 | mse | 0.04098 | 0.0432 | **1.05** |
| benchmark t16 | euclidean | 0.03035 | 0.0402 | **1.33** |
| disch t42 | mse | 0.02831 | 0.0253 | **0.89** |
| disch t36 | euclidean | 0.01543 | 0.0278 | **1.80** |
| disch t60 | euclidean | 0.0158 | 0.0236 | **1.49** |

Every MSE-tuned winner reproduces at ≈1.0 or better; every Euclidean-tuned
winner reproduces 33–80 % worse. Cell seed-σ points the same way: the
Euclidean cell sd exceeds the MSE cell sd in 4 of 5 cells (the exception is
benchmark t16). **Interpretation: the Euclidean
objective is no better on the mean and gives configurations whose advantage is
less reproducible.** This is a more defensible secondary claim than any
mean-shift, and it is consistent across all five arms.

*Correction of an earlier note:* I had written that `benchmark_euclidean`'s
optimum looked "less winner's-cursed" because TPE visited the same config five
times. That was wrong — TPE convergence is not seed stability. Measured, it is
the *more* cursed of the two benchmark arms (1.33 vs 1.05).

### 4.4 A loss × learning-rate interaction is the plausible moderator [hypothesis]

Per-config paired Δ, grouped by learning rate:

| lr | configs | Δ (mean) |
|---|---|---|
| 1e-2 | benchmark t16, benchmark t44, disch t36 | +0.0163, −0.0020, +0.0145 |
| 1e-3 | disch t42 | +0.0248 |
| 1e-4 | disch t60 | **−0.0231** |

The only clearly negative config is also the only one at lr = 1e-4. This is
mechanically plausible: the Euclidean loss scales the gradient by ≈`2·mean RMSE`,
so the same nominal learning rate is a different effective step size, and the
two objectives were tuned in different regions of the LR space. With one config
per LR bucket this is a hypothesis, not a result — but it is the reason the sign
flip exists, and it is worth one paragraph.

### 4.5 No nitrate/discharge trade-off materialised

The pre-registered mechanistic prediction was: under global MSE, discharge takes
89 % of the gradient, so Euclidean should buy nitrate at the cost of discharge.
Measured (all-target KGE, pooled over the three disch configs): **+0.0060
(6/8 seeds)**, i.e. no cost to discharge. Per target:

| target | Δ (EUC−MSE) | seeds favouring EUC |
|---|---|---|
| NF_nit | −0.0035 | 10/24 |
| SHA_nit | +0.0162 | 15/24 |
| TTP_nit | +0.0034 | 13/24 |
| NF_disch | +0.0155 | 17/24 |
| SHA_disch | +0.0089 | 14/24 |
| TTP_disch | −0.0049 | 11/24 |

Nothing is consistent except that nothing moves much. The gradient-share argument
predicted a *reallocation*; no reallocation is visible at 8 seeds.

### 4.6 Training length varies 2–3× with the learning rate, not with the loss

`epochs_used`, mean: benchmark 8.6–9.8 (all lr = 1e-2); disch C_EUC-a 11–13
(lr 1e-2), C_MSE 17 (lr 1e-3), C_EUC-b 23–25 (lr 1e-4). Within a config the two
losses stop at similar epochs, so the loss itself does not change the effective
training budget much — the learning rate does. The benchmark models stop at
epoch 7–12 of 70 because lr = 1e-2 diverges after its val minimum (smoke run:
val 0.0543 at epoch 7 → 0.0912 at epoch 8). Both arms ran the same protocol, so
the comparison is internally fair, but the tuned optimum sits at the stability
boundary and its score depends on where the oscillation is interrupted.

## 5. Threats to validity

1. One dataset, one chronological split, no cross-validation → no generalisation
   claim beyond this record.
2. Matched-hp comparison is a *lower bound* for the Euclidean loss: its optimum
   was tuned at a fixed LR grid shared with MSE, and §4.4 suggests the LR
   interaction is real.
3. Early stopping watches each arm's own val loss → unequal `epochs_used` at
   identical hyperparameters (logged, not corrected).
4. Power: 8 seeds resolve ≈0.02 KGE, not 0.01. Effects below that cannot be
   excluded, only bounded.
5. Winner's curse is arm-specific (0.89–1.80); any single-seed number is
   meaningless, including `study.best_value`.
6. `NF_nit` has negative NSE and 1/40th the variance of the best target; every
   aggregate that includes it is dominated by it.
7. KGE is unbounded below, so the 3- or 6-target mean is fragile; the
   median-across-targets is reported alongside.

## 6. Reproduction

```bash
# grid (already run; kept for the appendix)
for L in mse euclidean; do
  python reseed_hp_finalists.py --study lstm_tuning_benchmark \
      --trials 44 --loss "$L" --n-seeds 5 --seed-base 1000 \
      --out models/hp_tuning/grid_benchmark.csv --append
  python reseed_hp_finalists.py --study lstm_tuning_benchmark_euclidean \
      --trials 16 --loss "$L" --n-seeds 5 --seed-base 1000 \
      --out models/hp_tuning/grid_benchmark.csv --append
done
# disch: trials 42 (C_MSE), 36 and 60 (C_EUC), seeds 1000-1004 then 1005-1007

# analysis (works locally on the pulled copies, or on the VM)
python analyze_grid.py results/grid_benchmark.csv results/grid_disch.csv \
    --md results/grid_report.md
```

## 7. Things not to do

- Do not compare `study.best_value` across loss arms (different objective
  scales; measured null-model ratio 1.08× benchmark, 1.29× disch).
- Do not quote NSE as a headline for any scenario containing `NF_nit`.
- Do not quote the pooled paired CI when the configs disagree in sign: averaging
  cancels the interaction, which is the effect under test.
- Do not re-run a successful grid cell with `--append` (duplicates; caught by the
  duplicate check, but avoid it).
- Do not present the 8-seed `disch` result as if it were pre-registered at 8;
  it is an amendment (plan, Amendments §2).
