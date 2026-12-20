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

### 4.3 Training winners reproduce worse on fresh seeds — but not clearly by loss

Winner's curse (study value vs fresh-seed mean of the *same* val loss, i.e. the
fresh runs trained under the loss the study was tuned under):

| arm | tuned under | study value | fresh val loss | ratio |
|---|---|---|---|---|
| benchmark t44 | mse | 0.04098 | 0.0489 | **1.19** |
| benchmark t16 | euclidean | 0.03035 | 0.0345 | **1.14** |
| disch t42 | mse | 0.02831 | 0.0302 | **1.07** |
| disch t36 | euclidean | 0.01543 | 0.0231 | **1.50** |
| disch t60 | euclidean | 0.0158 | 0.0179 | **1.13** |

Every tuning winner reproduces worse on fresh seeds (7–50 % worse, offset
+0.002 to +0.008 in objective units); the strongest case is disch t36 (1.50).
There is no clean split by loss: MSE-tuned arms sit at 1.07–1.19 and
Euclidean-tuned arms at 1.13–1.50, so the Euclidean set is higher on average
only because of t36. What *does* point the same way is the seed SD of the
**test KGE**: the Euclidean cell sd exceeds the MSE cell sd in 4 of 5 cells
(the exception is benchmark t16, 0.0126 vs 0.0259).
**Interpretation: the tuning score is optimistic for every arm, and the
Euclidean configurations are less reproducible across seeds — not
demonstrably more cursed in objective units.**

*Correction (2026-12-20):* an earlier version of this table compared the study
value with the fresh-seed mean **pooled over both losses** (1.05 / 1.33 / 0.89 /
1.80 / 1.49). That mixes two objective scales inside a cell (the null-model
ratio between the scales is 1.08× benchmark, 1.29× disch), so the pooled
numbers were not valid; `section_winners_curse` in `analyze_grid.py` and
`_fig_winners_curse` in `create_figures.py` were fixed to use only the tuned
loss, and Fig. 5 was regenerated. The same-loss comparison is the valid one.
The earlier note that `benchmark_euclidean`'s optimum was "less cursed" or
"more cursed" (1.33 vs 1.05) was an artefact of the same bug and is withdrawn.

### 4.4 A loss × learning-rate interaction is the plausible moderator [hypothesis]

Per-config paired Δ, grouped by learning rate:

| lr | configs | Δ (mean) |
|---|---|---|
| 1e-2 | benchmark t16, benchmark t44, disch t36 | +0.0163, −0.0020, +0.0145 |
| 1e-3 | disch t42 | +0.0248 |
| 1e-4 | disch t60 | **−0.0231** |

The only clearly negative config is also the only one at lr = 1e-4. This is
mechanically plausible: with L_EUCL = (mean_t √MSE_t)², the gradient reweights
target t relative to the global MSE by a factor proportional to 1/√MSE_t, and
L_EUCL ≤ L_MSE by Jensen's inequality, so the same nominal learning rate is a
different effective step size and direction; the two objectives were tuned in
different regions of the LR space. With one config per LR bucket this is a
hypothesis, not a result — it is a candidate explanation for the sign flip,
worth one paragraph in the thesis flagged as post hoc.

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
5. Winner's curse is arm-specific (same-loss ratio 1.07–1.50); any single-seed number is
   meaningless, including `study.best_value`.
6. `NF_nit` has negative NSE and a variance 6–11× smaller than SHA_nit /
   TTP_nit; every aggregate that includes it is dominated by it.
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

---

## 8. Draft: Results and Discussion (Phase 3 grid study)

*Draft, 2026-12-20. Scope: the Phase 3 finalist grid only (loss comparison under
matched hyperparameters and matched seeds); the tuning studies are summarised
only as far as needed to read the grid. All numbers are taken from
`results/grid_report.md`. Tables are numbered 8.x for insertion and should be
renumbered to the thesis scheme. Figures are `figures/fig1_loss_comparison` …
`figures/fig5_winners_curse` (PNG and SVG; captions in `figures/captions.md`);
in-text references to Figs. 1–5 match the labels printed in the files.
Citation placeholders are marked `[Ref: …]`. The `NF_nit` diagnosis is still
pending and is flagged as a placeholder where it would be cited.*

| Figure | File | Content |
|---|---|---|
| Fig. 1 | `figures/fig1_loss_comparison` | cell means ± SD per loss, all seeds |
| Fig. 2 | `figures/fig2_paired_by_seed` | the two losses joined per identical seed |
| Fig. 3 | `figures/fig3_effect_vs_noise` | per-configuration and pooled Δ vs seed noise and 0.01 threshold |
| Fig. 4 | `figures/fig4_per_station` | per-target KGE |
| Fig. 5 | `figures/fig5_winners_curse` | tuning value vs fresh-seed re-evaluation (same loss) |

### 8.1 Results

#### 8.1.1 Design of the matched comparison

We compare two training objectives for the multi-target LSTM [Ref: LSTM,
Hochreiter & Schmidhuber 1997]. The **global MSE loss** averages the squared
error over all observed target values across all targets. The **per-target
Euclidean loss** first computes an MSE per target, takes its square root (the
target's RMSE), averages these roots over the observed targets, and squares the
result:

$$
L_{\mathrm{MSE}}=\frac{1}{N}\sum_i (\hat y_i-y_i)^2, \qquad
L_{\mathrm{EUCL}}=\Big(\frac{1}{T}\sum_{t=1}^{T}\sqrt{\mathrm{MSE}_t}\Big)^2,
\qquad
\mathrm{MSE}_t=\frac{1}{N_t}\sum_{i\in t}(\hat y_i-y_i)^2 .
$$

Both variants multiply by the observation mask before averaging, so
interpolated (imputed) target values do not contribute to the loss. For a single
target the two losses coincide; they differ only when several targets are
trained jointly and their MSEs differ.

Four tuning studies were run — two scenarios × two losses — with an identical
1,944-configuration search space and a TPE sampler [Ref: TPE, Bergstra et al.
2011], 60 completed trials per arm (61 in `disch`×Euclidean; two aborted trials
are recorded as FAIL and were never sampled). Because independently tuned
studies differ through hyperparameters as well as through the loss, the
comparison rests on a matched grid: the best configuration of each tuning arm
was re-trained under **both** losses on identical data and identical fresh
seeds. The fresh seeds (1000–1004 in benchmark, 1000–1007 in `disch`) lie well
above the tuning seeds (42 + trial number) and never occurred during tuning.
For a given seed, initialisation and the stochastic elements of training are
therefore identical in the two arms, and the paired difference isolates the
loss (Q1; Table 8.1).

Table 8.1 — Finalist configurations of the Phase 3 grid.

| Scenario | Config (figure label) | Tuned under | Trial | lr | Batch | LSTM nodes | Dropout | Seq. length | Dense nodes | Fresh seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| benchmark | C_MSE (A) | MSE | 44 | 1e-2 | 64 | 20 | 0.3 | 72 | 0 | 5 |
| benchmark | C_EUC (B) | Euclidean | 16 | 1e-2 | 64 | 50 | 0.5 | 6 | 0 | 5 |
| disch | C_MSE (A) | MSE | 42 | 1e-3 | 64 | 50 | 0.5 | 18 | 0 | 8 |
| disch | C_EUC-a (B) | Euclidean | 36 | 1e-2 | 32 | 20 | 0.1 | 6 | 0 | 8 |
| disch | C_EUC-b (C) | Euclidean | 60 | 1e-4 | 64 | 50 | 0.1 | 6 | 32 | 8 |

*All configurations use one LSTM layer, a maximum of 70 epochs and early
stopping with patience 5. Each configuration is trained under both losses,
giving 20 runs in benchmark (2 configs × 2 losses × 5 seeds) and 48 in `disch`
(3 × 2 × 8). Letters A–C are the labels used in Figs. 2, 4 and 5.*

Benchmark contributes two configurations (C_MSE from trial 44, C_EUC from trial
16). `disch` contributes three: C_MSE (trial 42) and two configurations from
the Euclidean-tuned arm, C_EUC-a (trial 36) and C_EUC-b (trial 60), because the
top of the `disch`×Euclidean study splits into two distinct hyperparameter
regions (20 nodes / lr 1e-2 / batch 32 versus 50 nodes / lr 1e-4 / batch 64).
In benchmark×Euclidean one configuration suffices because the five best trials
are the same configuration repeated. The `disch` arm was extended from 5 to 8
fresh seeds before the results were analysed, for resolution (with n = 5 the
smallest attainable two-sided Wilcoxon p is 0.0625); the 5-seed subset is
reported as a robustness check. Two aborted trials (`disch` trial 1,
`disch_euclidean` trial 2) are marked FAIL, giving completed budgets of
60/60/61/60 trials.

The primary endpoint is the **mean per-target KGE on the test set** [Ref: KGE,
Gupta et al. 2009], unweighted over targets and computed only on observed
(non-imputed) values. In `disch` it is restricted to the three nitrate targets
(KGE_nit); in benchmark all targets are nitrate, so KGE_nit = KGE. The
secondary endpoint in `disch` is the all-target KGE over six targets. Loss
effects are paired differences Δ = KGE_EUCL − KGE_MSE per seed within a
configuration (positive = Euclidean better), summarised by their mean, median
and 95% CI over seeds. The pre-registered minimum meaningful difference is
0.01 KGE. A loss is to be called better only if (1) Δ has the same sign at
every configuration, (2) the median Δ over seeds exceeds the pooled within-cell
seed SD σ, and (3) |Δ| exceeds the minimum meaningful difference. Because
two-sided Wilcoxon tests cannot reach p < 0.05 with five paired seeds, the
number of seeds favouring each loss is reported throughout.

#### 8.1.2 Primary endpoint: no loss effect above the detection limit

Table 8.2 — Test KGE_nit per grid cell, mean ± SD over fresh seeds.

| Scenario | Config | Tuned under | n | MSE loss | Euclidean loss |
|---|---|---|---|---|---|
| benchmark | C_MSE (t44) | MSE | 5 | 0.5917 ± 0.0133 | 0.5897 ± 0.0214 |
| benchmark | C_EUC (t16) | Euclidean | 5 | 0.5858 ± 0.0259 | 0.6021 ± 0.0126 |
| disch | C_MSE (t42) | MSE | 8 | 0.6370 ± 0.0210 | 0.6618 ± 0.0229 |
| disch | C_EUC-a (t36) | Euclidean | 8 | 0.6125 ± 0.0250 | 0.6270 ± 0.0270 |
| disch | C_EUC-b (t60) | Euclidean | 8 | 0.6834 ± 0.0089 | 0.6603 ± 0.0287 |

Table 8.3 — Within-configuration paired contrast (Δ = Euclidean − MSE, KGE_nit) and pre-registered decision rule.

| Scenario | Config | n | Mean Δ | Median Δ | SD Δ | 95% CI | Seeds EUC > MSE |
|---|---|---|---|---|---|---|---|
| benchmark | C_MSE (t44) | 5 | −0.0020 | +0.0023 | 0.0183 | [−0.0248, +0.0207] | 3/5 |
| benchmark | C_EUC (t16) | 5 | +0.0163 | +0.0264 | 0.0286 | [−0.0192, +0.0518] | 4/5 |
| benchmark | **pooled** | 5 | **+0.0071** | **+0.0138** | 0.0205 | [−0.0184, +0.0326] | 4/5 |
| disch | C_MSE (t42) | 8 | +0.0248 | +0.0279 | 0.0364 | [−0.0057, +0.0552] | 6/8 |
| disch | C_EUC-a (t36) | 8 | +0.0145 | +0.0244 | 0.0255 | [−0.0068, +0.0358] | 6/8 |
| disch | C_EUC-b (t60) | 8 | −0.0231 | −0.0301 | 0.0294 | [−0.0476, +0.0015] | 2/8 |
| disch | **pooled** | 8 | **+0.0054** | **+0.0030** | 0.0165 | [−0.0084, +0.0192] | 4/8 |

| Decision-rule condition | benchmark | disch |
|---|---|---|
| [1] same sign at every configuration | FAIL under the mean (mixed: +0.0163 / −0.0020); medians positive at both | FAIL (mean and median mixed) |
| [2] median Δ > pooled seed σ | FAIL (0.0138 < 0.0191) | FAIL (0.0030 < 0.0232) |
| [3] median Δ > minimum meaningful difference (0.010) | PASS (0.0138 > 0.010) | FAIL (0.0030 < 0.010) |
| **Verdict** | **no winner** | **config-dependent; no winner** |

Across the five configurations, mean test KGE_nit ranged from 0.586 to 0.683
(Table 8.2, Fig. 1). In benchmark, the paired Euclidean-minus-MSE difference
was positive for C_EUC (+0.0163, favoured by 4 of 5 seeds) and slightly
negative for C_MSE (−0.0020, 3 of 5 seeds); pooled over the two configurations
it was +0.0071 (mean) and +0.0138 (median), 95% CI [−0.0184, +0.0326]
(Table 8.3, Fig. 2). The pooled within-cell seed SD was σ = 0.0191. In `disch`,
Δ was +0.0248 for C_MSE (6/8 seeds), +0.0145 for C_EUC-a (6/8) and −0.0231 for
C_EUC-b (2/8); pooled it was +0.0054 (mean) and +0.0030 (median), 95% CI
[−0.0084, +0.0192], 4/8 seeds, with σ = 0.0232.

Neither scenario satisfies the pre-registered decision rule (Table 8.3). In
benchmark, condition [2] fails clearly (0.0138 < 0.0191). Condition [1] fails
under the mean, whose sign differs between the two configurations (+0.0163 and
−0.0020); the medians are positive at both configurations (+0.0264 and +0.0023),
but because the protocol does not prescribe which summary statistic condition
[1] uses, the conservative reading is applied and the condition is recorded as
failed. Only condition [3] passes (0.0138 > 0.010). In `disch`, all three
conditions fail: the sign of Δ differs between configurations under both the
mean and the median, the median effect (0.0030) is far below the seed noise
(0.0232), and it is below the 0.01 KGE threshold. The verdict is therefore
**no winner** in benchmark and **config-dependent, no winner** in `disch`.

Two remarks qualify the pooled numbers. First, the pooled CI in `disch` is
descriptive only: when the configurations have opposite signs, averaging
cancels the interaction that is the effect under test (the pooled row in Fig. 3
is labelled accordingly). Second, restricting `disch` to the five
pre-amendment seeds leaves the verdict unchanged: mean +0.0125, median +0.0143,
σ = 0.0213, 4/5 seeds, with the same sign flip (C_EUC-b −0.0286 versus C_MSE
+0.0415 and C_EUC-a +0.0246). The three added seeds moved the pooled mean from
+0.0125 to +0.0054, which is within seed noise.

#### 8.1.3 The as-deployed comparison (Q2) contradicts itself

Table 8.4 — The as-deployed (diagonal) and crossed-loss cells, KGE_nit (mean over seeds).

| Scenario | Deployed MSE arm (C_MSE / MSE) | Deployed Euclidean arm (C_EUC / Euclidean) | Δ diagonal | C_EUC under MSE | C_MSE under Euclidean |
|---|---|---|---|---|---|
| benchmark | 0.5917 | 0.6021 | +0.0104 | 0.5858 | 0.5897 |
| disch | 0.6370 | 0.6270 | −0.0100 | 0.6125 | 0.6618 |

*The `disch` diagonal uses the top-1 Euclidean configuration C_EUC-a (t36), as
in the pre-registered Q2. Using the second Euclidean finalist C_EUC-b (t60)
instead gives 0.6603 and a diagonal difference of +0.0233.*

Table 8.4 contrasts the losses as they would be deployed: each configuration
scored under the loss it was tuned with (the diagonal of the grid). In
benchmark the diagonal difference is +0.0104, numerically just above the
pre-registered 0.01 KGE threshold; in `disch` it is −0.0100, i.e. of the
opposite sign. The diagonal is not stable within `disch` either: because the
Euclidean-tuned arm contributes two finalists, choosing C_EUC-b as its
representative gives +0.0233 instead of −0.0100. The crossed cells do not
produce a consistent pattern: in benchmark each configuration is slightly
better under the loss it was tuned with (C_MSE 0.5917 under MSE vs 0.5897 under
Euclidean; C_EUC 0.6021 under Euclidean vs 0.5858 under MSE), whereas in
`disch` C_EUC-a is worse than C_MSE
under both losses (0.6125 vs 0.6370 and 0.6270 vs 0.6618) and C_EUC-b is better
than C_MSE under MSE (0.6834 vs 0.6370) but not under Euclidean (0.6603 vs
0.6618). The as-deployed comparison (Q2) thus contradicts itself across
scenarios and across the choice of Euclidean finalist; it remains confounded
with configuration selection, because each configuration's hyperparameters were
tuned under the loss with which it is scored. The matched contrast of §8.1.2
(Q1) is the causal estimate.

#### 8.1.4 Secondary endpoint: no cost to the discharge targets

In `disch`, the all-target KGE (mean over six targets) lay between 0.754 and
0.805 per cell (Table 8.6). Its paired contrast was +0.0061 for C_MSE (5/8
seeds), +0.0131 for C_EUC-a (7/8) and −0.0014 for C_EUC-b (2/8); pooled it was
+0.0060 (mean) and +0.0022 (median), 95% CI [−0.0023, +0.0142], 6/8 seeds. No
discharge target shows a consistent loss effect (Table 8.7): the mean Δ was
+0.0155 for NF_disch (17/24), +0.0089 for SHA_disch (14/24) and −0.0049 for
TTP_disch (11/24). The pre-registered mechanism predicted a nitrate gain
bought at a discharge cost; no such trade-off is visible in these data.

#### 8.1.5 Per-target results, the aggregate, and the NSE anomaly

Table 8.5 — Per-target test KGE by configuration and loss, benchmark (mean over seeds).

| Config / loss | NF_nit | SHA_nit | TTP_nit | Mean of 3 | Median of 3 | Mean without NF |
|---|---|---|---|---|---|---|
| C_MSE (t44) / MSE | 0.220 | 0.813 | 0.742 | 0.592 | 0.742 | 0.778 |
| C_MSE (t44) / Euclidean | 0.210 | 0.784 | 0.776 | 0.590 | 0.776 | 0.780 |
| C_EUC (t16) / MSE | 0.227 | 0.759 | 0.771 | 0.586 | 0.759 | 0.765 |
| C_EUC (t16) / Euclidean | 0.233 | 0.786 | 0.788 | 0.602 | 0.786 | 0.787 |

Table 8.6 — Per-target test KGE by configuration and loss, discharge scenario (mean over seeds).

| Config / loss | NF_nit | SHA_nit | TTP_nit | NF_disch | SHA_disch | TTP_disch | Mean of 6 | Median of 6 | Mean nitrate (KGE_nit) |
|---|---|---|---|---|---|---|---|---|---|
| C_MSE (t42) / MSE | 0.303 | 0.780 | 0.828 | 0.877 | 0.927 | 0.908 | 0.771 | 0.853 | 0.637 |
| C_MSE (t42) / Euclidean | 0.348 | 0.791 | 0.847 | 0.863 | 0.933 | 0.878 | 0.777 | 0.855 | 0.662 |
| C_EUC-a (t36) / MSE | 0.249 | 0.780 | 0.808 | 0.864 | 0.917 | 0.903 | 0.754 | 0.836 | 0.613 |
| C_EUC-a (t36) / Euclidean | 0.243 | 0.827 | 0.812 | 0.903 | 0.923 | 0.893 | 0.767 | 0.860 | 0.627 |
| C_EUC-b (t60) / MSE | 0.416 | 0.808 | 0.826 | 0.926 | 0.918 | 0.933 | 0.805 | 0.872 | 0.683 |
| C_EUC-b (t60) / Euclidean | 0.368 | 0.799 | 0.814 | 0.947 | 0.932 | 0.958 | 0.803 | 0.873 | 0.660 |

Table 8.7 — Per-target paired KGE contrast (Euclidean − MSE), pooled over configurations and seeds within each scenario.

| Scenario | Target | n (config × seed) | Mean Δ | Median Δ | Seeds EUC > MSE |
|---|---|---|---|---|---|
| benchmark | NF_nit | 10 | −0.0025 | −0.0086 | 4/10 |
| benchmark | SHA_nit | 10 | −0.0012 | +0.0067 | 5/10 |
| benchmark | TTP_nit | 10 | +0.0251 | +0.0178 | 5/10 |
| disch | NF_nit | 24 | −0.0035 | −0.0058 | 10/24 |
| disch | SHA_nit | 24 | +0.0162 | +0.0175 | 15/24 |
| disch | TTP_nit | 24 | +0.0034 | +0.0026 | 13/24 |
| disch | NF_disch | 24 | +0.0155 | +0.0194 | 17/24 |
| disch | SHA_disch | 24 | +0.0089 | +0.0094 | 14/24 |
| disch | TTP_disch | 24 | −0.0049 | −0.0034 | 11/24 |

Fig. 4 and Tables 8.5–8.6 show that the averaged scores conceal large
differences between stations. In benchmark, NF_nit reached KGE 0.210–0.233
across the four cell × loss combinations, against 0.759–0.813 for SHA_nit and
0.742–0.788 for TTP_nit. The three-target mean (0.586–0.602) is therefore
essentially a statement about NF_nit: without NF_nit it lies at 0.765–0.787,
and the median across the three targets at 0.742–0.786. In `disch` the same gap
appears among the nitrate targets (NF_nit 0.243–0.416, SHA_nit 0.780–0.827,
TTP_nit 0.808–0.847), while the discharge targets score 0.863–0.958; the
six-target median (0.836–0.873) sits well above the six-target mean. The
per-target loss contrasts are small and mostly change sign (Table 8.7):
benchmark NF_nit −0.0025, SHA_nit −0.0012, TTP_nit +0.0251; `disch` −0.0035,
+0.0162, +0.0034, +0.0155, +0.0089, −0.0049. None is systematic.

The target-standardised Nash–Sutcliffe efficiency [Ref: NSE, Nash & Sutcliffe
1970] shows why it should not be used as a headline here. In benchmark,
aggregate NSE was 0.396–0.451; per target it was −0.103 to −0.295 for NF_nit
(negative in every cell, i.e. worse than the observed mean), 0.831–0.862 for
SHA_nit and 0.598–0.641 for TTP_nit. In `disch`, NSE_NF_nit ranged −0.09 to
+0.13, NSE_SHA_nit 0.82–0.84, NSE_TTP_nit 0.62–0.68, and the discharge targets
0.96–0.99. The test variance implied by MSE_t/(1 − NSE_t) is 0.0254 for NF_nit,
0.1576 for SHA_nit and 0.2711 for TTP_nit: NF_nit varies about 6× less than
SHA_nit and 11× less than TTP_nit. Since NSE_t = 1 − MSE_t/var_t, the same
absolute squared error counts 6–11× more on NF_nit than on the other nitrate
targets. This explains the apparent anomaly under benchmark C_MSE, where
aggregate NSE fell from 0.4482 (MSE loss) to 0.3959 (Euclidean loss) while
aggregate KGE changed by only −0.0020: the drop is carried by NSE_NF_nit, which
moved from −0.115 to −0.295 in that cell. Over cells and seeds the paired NSE
contrast on NF_nit is −0.113 (3/10 seeds favouring Euclidean), corresponding to
ΔMSE_NF = 0.113 × 0.0254 ≈ 0.0029 — invisible in RMSE, but large in NSE units
precisely because of the small variance. This is a scaling artefact of the
efficiency score, not evidence of a loss effect on nitrate quality; we
therefore keep KGE as the primary endpoint and report NSE only per target.

#### 8.1.6 Training length is governed by the learning rate, not the loss

Table 8.8 — Effective training length (`epochs_used`) by configuration and loss.

| Scenario | Config | Loss | Mean epochs | Min–max |
|---|---|---|---|---|
| benchmark | C_MSE (t44) | MSE | 9.8 | 8–12 |
| benchmark | C_MSE (t44) | Euclidean | 9.2 | 7–14 |
| benchmark | C_EUC (t16) | MSE | 9.0 | 6–14 |
| benchmark | C_EUC (t16) | Euclidean | 8.6 | 7–11 |
| disch | C_MSE (t42) | MSE | 17.4 | 10–33 |
| disch | C_MSE (t42) | Euclidean | 17.2 | 10–30 |
| disch | C_EUC-a (t36) | MSE | 12.8 | 9–17 |
| disch | C_EUC-a (t36) | Euclidean | 11.0 | 7–16 |
| disch | C_EUC-b (t60) | MSE | 22.6 | 19–30 |
| disch | C_EUC-b (t60) | Euclidean | 24.8 | 19–32 |

Mean epochs ranged from 8.6 to 9.8 in benchmark, and in `disch` from 11.0–12.8
(C_EUC-a, lr 1e-2) through 17.2–17.4 (C_MSE, lr 1e-3) to 22.6–24.8 (C_EUC-b,
lr 1e-4). Within a configuration the two losses stopped within about two epochs
of each other (Table 8.8). Training length was therefore governed mainly by
the learning rate: at lr = 1e-2 the validation loss rises again shortly after
its minimum (a smoke run went from 0.0543 at epoch 7 to 0.0912 at epoch 8), so
early stopping terminates within a few epochs, whereas lr = 1e-4 needs roughly
23–25 epochs to converge to a similar loss. The tuned optimum at lr = 1e-2 sits
at the stability boundary, and its score depends on where the oscillation is
interrupted; because both losses are trained and stopped under the same
protocol, the paired contrast remains internally fair, but the effective
training budget is a property of the configuration, not of the loss.

#### 8.1.7 Reproducibility of the tuned winners

Table 8.9 — Tuning value vs fresh-seed re-evaluation (same loss and objective scale within a row).

| Scenario | Arm (trial) | Tuned under | Study value | Fresh-seed mean | Fresh SD | Ratio (fresh / study) |
|---|---|---|---|---|---|---|
| benchmark | t44 | MSE | 0.04098 | 0.0489 | 0.0031 | 1.19 |
| benchmark | t16 | Euclidean | 0.03035 | 0.0345 | 0.0025 | 1.14 |
| disch | t42 | MSE | 0.02831 | 0.0302 | 0.0018 | 1.07 |
| disch | t36 | Euclidean | 0.01543 | 0.0231 | 0.0030 | 1.50 |
| disch | t60 | Euclidean | 0.01584 | 0.0179 | 0.0007 | 1.13 |

*Study value = single-seed validation objective of the selected trial; fresh-seed
mean = mean validation objective of the same configuration retrained with the
same loss on fresh seeds. Absolute values are on the arm's own objective scale
and are not comparable across arms; the ratio is dimensionless.*

For each tuning arm we compared the objective value of the selected trial (its
single-seed validation loss under the loss it was tuned with) with the mean
validation loss of the same configuration retrained on fresh seeds under the
same loss (Table 8.9, Fig. 5). All five winners reproduced worse: ratios of
fresh to tuning value were 1.19 (benchmark C_MSE), 1.14 (benchmark C_EUC), 1.07
(`disch` C_MSE), 1.50 (`disch` C_EUC-a) and 1.13 (`disch` C_EUC-b), i.e. 7–50%
worse, with offsets of +0.002 to +0.008 in objective units. The MSE-tuned arms
(1.07 and 1.19) and the Euclidean-tuned arms (1.13, 1.14 and 1.50) overlap;
only `disch` C_EUC-a stands out. The test-set seed SD points in the same
direction: the Euclidean cell SD exceeds the MSE cell SD in four of five
configurations (exception benchmark C_EUC: 0.0126 vs 0.0259; Table 8.2). The
two loss arms optimise different objective scales — the same null prediction
has a Euclidean loss 1.08× the MSE loss in benchmark and 1.29× in `disch` — so
absolute values must never be compared across arms; the within-arm ratio is
dimensionless but rests on a single selected seed per arm.

### 8.2 Discussion

#### 8.2.1 A bounded negative result

We find no effect of the per-target Euclidean loss on test-set nitrate KGE
that the design can resolve. With a paired-difference SD of about 0.02 KGE,
the matched grid has 80% power (two-sided α = 0.05, Δ ≈ 2.8 σ/√n) to detect a
difference of about 0.026 KGE with n = 5 seeds (benchmark) and about 0.02 KGE
with n = 8 seeds (`disch`); detecting the pre-registered 0.01 KGE would have
required roughly 30 seeds per cell. The point estimates (+0.0071 in benchmark,
+0.0054 in `disch`) are below that detection limit and change sign across
configurations (Fig. 3). The result is therefore a bound rather than an
equality:

> No effect of the per-target Euclidean loss on test-set nitrate KGE larger
> than ≈0.02 KGE is detectable at this sample size. The point estimates are
> +0.007 (benchmark) and +0.005 (`disch`), i.e. below the detection limit, and
> they change sign between configurations. The loss effect is therefore
> **config-dependent at best, and smaller than the noise floor of the design**.

This is the pre-registered negative branch of the decision rule, and it is
informative in both directions: an effect of the size the mechanism predicted
(a meaningful nitrate gain in the discharge scenario) is excluded at ≈0.02
KGE, and no scenario produces a consistent sign. At the same time, effects
below about 0.02 KGE remain compatible with the data; the experiment was
designed to detect 0.02, not to prove exact equality of the losses.

#### 8.2.2 Why the matched contrast, not the as-deployed comparison

A naive comparison of the two tuning arms — each winner scored under the loss
it was tuned with — would have produced a positive benchmark result: +0.0104
KGE, just above the pre-registered threshold of 0.01 (§8.1.3, Table 8.4). Such
a claim would have been an artefact of configuration selection:
hyperparameters and loss were varied together, so a difference between two
independently tuned winners is equally attributable to the loss and to
whichever hyperparameters TPE happened to propose. Three observations confirm
that the diagonal is not a loss effect: it reverses sign in `disch`
(−0.0100); within `disch` it changes sign again when the second Euclidean
finalist is used (+0.0233 for C_EUC-b); and the crossed cells show no consistent
pattern. The pre-registered decision rule, which required the matched
comparison, thus changed the conclusion from "Euclidean is better on benchmark"
to "no detectable loss effect" — a compact illustration of why Q1 (matched
hyperparameters) and Q2 (as deployed) must be separated and of why a
pre-registered rule constrains the reporting of the more flattering number.

#### 8.2.3 Mechanism: no visible reallocation; learning rate as a post-hoc moderator

The protocol pre-registered a mechanism, not only a direction. In `disch`,
discharge has the larger variance and dominates the gradient of the global MSE
loss (measured on the training split: 89% of the gradient from the three
discharge targets, 11% from nitrate). Under the Euclidean loss, where each
target's RMSE enters with equal weight, that share is predicted to shift to
26% nitrate and 74% discharge. The matched contrast should then show a nitrate
gain accompanied by a discharge loss in `disch`, and a weaker or absent effect
in benchmark (nitrate only). Neither occurred: the all-target contrast in
`disch` is +0.006 (6/8 seeds), no discharge target shows a consistent change
(Table 8.7), and the per-target contrasts scatter around zero. At n = 8, the
predicted reallocation is not visible.

A post-hoc pattern is worth recording as a hypothesis. The only clearly
negative configuration, C_EUC-b (`disch`, lr = 1e-4; Δ = −0.0231, 2/8 seeds),
is also the only configuration trained at lr = 1e-4; all configurations at
lr ≥ 1e-3 have positive point estimates (+0.0145, +0.0163, +0.0248), apart
from benchmark C_MSE (−0.0020 at lr = 1e-2), which is indistinguishable from
zero. Mechanically, the two losses define different optimisation problems:
with L_EUCL = (mean_t √MSE_t)², the gradient contribution of target t is
reweighted relative to the global MSE by a factor proportional to 1/√MSE_t,
and by Jensen's inequality L_EUCL ≤ L_MSE for the same predictions, so the same
nominal learning rate corresponds to a different direction and magnitude of
update. Configurations tuned for the Euclidean loss at lr = 1e-4 may therefore
sit at a different distance from their optimum than the MSE-tuned winner. With
one configuration per learning-rate bucket this remains a hypothesis; testing
it requires a loss × learning-rate factorial at a fixed configuration (two
losses × three learning rates × five seeds, ≈30 runs). It is also why the
matched-hyperparameter contrast is a lower bound on what a Euclidean loss could
achieve under its own optimal learning rate, not an upper bound.

#### 8.2.4 Winner's curse: every arm optimistic, Euclidean cells noisier

All five tuning winners lost 7–50% of their objective value when retrained on
fresh seeds under the same loss (§8.1.7, Table 8.9, Fig. 5). The winner's curse
is therefore not a property of one loss: with one selected seed per arm, the
best-of-60 trial value is an optimistic estimate of performance for both
objectives. The ratios do not separate the losses cleanly (MSE 1.07 and 1.19;
Euclidean 1.13, 1.14 and 1.50). What does separate them is seed variability:
the test-metric SD of the Euclidean cells is larger than that of the MSE cells
in four of five configurations (Table 8.2). Together with the mean result,
this suggests that the Euclidean objective yields configurations whose
performance depends somewhat more on the random seed; given the small number
of arms this is a secondary observation, not a confirmed property. Two
practical consequences follow: `study.best_value` must never be compared across
loss arms (the objective scales differ; the null-model ratio is 1.08× in
benchmark and 1.29× in `disch`), and no single-seed performance number should
be reported as a result.

#### 8.2.5 NF_nit and the choice of headline metric

The per-target results qualify the aggregate score more strongly than the loss
comparison does. In benchmark, the headline mean KGE of about 0.59 is dominated
by NF_nit, which scores 0.21–0.23 with negative NSE in every cell, while
SHA_nit and TTP_nit reach 0.74–0.81 (§8.1.5, Tables 8.5 and 8.7, Fig. 4).
Without NF_nit the mean is 0.77–0.79, and the median across targets is
0.74–0.79. NF_nit also has the smallest variance of all targets (about 6×
smaller than SHA_nit and 11× smaller than TTP_nit), which is why the
variance-normalised NSE is dominated by it and why a small absolute error
change there produced an apparent 0.05 drop in aggregate NSE at an almost
unchanged KGE (§8.1.5). Reporting only the mean KGE, or only NSE, for a
scenario containing NF_nit therefore hides which station the evaluation is
actually about.

We report the mean-over-targets endpoint together with the per-target table,
the median across targets and the per-target NSE, and we read the loss
contrast against all three. Why NF_nit is so much harder to model — whether
the low score reflects its small variance, data quality near a detection
limit, a few observed test-period extremes, or the interpolation/imputation
mask — is not answered by the grid and is the subject of an ongoing diagnostic
[placeholder: NF_nit diagnosis]. The planned decomposition of KGE into
correlation, variability and bias per target [Ref: KGE decomposition, Gupta et
al. 2009] could not be computed from the grid output and should accompany that
diagnosis. Until then, the NF_nit result should be treated as a property of the
data–model combination, not of either loss. Because KGE is unbounded below
[Ref: Knoben et al. 2019], a single negative target can move a mean over three
or six targets by an arbitrary amount, which is a further reason to report the
median across targets alongside the mean.

#### 8.2.6 Practical implications

- **Loss choice.** For this data set, model class and training budget, the
  choice between global MSE and per-target Euclidean loss is not a lever for
  nitrate KGE: no effect above ≈0.02 KGE was detected in either scenario, and
  the sign is configuration-dependent. On the present evidence there is no
  basis for preferring the Euclidean loss; global MSE is the simpler objective
  and its tuning winners were not less reproducible (1.07–1.19 vs 1.13–1.50).
- **First-order choices lie elsewhere.** Descriptively, the scenario shifted
  nitrate KGE by more than any loss effect we could have detected: mean KGE_nit
  was 0.586–0.602 across benchmark cells and 0.613–0.683 across `disch` cells.
  This contrast is *not* controlled — `disch` adds three targets, removes the
  three discharge columns from the predictors (targets are never model inputs)
  and was tuned separately — so it is not evidence that multi-task training
  helps nitrate; the controlled three-arm comparison is a follow-up
  [placeholder: benchmark vs `disch` comparison]. It does show that the
  target set, the input features and the evaluation metric are first-order
  decisions compared with the loss.
- **Design of future loss comparisons.** A decision-grade comparison of two
  training objectives needs either many more seeds — about 30 per cell to
  resolve 0.01 KGE at the observed seed noise — or a pre-registered threshold
  matched to the resolution the budget can afford (≈0.02 KGE at 5–8 seeds).
  Matched-hyperparameter pairs on identical seeds are cheap (5–8 runs per
  configuration) and remove the configuration-selection confound; they should
  be the default unit of comparison.
- **Reporting.** Report per-target metrics alongside any mean, include the
  median across targets, and do not use NSE as a headline when a low-variance
  target such as NF_nit is present.

#### 8.2.7 Limitations and threats to validity

1. **Single record, single split.** One data set and one chronological
   60/20/20 split, no spatial or temporal cross-validation; no claim extends
   beyond this record.
2. **Lower bound.** The matched-hyperparameter contrast evaluates the
   Euclidean loss at configurations tuned under a shared learning-rate grid;
   the post-hoc learning-rate pattern (§8.2.3) implies that the Euclidean loss
   might do better at its own optimum. The design bounds the effect at matched
   settings, not the best achievable with either loss.
3. **Early stopping.** Each run stops on its own validation loss with patience
   5, so `epochs_used` can differ between losses at identical hyperparameters
   (§8.1.6, Table 8.8). The comparison remains paired by seed, but the two arms
   may stop at slightly different points.
4. **Power.** Five and eight seeds resolve ≈0.026 and ≈0.02 KGE; effects below
   that cannot be excluded. With n = 5 the smallest two-sided Wilcoxon p is
   0.0625, so no significance claim is possible in benchmark and none is made.
5. **Amendment.** The `disch` arm was extended from 5 to 8 seeds before
   analysis for resolution; the 5-seed subset gives the same verdict
   (§8.1.2).
6. **Tuning coverage and TPE.** 60 trials per arm explore ≈3% of the
   1,944-point space, and TPE proposals differ between arms, so the four
   studies do not sample identical hyperparameters. This is why the matched
   grid, not a comparison of study values, carries the causal claim.
7. **Winner's curse.** Tuning winners are optimistic by 7–50% on re-evaluation
   (Table 8.9); every claim rests on fresh seeds, not on study values.
8. **NF_nit.** Negative NSE in benchmark, variance 6–11× smaller than the other
   nitrate targets, dominating every averaged metric; diagnosis pending; the
   per-target r/α/β decomposition has not been computed.
9. **Scenario contrast not controlled.** Benchmark and `disch` differ in target
   set, predictor set and tuned hyperparameters; their scores are compared
   descriptively only.
10. **Metric.** KGE rewards correlation, variability and bias in a specific
    combination and is unbounded below; all inferential statements concern
    KGE_nit (and, secondarily, KGE over all targets). Per-target MSE/RMSE/NSE
    are reported but not used for inference.

#### 8.2.8 Conclusion

Replacing the global MSE loss with a per-target Euclidean loss did not improve
test-set nitrate KGE in either scenario by an amount the design can detect.
The matched, seed-paired contrast is +0.007 KGE in benchmark and +0.005 in
`disch` — below the ≈0.02 KGE detection limit — and changes sign between
configurations, so the pre-registered rule yields no winner and a
config-dependent effect at most. The attractive as-deployed difference
(+0.010 benchmark) is confounded with configuration selection and reverses in
`disch`. Secondary observations refine rather than overturn this answer: every
tuning winner is optimistic on fresh seeds; the Euclidean configurations are
somewhat noisier across seeds; and the aggregate score is dominated by a
single station whose low variance also explains the apparent NSE anomaly.
Within this design, the choice of loss is a second-order decision compared
with the choice of scenario, target set and evaluation metric.
