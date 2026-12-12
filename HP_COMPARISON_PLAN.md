# Comparison protocol: MSE vs. Euclidean-MSE loss

Status: draft, before the four 60-trial runs.
Scope: `benchmark` and `disch`, each with the global-MSE loss and the
per-target Euclidean loss → 4 arms × 60 Optuna trials.

---

## 1. Research questions

Pin these down *now*, because they decide what gets reported.

| ID | Question | Answered by |
|----|----------|-------------|
| **Q1** | At a *fixed* configuration (and fixed seed), does the Euclidean loss produce better predictions than global MSE? | Phase 3, 2×2 grid (rows) |
| **Q2** | With an *equal tuning budget*, does the Euclidean variant reach a better optimum than the MSE variant? | Phase 1 studies + Phase 3 diagonal |
| **Q3** | Does the loss effect hold across the config space, or is it one lucky config? | Phase 3 (interaction), Phase 1 paired design if available |

Q2 alone is the weaker claim: two independently tuned studies can differ
because of the loss *or* because one got better hyperparameter proposals.

### Roles of the two scenarios (measured on the real data, not assumed)

Computed from `prepare_data_arrays` with the null model (masked per-target mean)
on the training split. "Gradient share" = share of the total loss gradient that
a target receives, i.e. how much of the model's capacity each target commands.

| | `benchmark` | `disch` |
|---|---|---|
| targets | NF_nit, SHA_nit, TTP_nit | the 3 nitrates **+** NF/SHA/TTP_disch |
| n_train per target | 133k – 141k (equal) | 133k – 144k (equal) |
| var(y) in loss space | 0.088 / 0.093 / 0.178 | nitrates 0.088–0.178, discharge **0.83–1.69** |
| gradient share, global MSE | 11 % / 35 % / 54 % | nitrates **11 % total**, discharge 89 % |
| gradient share, Euclidean | 20 % / 36 % / 45 % | nitrates 26 %, discharge 74 % |
| null-model loss (MSE vs Euc.) | 0.1879 vs 0.1734 (1.08×) | 0.8225 vs 0.6364 (1.29×) |

So the two scenarios test different things:

- **`benchmark`** — three comparable nitrate targets. The two losses differ only
  modestly (they shift ~10 pp of gradient from TTP_nit to NF_nit). This is the
  clean, deployment-relevant comparison → **confirmatory**.
- **`disch`** — a high-variance target (discharge, ~10× the variance) takes 89 %
  of the MSE gradient and leaves nitrate with 11 %. Switching to the Euclidean
  loss moves that to 26 %. In this scenario the loss comparison is largely a
  **reallocation of capacity from discharge to nitrate**, not a general quality
  improvement → **mechanism / stress test**, not a confirmatory arm.

Interpretation rule: if the Euclidean advantage on nitrate is *larger* in `disch`
than in `benchmark`, that is evidence for the weighting mechanism (dose-response).
It is not evidence that the Euclidean loss produces better models overall.

Practical consequence: training on 6 targets and evaluating on 3 is only
defensible if the claim is "the Euclidean loss protects the target of interest
when a dominant nuisance target is present". If discharge simply does not matter,
a nitrate-only target set is the cleaner experiment.

## 2. What must never be compared

- **`study.best_value` across the two losses.** Different scales:
  `(mean_t √MSE_t)² ≤ mean_t MSE_t` for identical predictions. Measured on the
  null model: 0.1879 vs 0.1734 in `benchmark` (1.08×) and 0.8225 vs 0.6364 in
  `disch` (1.29×). The Euclidean number is smaller for the *same* predictions.
- **NSE as the arbiter.** Per target `NSE_t = 1 − MSE_t/var_t`, so mean per-target
  NSE is a monotone function of an unweighted variance-normalised MSE — which is
  structurally what the Euclidean loss optimises. Pooled NSE is the mirror image:
  it weights by `n_t·var_t`, which is what global MSE optimises. Whichever NSE
  variant you pick, one arm is favoured by construction.
- **Validation metrics for the final comparison.** Both arms select their
  finalists *by* validation loss → whichever metric each arm optimised is
  contaminated. Report **test** metrics only.
- **Single-seed numbers as results.** `study.best_value` is the minimum over
  noisy draws → optimistically biased (winner's curse).

## 3. Fixed design decisions (do not change mid-experiment)

| Item | Value |
|---|---|
| Arms | `benchmark`, `benchmark_euclidean`, `disch`, `disch_euclidean` |
| Trials per arm | 60 complete trials |
| Search space | identical in all 4 arms: `nodes_lstm{10,20,50}`, `dropout{.1,.2,.3,.5}`, `learning_rate{1e-2,1e-3,1e-4}`, `num_layers{1,2,3}`, `batch_size{32,64}`, `seq_length{6,18,72}`, `nodes_dense{0,32,64}`, `epochs` pinned at 70 → **1944 combos** |
| Code | one fixed commit for all 4 arms; record `git rev-parse HEAD` |
| Storage | one DB, `optuna_study.db` |
| Determinism | `SEED=42`, trial seeds `42 + trial.number`, `patience=5` |
| Env | record torch/CUDA version, hostname, `nproc` |

**On the seeds.** All four arms use the same seed *per trial index* (trial 12 gets
seed 54 everywhere). That is useful — it keeps seed noise from becoming an extra
difference between arms — but it does **not** make the arms paired, because with
TPE trial 12 has a different config in each arm. Pairing needs the same
*(config, seed)* pair, which only happens if the config sequence is identical.
For Phase 3, use the same seed list in all four cells; that part is paired.

### Decision point: sampler — **decided: TPE in all four arms**

Taken on 2026-11-30, after `benchmark` (MSE) finished its 60 trials and `disch`
(MSE) stood at 31. Option A (`RandomSampler` for identical proposals across arms)
is no longer available without throwing away a finished arm, and mixing samplers
between arms would be worse than unmatched proposals. Configs therefore differ
between arms after trial 0, and **the causal claim rests on Phase 3**; the four
studies answer Q2 only.

---

## 4. Phase 0 — preconditions

```bash
# 1. Only the intended studies may exist (legacy history stays)
optuna studies --storage sqlite:///optuna_study.db

# 2. Nothing else may be writing to the DB
pgrep -af hp_training; lsof optuna_study.db 2>/dev/null

# 3. Record the code and environment state
git rev-parse HEAD; git status --short
python -c "import torch, optuna; print(torch.__version__, getattr(torch.version,'cuda',None), optuna.__version__)"
nproc; hostname; date -Is

# 4. If an arm must be reset (space changed -> dynamic-space ValueError):
python -c "import optuna; st='sqlite:///optuna_study.db'; [optuna.delete_study(study_name=n, storage=st) for n in optuna.get_all_study_names(st) if n.startswith('lstm_tuning_') and not n.endswith('legacy')]"
```

Keep the four run commands identical except `--scenario` / `--euclidean`.

## 5. Phase 1 — run the four arms (240 trials)

Use tmux, and log every arm to its own file (the training loop prints per epoch):

```bash
tmux new -s hp
```

Per arm (repeat 4×, one at a time):

```bash
python hp_training.py --scenario benchmark --trials 60 \
  2>&1 | tee -a logs/hp_benchmark_mse_$(date +%F_%H%M).log
```

| Arm | Status (2026-11-30) |
|---|---|
| benchmark, MSE | **60/60 complete** |
| benchmark, Euclidean | not started |
| disch, MSE | 31/60 running |
| disch, Euclidean | not started |

Finish `disch` with a **top-up**, not a fresh 60 — the study already holds 31 trials:

```bash
python -c "
import optuna
s = optuna.load_study(study_name='lstm_tuning_disch', storage='sqlite:///optuna_study.db')
done = len([t for t in s.trials if t.state == optuna.trial.TrialState.COMPLETE])
print('remaining:', 60 - done)"
```

`hp_training.py` cannot resume anyway — it re-runs `study.optimize(n_trials=60)`,
which would add 60 more trials. So pass `--trials $REMAINING`, or stop it and
restart with that number.

**Top-up rule (important).** `load_if_exists=True` means a re-run *adds* trials.
If an arm dies at trial 37, continue with `--trials 23`, not 60. Check the count:

```bash
python -c "
import optuna
s = optuna.load_study(study_name='lstm_tuning_benchmark', storage='sqlite:///optuna_study.db')
done = [t for t in s.trials if t.state == optuna.trial.TrialState.COMPLETE]
print(f'{len(done)} complete, best {min(t.value for t in done):.5f}')"
```

If Option A (RandomSampler) was chosen, change line 245 in `hp_training.py`
and record that in the protocol; a study cannot meaningfully mix samplers.

## 6. Phase 2 — finalist selection (no compute)

First, inventory + the best trials per arm (run this on the VM):

```bash
python -c "
import optuna
st = 'sqlite:///optuna_study.db'
for name in ['lstm_tuning_benchmark', 'lstm_tuning_benchmark_euclidean',
             'lstm_tuning_disch', 'lstm_tuning_disch_euclidean']:
    s = optuna.load_study(study_name=name, storage=st)
    done = [t for t in s.trials if t.state == optuna.trial.TrialState.COMPLETE]
    bad = [t for t in s.trials if t.state != optuna.trial.TrialState.COMPLETE]
    print(f'\n== {name}: {len(done)} complete, {len(bad)} not complete, '
          f'best {min(t.value for t in done):.5f}')
    for t in sorted(done, key=lambda t: t.value)[:5]:
        print(f'   trial {t.number:>3}  {t.value:.5f}  {t.params}')
"
```

Check before anything else: `epochs` is `70` in every trial (space consistency) and
each arm has 60 complete trials with 0 failures.

Then the selection detail, with the diversity matrix:

```bash
python reseed_finalists.py --study lstm_tuning_benchmark --top-k 3 --min-distance 2 --dry-run
```

Record the **trial number** of the best config of each arm — Phase 3 addresses them
with `--trials`. `--top-k 1 --min-distance 0 --dry-run` gives the plain best.

Read the **Hamming distance matrix** printed for each arm:

- distances ≤ 2 → the "top 3" are one region measured three times; that is fine
  for unbiasing but is *not* three independent data points. Say so in the text.
- `--min-distance 2` gives diversity at the price of much worse stored values
  (that is expected, not a bug).

Record the selected trial numbers — Phase 3 reuses them.

## 7. Phase 3 — the 2×2 grid (the inferential core)

For each scenario, take the top config of **each** arm and run it under **both**
losses with the **same** fresh seeds. Paired by seed, so init/dropout/shuffle
cancel and only the loss differs.

|  | MSE loss | Euclidean loss |
|---|---|---|
| **C_MSE** (best of MSE arm) | as-deployed MSE | loss effect at fixed config |
| **C_EUC** (best of Euclidean arm) | loss effect at fixed config | as-deployed Euclidean |

- Diagonal = "as deployed" comparison (Q2).
- Rows = Q1, the causal claim.
- If the loss effect changes sign between the two rows, the conclusion is
  "config-dependent" — report both, claim no winner.

### Why top-1 and not top-3 per arm

The 2×2 already contains **two different configs** per loss, so it is itself the
config-robustness check ("same sign in both rows"). Adding the 2nd/3rd config of
each arm would cost 2× more per row while adding little: those configs are
near-duplicates (TPE concentrates), so they correlate strongly with the top-1 and
carry almost no new information. The variance that actually limits the decision is
**seed** variance, which the paired difference removes — so spend the compute on
seeds instead of configs.

### Budget

| | runs |
|---|---|
| benchmark: 2 configs × 2 losses × 5 seeds | 20 |
| disch: 2 configs × 2 losses × 5 seeds | 20 |
| **total** | **40** |

5 seeds → 5 paired differences per row, 10 when pooled across both rows. Paired
Wilcoxon needs n ≥ 6 for *p* < 0.05 per row, so quote the pooled figure or use
6 seeds (48 runs) if the timeline allows.

### Running the grid

One CSV per scenario, so both studies' cells land in the same table
(`--append` + shared header). `--trials` names the config, `--loss` overrides the
loss the study was tuned with → that is what makes a cell "cross".

```bash
# benchmark: C_MSE = trial 43, C_EUC = trial 12  (replace with your own numbers)
for L in mse euclidean; do
  python reseed_finalists.py --study lstm_tuning_benchmark \
      --trials 43 --loss "$L" --n-seeds 5 --seed-base 1000 \
      --out models/hp_tuning/grid_benchmark.csv --append
  python reseed_finalists.py --study lstm_tuning_benchmark_euclidean \
      --trials 12 --loss "$L" --n-seeds 5 --seed-base 1000 \
      --out models/hp_tuning/grid_benchmark.csv --append
done
```

Same pattern for `disch` with `grid_disch.csv`. The scenario comes from each
study's own attributes, so `--scenario` is optional.

**Smoke-test first** — one run, on the VM, before committing 40:

```bash
python reseed_finalists.py --study lstm_tuning_benchmark --trials 43 --loss mse \
  --n-seeds 1 --out /tmp/smoke.csv
```

Then delete `/tmp/smoke.csv` and start the real grid under `tmux`.

### Output

One row per (config, loss, seed) with `study`, `scenario`, `loss`, all aggregate
metrics, the nitrate-only aggregate (`KGE_nit`), **per-target** metrics
(`KGE_NF_nit`, `KGE_SHA_disch`, …), `epochs_used`, `val_*`, and `hp_*` columns.

## 8. Phase 4 — analysis and decision rule

### Primary endpoint (declare before looking)

**Mean per-target KGE on the test set, unweighted over targets, NaN-safe** — which
is exactly what `calculate_all_metrics` already returns in `KGE`.

Why KGE and not NSE: see §2. KGE combines correlation, variability ratio and bias
ratio, so it is **not** a monotone transform of either loss and cannot be won by
construction. `benchmark` → all 3 targets are nitrate, so the target list needs no
filtering. `disch` → use `KGE_nit` (`include_nitrate_only=True`) as the primary
endpoint, and report the all-target `KGE` alongside so the discharge cost is
visible.

Caveats to state with the numbers:

- KGE is unbounded below; one badly-fit target can dominate the 3- or 6-target
  mean. Report the per-target table and the median as a robustness check.
- Targets with (near-)zero variance give NaN; `_nanmean` skips them — verify the
  target list before trusting the aggregate.
- KGE rewards distributional match, not timing. A model can score well with
  lagged predictions, so report RMSE and NSE as secondary.

### Secondary endpoints

Pooled NSE, RMSE, MAE, MBE, per-target KGE/NSE table (mechanism: which targets
gain and which lose), and the KGE decomposition `(r, α, β)` per target. The
decomposition is what makes the result explainable: if the Euclidean arm wins, is
it through correlation, variability, or bias? `_kling_gupta_efficiency` currently
returns only the aggregate — a ~10-line helper returning the components is worth
adding before Phase 4.

### Decision rule

Call Euclidean "better" only if **all three** hold:

1. the paired difference (EUC − MSE) has the same sign at *both* configs (no
   interaction), and
2. the median paired difference over seeds exceeds the pooled seed σ
   (σ from the Phase 3 spread), and
3. the effect exceeds the pre-registered minimum meaningful difference
   (suggest ΔNSE ≥ 0.01 — write the number down before inspecting results).

If the sign flips between configs → report "config-dependent", give both, and
do not claim a winner. That is a legitimate and publishable result.

### Tables to produce

1. Study level (4 arms): trials, wall time, best-so-far at 20/40/60, finalist
   trial numbers. Show `best_value` only with the caveat that the two losses are
   on different scales, or omit it.
2. Finalists × loss × seeds: mean ± std for all secondary metrics.
3. Per-target NSE for the four 2×2 cells (the "who wins which target" table).
4. Winner's curse: study value vs. fresh-seed mean per arm (offset).
5. Figures: tuning curve (best-so-far vs. trial) per arm; paired scatter of
   EUC vs. MSE per (config, seed) with the identity line.

## 9. Threats to validity (put in the thesis)

- 60 trials / 1944 combos = 3 % coverage; TPE proposals differ between arms
  unless Option A was used.
- `disch` measures target protection under a dominant nuisance target, not
  overall model quality: 89 % of the global-MSE gradient goes to discharge. Any
  nitrate-only win there is expected by construction and must be reported
  together with the discharge metrics.
- One dataset, one chronological split, no cross-validation → no
  generalisation claim beyond this record.
- Early stopping watches each variant's *own* val loss, so epochs differ between
  losses even at identical hps (`epochs_used` is logged).
- The loss changes gradient magnitude, so its optimal learning rate differs;
  matched-hp results (Q1) are a *lower bound* on what the Euclidean loss could do.
- 3 seeds → report per-seed differences, not only means.

## 10. Timeline / compute checkpoint

Measure after the first 5 trials of arm 1:

```
minutes_per_trial = elapsed / 5      total ≈ 240 × minutes_per_trial
```

- ≤ 4 min/trial → ~16 h of trials; 5 seeds in Phase 3 is affordable.
- 10 min/trial → ~40 h; stay at 3 seeds.
- ≥ 20 min/trial → reduce arms to 40 trials each and keep 3 seeds.

Log start/end per arm in a `runs.md` table; a crashed arm is resumable via the
top-up rule, so treat the DB as the state and the shell as disposable.

---

## Amendments (documented, dated 2026-12-12)

Amendments to the pre-registered protocol. Recorded here *before* the affected
results were analysed, with the reason, so the thesis can state what was fixed in
advance and what changed.

1. **Benchmark finalists are trials 44 (C_MSE) and 16 (C_EUC)** — not the
   placeholder numbers in §7 — and `disch` uses 42 (C_MSE) plus **two**
   Euclidean configs, 36 and 60. Reason: in `disch_euclidean` the best trial is a
   singleton (nodes 20 / lr 1e-2 / batch 32) while trials 52–60 form a different
   region (nodes 50 / lr 1e-4 / batch 64), so one config does not represent that
   arm. `benchmark_euclidean` needed no second config because its top-5 trials are
   the *same* config repeated. Budget becomes 20 (benchmark) + 30 (disch) = 50 runs.

2. **`disch` is extended from 5 to 8 fresh seeds** (seeds 1005–1007, appended to
   the same CSV). Reason: with n=5 paired differences the smallest attainable
   two-sided Wilcoxon p is 2/2^5 = 0.0625, so condition 1 of the §8 rule could
   never be supported by a significance claim, however consistent the signs. The
   reason is the test's resolution, not the observed effect. Benchmark stays at 5
   seeds: it already fails conditions 1–3 at 5 seeds and the benchmark is the
   confirmatory "does the loss matter for nitrate at all" scenario. The 8-seed
   `disch` analysis is reported as a robustness check on the 5-seed primary one.

3. **`KGE_nit` is the primary endpoint for `disch`**; for `benchmark` `KGE_nit`
   equals `KGE` (all three targets are nitrate), so the two are interchangeable
   there and both are reported.

4. **Two aborted trials are recorded as FAIL, not deleted.** `disch` trial 1 and
   `disch_euclidean` trial 2 were left RUNNING by crashed processes; they carry no
   value, were never used by TPE, and are marked FAIL for an accurate record.
   Trial budgets are therefore 60 completed per arm (61 in `disch_euclidean`,
   whose first run completed two trials before dying) and 60/60/61/60 overall.
