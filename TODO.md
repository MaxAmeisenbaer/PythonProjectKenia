# TODO

Open items for the LSTM loss comparison, ordered by priority. `GRID_FINDINGS.md`
holds the results quoted below, `HP_COMPARISON_PLAN.md` the pre-registered
protocol, `figures/captions.md` the figure text, `results/grid_report.md` the
full numeric report.

## Urgent

- [ ] **Diagnose the weak `NF_nit` performance — it currently sets the headline
      numbers.**
      Facts (`results/grid_report.md`, "per-target KGE by cell"):
      `KGE_NF_nit` = 0.21–0.23 (benchmark) and 0.25–0.39 (disch), while `SHA_nit`
      and `TTP_nit` reach 0.76–0.84. `NSE_NF_nit` is −0.13 and −0.20 in the two
      benchmark cells (−0.09 … +0.13 in disch). The implied variance of
      `NF_nit` is ≈0.025 against ≈0.16 and ≈0.27 at the other two nitrate
      stations, i.e. the target is close to constant. Consequence: the pooled
      `KGE` over all targets (≈0.59 benchmark) is NF-dominated; without NF it is
      0.77–0.79, and the median-across-targets is 0.742–0.770. Every averaged
      number in the thesis is therefore pulled down by one station, and the loss
      comparison is partly a comparison of how each loss handles that station.
      First diagnostic — do not guess before this: **KGE decomposition** into
      correlation `r`, variability ratio `α` and bias ratio `β`, per station and
      per cell. That single table decides which of the hypotheses below is live:
      low `r` = the model does not track the dynamics; low `α` = it smooths the
      series away (plausible given the tiny variance); `β ≠ 1` = a level/bias
      problem.
      Hypotheses to test, roughly in order of plausibility:
      1. **Near-constant target.** Nitrate at NF may sit near a detection limit or
         be dominated by long low-flow periods. Check percentiles, share of
         repeated values, autocorrelation, and how many test rows fall in the
         interquartile range. If the observed range is tiny, KGE is dominated by
         noise and 0.2 may be a realistic ceiling — that is a *data* statement,
         not a model failure, and belongs in the thesis as such.
      2. **Outliers / sensor artefacts.** `Ausreißer_Liste.xlsx` exists in the
         repo and may already list NF nitrate spikes. Check the test window for
         spikes and re-score with them flagged; one event can dominate KGE when
         the variance is small.
      3. **Smoothing.** If `α < 1` clearly, compare predicted vs observed SD and
         look at a time-series overlay for the test period: does the model
         predict a nearly flat line around the mean?
      4. **Lag / phase.** If `r` is moderate but KGE is poor, cross-correlate
         prediction and observation (lags ±1…±5 steps). The other two stations
         are not lagged, so a station-specific lag would point at the input
         alignment for NF rather than at the model.
      5. **Few observed test points.** Evaluation already excludes imputed
         values (`evaluate_model._compute_metrics_per_target` masks them), so
         NF's score rests only on the observed rows — count them. A few hundred
         points with a tiny variance give a wide sampling error; report a
         bootstrap CI next to the score if n is small.
      Concretely: a small read-only script (`diagnose_nf.py`) that takes one grid
      model (e.g. benchmark C_MSE, trial 44) and prints (a) the KGE decomposition
      for all three nitrate stations, (b) observed/predicted percentiles and SD,
      (c) a test-period time series PNG into `figures/`. Inputs: the artifacts the
      tuning runs actually save (`best_model.pt`, `feature_scaler.pkl`,
      `target_transformations.pkl`, `best_config.json`) — note that the HP-tuning
      runs save **no** predictions and no split file, so the script has to rebuild
      the test set from the config and predict. Alternatively re-run one model
      through `lstm_main.py`, which does write `predictions_full.npy` and
      `*_split_boundaries.csv`.
      Deliverable: a short subsection "Why `NF_nit` scores low" with the
      decomposition table and one time-series figure, plus a **decision** on how
      to report: keep the pooled mean (with the caveat), report the
      median-across-targets as primary, or report NF separately — the last two
      would be a documented amendment, since the pooled mean is what the plan
      pre-registered.
      Why urgent: it can move the headline from 0.59 to 0.77 without any model
      change, and an examiner will ask about it before asking about the loss.

## High priority

- [x] **Draft the Results/Discussion section from `GRID_FINDINGS.md`, including
      the power statement and the `NF_nit` caveat — this is the deliverable that
      actually needs writing.**
      **Done 2026-12-20: appended as `GRID_FINDINGS.md` §8** (English, Phase 3
      grid study only, citation placeholders `[Ref: …]`, tables 8.1–8.9,
      references to Figs. 1–5, `NF_nit` diagnosis flagged as placeholder).
      While writing it, a bug in the winner's-curse table surfaced (the fresh
      validation loss had been averaged over both losses, mixing objective
      scales); fixed in `analyze_grid.py` / `create_figures.py`, report and
      Fig. 5 regenerated, `GRID_FINDINGS.md` §4.3 corrected.
      Content to cover, in this order:
      1. The answer: no loss effect larger than ≈0.02 KGE is detectable —
         benchmark +0.0071 mean / +0.0138 median (σ = 0.0191), disch +0.0054 /
         +0.0030 (σ = 0.0232); decision rule fails on (1) sign agreement in both
         scenarios, and on (2)/(3) in disch. Verdict: no winner, config-dependent.
      2. Why the pre-registered rule was the right instrument: it forbids the
         attractive but wrong claim "Euclidean is better on the benchmark
         diagonal" (+0.0104), which is contaminated by config selection (Q2 is
         not the causal estimate).
      3. The four secondary findings: `NF_nit` (see urgent item), the NSE
         anomaly (`NSE_NF_nit`, ΔMSE ≈ 0.0028 invisible in RMSE), the winner's
         curse (same-loss ratios 1.07–1.19 MSE vs 1.13–1.50 Euclidean; every
         arm optimistic, no clean split by loss), and training length being
         driven by LR rather than by the loss.
      4. Power statement: Δ ≈ 2.8σ/√n → 0.02 KGE is resolvable with n = 8, 0.026
         with n = 5; 0.01 KGE would need ~30 seeds/cell. State explicitly that
         the experiment was designed to detect 0.02, so "no detectable effect"
         means "no effect ≥ 0.02", not "exactly zero".
      5. Threats to validity: two aborted trials (disch t1, disch_euclidean t2)
         marked FAIL; `disch_euclidean` has 61 complete trials vs 60; the
         benchmark top-5 was one repeated config while disch had two distinct
         regions (hence 2 vs 3 configs); condition 1 is evaluated under both mean
         and median, and the conservative reading is applied.
      6. Mechanism paragraph, clearly flagged as post hoc: the only negative
         configuration is the only `lr = 1e-4` one (see low-priority item).
      Figures to reference: `fig1` (the comparison), `fig2` (paired per seed),
      `fig3` (effect vs. resolution — the "no detectable difference" figure),
      `fig4` (per station — the `NF_nit` caveat), `fig5` (winner's curse).
      Captions are in `figures/captions.md` (EN/DE). Cross-check every number
      against `results/grid_report.md`; do not retype from memory.
      Definition of done: a section that a supervisor can read without the code,
      with one table of the four cells (mean ± SD, n) and no claim that the data
      cannot support.

- [ ] **Benchmark vs. discharge: why is nitrate KGE *higher* when three extra
      targets are trained?**
      Observed: benchmark cells 0.586–0.602 vs disch cells 0.613–0.683 on the
      same nitrate endpoint. That gap is larger than the loss effect under study
      (≈0.02), so it needs an explanation before the write-up — otherwise a
      reader may attribute it to the loss.
      What the code actually changes (`data_prepro.load_data`,
      `scenario_config._add_disch`, `_scale_features`):
      - the rows and the 60/20/20 split are **identical**: no rows are dropped
        (gaps are interpolated, and imputed values are excluded at scoring time
        by the target mask), so both scenarios score nitrate on the same test
        points — worth verifying once, but the code suggests it;
      - the disch scenario adds `NF_disch`/`SHA_disch`/`TTP_disch` as targets, and
        since target columns are dropped from the predictors, it **removes those
        three columns from the input features**;
      - the masked MSE averages over observed values, so 6 targets instead of 3
        halve the per-target gradient (like a smaller learning rate) — consistent
        with disch training longer (11–25 vs 8.6–9.8 epochs).
      So two candidate causes (multi-task / loss scale vs. losing discharge as an
      input), plus one confound (the two grids use different tuned HPs).
      Step 1 (cheap): verify the split identity at one fixed config — row counts,
      index, and per-target mask counts for the nitrate targets in both
      scenarios. If it holds, the comparison is valid and the follow-up isolates
      the cause.
      Step 2 (controlled, 3 arms × 5 seeds = 15 runs, no tuning): one fixed
      configuration, identical seeds,
        A: 3 nitrate targets, discharge as input (= benchmark),
        B: 6 targets, discharge not as input (= disch),
        C: 3 nitrate targets, discharge **not** as input
           (`_get_scenario_config(..., missing_measurements=["disch"])`).
      If C lands at the disch level, the gain comes from dropping the discharge
      inputs; if C stays at the benchmark level, it is the multi-task / loss-scale
      effect. (A fourth arm — 6 targets *and* discharge as input — needs a switch
      to stop `_scale_features` dropping target columns; add it only if the first
      three are ambiguous.)
      Step 3: figures — (a) per-station nitrate KGE, benchmark vs disch, paired by
      seed; (b) the A/B/C arms; (c) optionally `fig4` split by scenario. Extend
      `create_figures.py --grid` with a `--scenarios` mode instead of writing a
      second script.
      Note: the existing grid comparison across scenarios is not controlled — the
      configs were tuned separately (benchmark t44/t16 vs disch t42/t36/t60) — so
      it cannot support a "multi-task helps/hurts" claim on its own.
      Deliverable: one short subsection ("the target set matters more than the
      loss") with the 3-arm figure, or a documented statement of what cannot be
      separated.

## Medium

- [ ] **Overhaul the legacy part of `create_figures.py` (lines 1–~300).**
      State: `data_type_exclusion_graphs()` and its helpers still target the old
      `models/<scenario>/` layout (`predictions_full.npy`,
      `split_boundaries.csv`), carry `[MISPARAM]`/`[MISDESC]` placeholder
      docstrings, hard-coded paths and a mix of German and English labels. The
      new `--grid` section (added 2026-12-12) is independent and works.
      Work: decide keep-or-delete for the legacy functions; if kept, move the
      loaders into a shared module used by both the legacy and the grid figures,
      replace the placeholders with real docstrings, put paths behind arguments,
      and route all labels through the `LABELS` dict. Add a short README block at
      the top of the file stating which entry point produces which figures.
      Do this only after the thesis figures are final — it cannot change any
      result, and touching working code before the write-up is a needless risk.

## Low priority

- [ ] **Loss × learning-rate factorial (mechanism check).**
      Motivation: the only clearly negative configuration in the grid is also the
      only one trained at `lr = 1e-4` (Δ = −0.023 KGE, 2/8 seeds), while every
      configuration at `lr >= 1e-3` is positive (+0.015 … +0.025). With one
      configuration per LR bucket this is a hypothesis, not a result
      (`GRID_FINDINGS.md` §4.4). Because L_EUCL = (mean_t √MSE_t)², the gradient
      reweights target t relative to global MSE by a factor proportional to
      1/√MSE_t (and L_EUCL ≤ L_MSE by Jensen), so the same nominal learning rate
      is a different effective step size and direction — a plausible mechanism
      for the sign flip.
      Experiment: take one configuration (e.g. benchmark C_EUC, trial 16) and
      vary **only** the learning rate over {1e-3, 1e-2, 3e-2} × both losses,
      5 seeds each → 2 × 3 × 5 = 30 runs (~30–60 min, runs stop at 9–25 epochs).
      Report as a 2 × 3 interaction figure; do not fold into the main decision
      rule, because the grid is already answered.
      Why low priority: it cannot change the answer to the main question, only
      explain the sign flip. Add it only if the thesis wants a mechanism section
      or an examiner asks why the effect is config-dependent.

## Done (for orientation)

- Four 60-trial tuning studies, the finalist grids (benchmark 4 cells × 5 seeds,
  disch 6 cells × 8 seeds), `analyze_grid.py`, `results/grid_report.md`,
  `GRID_FINDINGS.md`, and the five figures in `figures/` (PNG + SVG + captions).
