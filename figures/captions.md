# Figure captions

Letters A, B, C label the tuned configurations; the loss in brackets is the one used during hyperparameter tuning. Each configuration is then trained again with **both** losses on identical data and identical random seeds.

## Benchmark (nitrate only)

- **Fig. 1  Does the choice of loss change nitrate performance?** — Benchmark (nitrate only), 5 random seeds per point. Dots are means over seeds, whiskers +/-1 SD, small dots are the individual seeds; the grey band is the spread of a single cell caused by the seed alone (SD = 0.019 KGE).
- **Fig. 2  Same configuration, two losses, same random seed** — each grey line joins the two losses for one identical seed (blue dot = MSE, orange dot = Euclidean). Mean difference over seeds: A -0.002, B +0.016.
- **Fig. 3  The observed difference next to what the experiment can resolve** — pooled difference +0.007 KGE (95 % CI -0.018 to +0.033), against a seed noise of 0.019 and the pre-registered minimum meaningful difference of 0.010. The pooled row is descriptive only: it averages configurations with opposing signs and is therefore not a single effect.

## Discharge scenario (nitrate + discharge)

- **Fig. 1  Does the choice of loss change nitrate performance?** — Discharge scenario (nitrate + discharge), 8 random seeds per point. Dots are means over seeds, whiskers +/-1 SD, small dots are the individual seeds; the grey band is the spread of a single cell caused by the seed alone (SD = 0.023 KGE).
- **Fig. 2  Same configuration, two losses, same random seed** — each grey line joins the two losses for one identical seed (blue dot = MSE, orange dot = Euclidean). Mean difference over seeds: A +0.025, B +0.015, C -0.023.
- **Fig. 3  The observed difference next to what the experiment can resolve** — pooled difference +0.005 KGE (95 % CI -0.008 to +0.019), against a seed noise of 0.023 and the pre-registered minimum meaningful difference of 0.010. The pooled row is descriptive only: it averages configurations with opposing signs and is therefore not a single effect.

- **Fig. 4  Performance per measuring station** — NF_nit is far below the other stations: its variance is ~10x smaller than TTP_nit's, so it dominates any averaged score.
- **Fig. 5  Score during tuning vs. score on new random seeds** — Each group is shown on the objective scale it was tuned under - only the ratio within a group is meaningful. A ratio above 1 means the tuning score was optimistic; the fresh-seed bar re-trains the same configuration with the same loss the tuning used.

*Note: the y-axis of Figs. 1-3 is truncated so that the small differences are visible; the bars in Fig. 4 start at zero.*

