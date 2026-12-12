"""
Re-evaluates the top-k configs of an Optuna study with fresh seeds.

Why: the best trials of a study are optimistically biased ("winner's curse") -
they were selected as the minimum over noisy, single-seed evaluations. Retraining
the finalists with *unseen* seeds gives an unbiased estimate of their performance
and, at the same time, an estimate of the seed-to-seed noise (sigma).

Selection is diversity-aware: `--min-distance` requires a candidate to differ from
every already-selected config in at least that many hyperparameters (Hamming
distance over the categorical params). TPE concentrates its proposals around the
incumbent, so plain top-k often returns near-duplicates; the printed distance
matrix shows you which case you are in.

Usage (from the project root, venv activated):
    python reseed_finalists.py --study lstm_tuning_benchmark --dry-run
    python reseed_finalists.py --study lstm_tuning_benchmark --top-k 3 --n-seeds 3

Phase 3 of COMPARISON_PLAN.md (same config, both losses, same seeds):
    python reseed_finalists.py --study lstm_tuning_benchmark --trials 43 --loss mse      --n-seeds 3 --append
    python reseed_finalists.py --study lstm_tuning_benchmark --trials 43 --loss euclidean --n-seeds 3 --append
    python reseed_finalists.py --study lstm_tuning_benchmark --trials 12 --loss mse      --n-seeds 3 --append
    python reseed_finalists.py --study lstm_tuning_benchmark --trials 12 --loss euclidean --n-seeds 3 --append
`--append` accumulates all cells into one CSV per study, so the 2x2 grid is a single table.

Nothing in the project is modified; this script only reads the study and writes a CSV.
"""
import argparse
import csv
import os

import numpy as np
import optuna

from data_prepro import prepare_data_arrays, make_dataloaders
from evaluate_model import calculate_all_metrics
from lstm_model import create_model, set_seed, train_model
from scenario_config import get_benchmark_config, get_disch_config

SCENARIO_GETTERS = {
    "benchmark": get_benchmark_config,
    "disch": get_disch_config,
}
def _parse_args():
    parser = argparse.ArgumentParser(
        description="Retrain the top-k (or explicitly named) trials of an Optuna "
                    "study with fresh seeds, optionally under the other loss."
    )
    parser.add_argument("--study", required=True, help="Optuna study name")
    parser.add_argument("--storage", default="sqlite:///optuna_study.db")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--trials", default=None,
        help=("Comma-separated trial numbers to evaluate instead of the top-k "
              "(e.g. 43,12). Use this to run the *same* config under both losses.")
    )
    parser.add_argument(
        "--loss", choices=("auto", "mse", "euclidean"), default="auto",
        help=("Training loss. 'auto' (default) uses the study's own loss from its "
              "'euclidean' user attribute; force it to run a config under the "
              "other loss.")
    )
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument(
        "--seed-base", type=int, default=1000,
        help=("First fresh seed. Must lie outside the study's trial-seed range "
              "SEED + trial.number (default: 1000, i.e. safely above 42..N).")
    )
    parser.add_argument(
        "--min-distance", type=int, default=1,
        help=("Required Hamming distance (number of differing hyperparameters) "
              "between two selected configs. 0 = plain top-k. Ignored with --trials.")
    )
    parser.add_argument(
        "--scenario", choices=SCENARIO_GETTERS, default=None,
        help="Default: taken from the study's 'config_name' user attribute."
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out", default=None, help="CSV path (default: per study)")
    parser.add_argument("--append", action="store_true",
                        help="Append to an existing CSV instead of overwriting.")
    parser.add_argument("--dry-run", action="store_true", help="Only show the selection.")
    return parser.parse_args()


def _hamming(a, b):
    """Number of hyperparameters in which two param dicts differ."""
    return sum(1 for key in a if a[key] != b[key])


def _select(study, top_k, min_distance):
    """Greedy diversity-aware selection of the best complete trials."""
    done = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None
    ]
    if not done:
        raise SystemExit(f"Study '{study.study_name}' has no completed trials.")
    done.sort(key=lambda trial: trial.value)

    selected = []
    for trial in done:
        if len(selected) == top_k:
            break
        if all(_hamming(trial.params, other.params) >= min_distance for other in selected):
            selected.append(trial)

    if len(selected) < top_k:
        print(f"[warn] only {len(selected)} of {top_k} requested configs found "
              f"with min-distance={min_distance}")
    return selected, len(done)


def _select_explicit(study, trial_numbers):
    """Select trials by their stored number, preserving the order given."""
    wanted = []
    for token in trial_numbers.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            wanted.append(int(token))
        except ValueError:
            raise SystemExit(f"--trials expects integers, got {token!r}") from None

    by_number = {trial.number: trial for trial in study.trials}
    known = sorted(by_number)
    selected = []
    for number in wanted:
        if number not in by_number:
            raise SystemExit(
                f"Trial {number} does not exist in '{study.study_name}'. "
                f"Available: {known[0]}..{known[-1]} ({len(known)} trials)."
            )
        trial = by_number[number]
        if trial.state != optuna.trial.TrialState.COMPLETE or trial.value is None:
            raise SystemExit(
                f"Trial {number} is {trial.state.name} (no value) - cannot reuse it."
            )
        if trial not in selected:
            selected.append(trial)

    n_done = sum(
        1 for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None
    )
    return selected, n_done


def _describe(selected):
    print(f"\n{'#':>2}  {'trial':>5}  {'study value':>11}  hyperparameters")
    for i, trial in enumerate(selected, 1):
        print(f"{i:>2}  {trial.number:>5}  {trial.value:>11.5f}  {trial.params}")

    if len(selected) > 1:
        print("\nHamming distances between the selected configs:")
        print("      " + "".join(f"{j:>6}" for j in range(1, len(selected) + 1)))
        for i, a in enumerate(selected, 1):
            row = "".join(
                f"{'-' if i == j else _hamming(a.params, b.params):>6}"
                for j, b in enumerate(selected, 1)
            )
            print(f"  #{i}  {row}")
        print("  (0 = identical configs -> no independent information)")


def _fmt(values):
    """mean ± std over finite values."""
    finite = [v for v in values if np.isfinite(v)]
    if not finite:
        return "     nan"
    return f"{np.mean(finite):7.4f} ± {np.std(finite):.4f}"


def main():
    args = _parse_args()

    study = optuna.load_study(study_name=args.study, storage=args.storage)
    attrs = study.user_attrs
    scenario = args.scenario or attrs.get("config_name")
    if scenario not in SCENARIO_GETTERS:
        raise SystemExit(
            f"Cannot infer scenario (study attr config_name={scenario!r}). "
            f"Pass --scenario {{{','.join(SCENARIO_GETTERS)}}}."
        )

    study_loss = "euclidean" if bool(attrs.get("euclidean", False)) else "mse"
    loss = study_loss if args.loss == "auto" else args.loss
    euclidean = loss == "euclidean"
    seeds = [args.seed_base + i for i in range(args.n_seeds)]

    if args.trials:
        selected, n_done = _select_explicit(study, args.trials)
    else:
        selected, n_done = _select(study, args.top_k, args.min_distance)

    print(f"Study        : {study.study_name}")
    print(f"Completed    : {n_done} trials | best value (study) {study.best_value:.5f}")
    note = ""
    if loss != study_loss:
        note = f"  [forced; study itself trained with {study_loss} -> cross-cell run]"
    print(f"Scenario     : {scenario} | loss: {loss}{note}")
    print(f"Fresh seeds  : {seeds}  (disjoint from trial seeds {42}..{42 + n_done})")
    _describe(selected)

    if args.dry_run:
        print("\n[dry-run] nothing trained.")
        return

    # --- expensive: once for all configs and seeds ---
    stations, measurements, target_features, _ = SCENARIO_GETTERS[scenario]()
    n_targets = len(target_features)
    print(f"\nPreparing data ({len(target_features)} targets) ...")
    data = prepare_data_arrays(
        stations=stations, measurements=measurements, target_features=target_features
    )
    n_features = data["n_features"]

    rows = []
    for i, trial in enumerate(selected, 1):
        cfg = dict(trial.params)
        for seed in seeds:
            set_seed(seed)
            # make_dataloaders() returns *loaders*, not datasets.
            train_loader, val_loader, test_loader = make_dataloaders(
                data["x_train"], data["x_val"], data["x_test"],
                data["y_train"], data["y_val"], data["y_test"],
                data["y_train_mask"], data["y_val_mask"], data["y_test_mask"],
                seq_length=cfg["seq_length"],
                batch_size=cfg["batch_size"],
                num_workers=args.num_workers,
            )
            model, optimizer, loss_fn = create_model(
                n_features=n_features,
                n_targets=n_targets,
                nodes_lstm=cfg["nodes_lstm"],
                nodes_dense=cfg["nodes_dense"],
                dropout=cfg["dropout"],
                learning_rate=cfg["learning_rate"],
                num_layers=cfg["num_layers"],
                euclidean=euclidean,
            )
            history = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                epochs=cfg["epochs"],
                patience=5,
            )
            # test_loader already is a DataLoader - do not wrap it again.
            # train_model() restores the best-val-loss weights, so these metrics
            # describe the same checkpoint the tuning objective selected.
            # Aggregate metrics + nitrate-only aggregate (*_nit) + per-target
            # values (KGE_NF_nit, KGE_SHA_disch, ...). The per-target table is
            # what shows *which* targets gain and lose.
            metrics = calculate_all_metrics(
                model, test_loader, target_features, data["target_transformations"],
                include_nitrate_only=True,
                include_per_target=True,
            )

            row = {
                "study": study.study_name,
                "scenario": scenario,
                "loss": loss,
                "config": i,
                "trial_number": trial.number,
                "study_value": trial.value,
                "seed": seed,
                "epochs_used": len(history["train_loss"]),
                "val_loss_best": float(min(history["val_loss"])),
                "val_kge_best": float(np.nanmax(history["val_kge"])),
                **{key: float(value) for key, value in metrics.items()},
                **{f"hp_{key}": value for key, value in cfg.items()},
            }
            rows.append(row)
            print(f"  config #{i} (trial {trial.number}) seed {seed}: "
                  f"NSE={row['NSE']:.4f}  KGE={row['KGE']:.4f}  "
                  f"RMSE={row['RMSE']:.4f}  epochs={row['epochs_used']}")

    # --- summary ---
    summary_keys = [k for k in ("KGE_nit", "KGE", "NSE", "RMSE", "MSE")
                    if k in rows[0]]
    print("\n=== per config (mean ± std over fresh seeds) ===")
    for i in range(1, len(selected) + 1):
        block = [r for r in rows if r["config"] == i]
        print(f"  config #{i} (trial {block[0]['trial_number']}, "
              f"study value {block[0]['study_value']:.5f}, loss {block[0]['loss']})")
        for key in summary_keys:
            print(f"      {key:<8} {_fmt([r[key] for r in block])}")

    print("\n=== pooled over all configs x seeds ===")
    for key in summary_keys:
        print(f"  {key:<8} {_fmt([r[key] for r in rows])}")

    study_val = study.best_value
    fresh_val = np.mean([r["val_loss_best"] for r in rows])
    print(f"\n=== winner's curse check ===")
    print(f"  study best_value (single lucky seed) : {study_val:.5f}")
    print(f"  fresh-seed mean of the finalists     : {fresh_val:.5f}")
    print(f"  optimistic offset                    : {fresh_val - study_val:+.5f}")
    print(f"  seed noise sigma (val loss)          : "
          f"{np.std([r['val_loss_best'] for r in rows]):.5f}")

    out = args.out or os.path.join("models", "hp_tuning", f"reseed_{study.study_name}.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fieldnames = list(rows[0].keys())
    append = args.append and os.path.exists(out) and os.path.getsize(out) > 0
    if append:
        with open(out, newline="", encoding="utf-8") as handle:
            header = next(csv.reader(handle), None)
        if header != fieldnames:
            raise SystemExit(
                f"{out} has a different header than this run. "
                f"Delete it or use a different --out."
            )
    with open(out, "a" if append else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not append:
            writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV {'appended to' if append else 'written'}: {out}")


if __name__ == "__main__":
    main()
