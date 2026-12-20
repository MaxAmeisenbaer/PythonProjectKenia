import argparse
import csv
import json
import os
import re
import numpy as np
import torch
import pandas as pd
from datetime import datetime

from lstm_model import create_model, train_model, set_seed
from data_prepro import create_final_ds, prepare_data_arrays
from scenario_config import *
from evaluate_model import (
    calculate_all_metrics,
    save_split_boundaries,
    evaluate_and_store_full_predictions,
    NITRATE_TARGET_SUFFIX,
)


# Legacy code: not_nit_config, not_lyser_config, low_input_config
SCENARIO_GETTERS = {
    "benchmark": get_benchmark_config,
    "disch": get_disch_config,
    "not_atmos": get_not_atmos_config,
    "not_ec": get_not_ec_config,
    "not_prec": get_not_prec_config,
    "not_soil": get_not_soil_config,
    "not_temp": get_not_temp_config,
    "not_water_lvl": get_not_water_lvl_config,
    "not_water_qual": get_not_water_qual_config,
    "not_wind": get_not_wind_config,
    "test_code": get_test_code_config,
}

MODEL_CONFIG_KEYS = (
    "nodes_lstm", "nodes_dense", "dropout", "learning_rate",
    "num_layers", "batch_size", "seq_length", "epochs",
)

DEFAULT_MODEL_CONFIG = {
    "nodes_lstm": 20,
    "nodes_dense": 0,
    "dropout": 0.2,
    "learning_rate": 0.01,
    "num_layers": 3,
    "batch_size": 32,
    "seq_length": 6,
    "epochs": 70,
}


def _load_configs(path):
    """
    Loads one or more model configurations from a JSON file.

    Accepted shapes:
    - a flat mapping of hyperparameters
    - an object with a "model_config" block (e.g. a finalist entry or an
      hp_training best_config.json)
    - an object with a "best_params" block
    - a list of any of the above

    :param path: Path to the JSON file
    :return: List of dicts with keys "id", "scenario", "trial_number",
             "model_config"
    """
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)

    entries = raw if isinstance(raw, list) else [raw]
    if not entries:
        raise ValueError(f"{path}: no configuration found")

    base = os.path.splitext(os.path.basename(path))[0]
    loaded = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: entry #{index} is not a JSON object")
        params = entry.get("model_config") or entry.get("best_params") or entry
        missing = [key for key in MODEL_CONFIG_KEYS if key not in params]
        if missing:
            raise ValueError(
                f"{path}: entry #{index} is missing hyperparameter(s) {missing}"
            )

        config_id = entry.get("id") or entry.get("run_name")
        if not config_id:
            if len(entries) == 1 and not any(
                key in entry for key in ("model_config", "best_params")
            ):
                config_id = base
            elif "best_trial_number" in entry:
                config_id = f"{base}_t{entry['best_trial_number']}"
            else:
                config_id = f"{base}_{index}"

        scenario = entry.get("scenario", entry.get("config_name"))
        trial_number = entry.get("trial_number", entry.get("best_trial_number"))
        study = entry.get("study", entry.get("study_name"))
        tuned_loss = entry.get("tuned_loss")
        if tuned_loss is None and "euclidean" in entry:
            tuned_loss = "euclidean" if entry["euclidean"] else "mse"
        study_value = entry.get("study_value", entry.get("best_value"))
        loaded.append({
            "id": str(config_id),
            "scenario": scenario,
            "study": study,
            "trial_number": trial_number,
            "tuned_loss": tuned_loss,
            "study_value": study_value,
            "model_config": {key: params[key] for key in MODEL_CONFIG_KEYS},
        })
    return loaded


def _parse_args():
    """
    Function that reads arguments from console calls.
    Arguments:
    --scenario              defines the scenario to be used for training (default: benchmark)
    --nitrate-only-metrics  additionally logs nitrate-only metrics (suffix "_nit")
    --per-target-metrics    additionally logs metrics for each individual target
    --euclidean             loss-function with Euclidean distance
    --both-losses           run each config/seed with both global MSE and Euclidean loss
    --config                JSON file with finalist hyperparameters (single config or list)
    --seed                  random seed(s); several seeds repeat every config
    --outdir                base directory for per-run output folders

    :return: returns the arguments read from the console
    """
    parser = argparse.ArgumentParser(
        description="Train and evaluate an LSTM model for a given scenario"
    )
    parser.add_argument(
        "--scenario",
        choices=SCENARIO_GETTERS,
        default="benchmark",
        help="Scenario to train (default: benchmark)"
    )
    parser.add_argument(
        "--nitrate-only-metrics",
        action="store_true",
        help=(
            "Additionally log metrics computed exclusively over the nitrate "
            "targets (suffix '_nit')."
        )
    )
    parser.add_argument(
        "--per-target-metrics",
        action="store_true",
        help="Additionally log metrics for each individual target feature."
    )
    parser.add_argument(
        "--euclidean",
        action="store_true",
        help=(
            "Use the per-target Euclidean MSE aggregation "
            "(mean_t sqrt(MSE_t))^2 instead of the global MSE."
        )
    )
    parser.add_argument(
        "--both-losses",
        action="store_true",
        help=(
            "Train every config/seed twice: once with the global MSE and once "
            "with the Euclidean loss (each in its own output folder)."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "JSON file with hyperparameters: a finalist file (see configs/), "
            "a plain hyperparameter dict, or an hp_training best_config.json. "
            "May contain a single config object or a list of them."
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        nargs="+",
        default=[42],
        metavar="SEED",
        help=(
            "Random seed(s). Passing several seeds repeats each config once "
            "per seed (default: 42)."
        )
    )
    parser.add_argument(
        "--outdir",
        default=None,
        help=(
            "Base output directory. Config-driven or repeated runs write one "
            "subdirectory <config_id>__<loss>__seed<seed> per run and a summary "
            "CSV grid_<scenario>.csv to this directory (default: "
            "models/<config_name>; a plain single run keeps the old flat layout "
            "there)."
        )
    )
    return parser.parse_args()


def _save_model_metadata(model_name, params, output_path="model_log.xlsx"):
    """
    Saves metadata of a trained model to an Excel file.
    If the file exists, a new entry is appended.

    :param model_name: Name of the saved model
    :param params: Dictionary with model parameters and metrics
    :param output_path: Path to the Excel log file (default="model_log.xlsx")
    """
    metadata = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_name,
        **params
    }

    if os.path.exists(output_path):
        df = pd.read_excel(output_path)
        df = pd.concat([df, pd.DataFrame([metadata])], ignore_index=True)
    else:
        df = pd.DataFrame([metadata])

    df.to_excel(output_path, index=False)


def _generate_model_name(config_name, target_features, output_path="model_log.xlsx"):
    """
    Generates a unique model name based on the configuration and target variable.
    Numbering continues automatically if models already exist.

    :param config_name: Name of the configuration (e.g., "benchmark")
    :param target_features: List of target variables
    :param output_path: Path to the Excel log file for existing models

    :return: String with the new model name
    """
    stations = []
    features = []
    for variable in target_features:
        station, feature = variable.split("_")
        stations.append(station)
        features.append(feature)
    full_stations = ["NF", "SHA", "TTP"]
    unique_stations = sorted(list(set(stations)))
    unique_stations = [x for x in unique_stations if x in full_stations]
    if unique_stations == full_stations:
        station = "ALL"
    else:
        station = "_".join(unique_stations)
    unique_features = sorted(list(set(features)))
    target = "_".join(unique_features)


    prefix = f"LSTM_{station}_{config_name}_{target}"

    existing_numbers = []
    if os.path.exists(output_path):
        try:
            df = pd.read_excel(output_path)
            pattern = rf"^{re.escape(prefix)}_(\d+)"
            for name in df["model_name"]:
                match = re.match(pattern, str(name))
                if match:
                    existing_numbers.append(int(match.group(1)))
        except Exception as e:
            print(f"Warnung beim Lesen der Logdatei für Nummerierung: {e}")


    next_number = max(existing_numbers, default=0) + 1
    return f"{prefix}_{next_number:03d}"


def _prepare_data(config, target_features, stations, measurements, prepared_data=None):
    """
    Prepares the datasets for training, validation, and test.

    :param config: Dictionary with model configuration (batch size, sequence length, etc.)
    :param target_features: List of target variables (e.g., "SHA_Nit")
    :param stations: List of stations used
    :param measurements: List of measurements
    :param prepared_data: Optional output of prepare_data_arrays() to reuse
                          expensive preprocessing across several runs

    :return: Prepared data coming from create_final_ds (datasets and -frames for train,val,test + timestamps, transformation-info and scaler-info)
    """
    train_ds, val_ds, test_ds, train_df, test_df, val_df, x_full, full_ds, timestamps_full, target_transformations, scaler_y = create_final_ds(
        stations=stations,
        target_features=target_features,
        batch_size=config["batch_size"],
        seq_length=config["seq_length"],
        measurements=measurements,
        prepared_data=prepared_data
    )
    return train_ds, val_ds, test_ds, train_df, test_df, val_df, x_full, full_ds, timestamps_full, target_transformations, scaler_y


def _build_and_train_model(train_loader, val_loader, config, n_features: int, n_targets: int):
    """
    Creates an LSTM model and trains it.

    :param train_loader: Training DataLoader
    :param val_loader:   Validation DataLoader
    :param config:       Dictionary with model parameters
    :param n_features:   Number of input features
    :param n_targets:    Target variables of the model

    :return:             Trained model, history dictionary
    """
    model, optimizer, loss_fn = create_model(
        n_features=n_features,
        n_targets=n_targets,
        nodes_lstm=config["nodes_lstm"],
        nodes_dense=config["nodes_dense"],
        dropout=config["dropout"],
        learning_rate=config["learning_rate"],
        num_layers=config.get("num_layers", 2),
        euclidean=config.get("euclidean", False)
    )

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        epochs=config["epochs"],
        patience=5
    )
    return model, history


def run(scenario, nitrate_only_metrics: bool = False, per_target_metrics: bool = False,
        euclidean: bool = False, model_config: dict = None, seed: int = 42,
        output_dir: str = None, model_name: str = None, prepared_data: dict = None):
    """
    Runs the full model-training workflow for a specific scenario:
    - Load the scenario configuration
    - Prepare the data
    - Train the model
    - Compute the metrics
    - Save the model, log entry, and split boundaries
    - Evaluate on the full dataset

    :param scenario: Name of the scenario (see SCENARIO_GETTERS, e.g. "benchmark",
        "disch", "not_prec", "test_code")
    :param nitrate_only_metrics: Opt-in. If True, in addition to the metrics
        over all targets, the metrics are computed exclusively over the nitrate
        targets (suffix "_nit") and logged with suffix "_nit" (e.g., "MSE_nit").
        This keeps runs with additional output variables (e.g., discharge)
        comparable to nitrate-only runs.
    :param per_target_metrics: Opt-in. If True, the metrics for each individual
        target feature are also logged, named "<metric>_<target>"
        (e.g., "MSE_NF_nit", "KGE_SHA_disch").
    :param euclidean: Opt-in. If True, the MSE is computed per target, then its
        square root is taken and the mean over the targets is squared:
        (mean_t sqrt(MSE_t))^2. As a result, all targets contribute equally to
        the loss regardless of their number of observations.
    :param model_config: Optional dict overriding the default hyperparameters
        (keys in MODEL_CONFIG_KEYS). The loss is controlled by `euclidean`.
    :param seed: Random seed for this run (default: 42).
    :param output_dir: Directory for all artifacts of this run (default:
        models/<config_name>).
    :param model_name: Model name / file prefix (default: auto-generated and
        numbered via model_log.xlsx).
    :param prepared_data: Optional output of prepare_data_arrays() to reuse
        expensive preprocessing across several runs of the same scenario.

    :return: Dictionary with model name, output directory, and computed metrics
    """
    # Reproducible initialization and training order
    set_seed(seed)

    if scenario not in SCENARIO_GETTERS:
        raise ValueError(f"Unbekanntes Szenario: {scenario}")
    stations, measurements, target_features, config_name = SCENARIO_GETTERS[scenario]()

    # Request nitrate-only metrics only if nitrate targets are present
    nitrate_targets = [
        target for target in target_features
        if target.endswith(NITRATE_TARGET_SUFFIX)
    ]
    if nitrate_only_metrics and not nitrate_targets:
        raise ValueError(
            f"nitrate_only_metrics=True, aber keine Targets mit Endung "
            f"'{NITRATE_TARGET_SUFFIX}' in {target_features} gefunden."
        )

    effective_config = {**DEFAULT_MODEL_CONFIG}
    if model_config is not None:
        unknown = [key for key in model_config if key not in MODEL_CONFIG_KEYS]
        if unknown:
            raise ValueError(f"Unknown model_config key(s): {unknown}")
        effective_config.update(model_config)
    effective_config["euclidean"] = euclidean

    # Prepare data
    (train_ds, val_ds, test_ds, train_df, test_df, val_df, x_full, full_ds, timestamps_full, target_transformations, scaler_y) = _prepare_data(
        effective_config, target_features, stations, measurements,
        prepared_data=prepared_data)

    # Derive n_features from x_full
    n_features = x_full.shape[1]
    n_targets = len(target_features)

    # Build and train model
    model, history = _build_and_train_model(
        train_ds, val_ds, effective_config, n_features, n_targets)

    # Compute metrics (optionally nitrate-only and/or per individual target)
    metrics_result = calculate_all_metrics(
        model,
        test_ds,
        target_features,
        target_transformations=target_transformations,
        include_nitrate_only=nitrate_only_metrics,
        include_per_target=per_target_metrics
    )

    # Save model
    if output_dir is None:
        output_dir = os.path.join("models", config_name)
    if model_name is None:
        model_name = _generate_model_name(config_name, target_features)
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, f"{model_name}.pt")
    if os.path.exists(model_path):
        raise FileExistsError(
            f"{model_path} already exists. Use a new output directory or remove "
            f"the existing run before retraining."
        )
    torch.save(model.state_dict(), model_path)

    # Read early-stopping epochs from history
    early_stopped = len(history["train_loss"])

    # Save model metadata
    _save_model_metadata(
        model_name=model_name,
        params={
            **effective_config,
            "seed": seed,
            "early_stopped": early_stopped,
            "metrics_scope": "all+nitrate" if nitrate_only_metrics else "all",
            "nitrate_targets": ", ".join(nitrate_targets) if nitrate_only_metrics else None,
            "per_target_metrics": per_target_metrics,
            "per_target_metrics_targets": ", ".join(target_features) if per_target_metrics else None,
            **metrics_result
        }
    )

    # Save the split time windows
    split_save = os.path.join(output_dir, f"{model_name}_split_boundaries.csv")
    save_split_boundaries(train_df, val_df, test_df, save_path=split_save)

    # Evaluation and prediction on the full dataset
    if full_ds is not None and timestamps_full is not None and x_full is not None and scaler_y is not None:
        evaluate_and_store_full_predictions(
            model=model,
            full_ds=full_ds,
            output_dir=output_dir,
            x_full=x_full,
            scaler_y=scaler_y,
            target_features=target_features,
            target_transformations=target_transformations
        )

    return {
        "model_name": model_name,
        "output_dir": output_dir,
        "metrics": metrics_result,
        "epochs_used": early_stopped,
        "val_loss_best": float(min(history["val_loss"])),
        "val_kge_best": float(np.nanmax(history["val_kge"])),
    }


def main():
    """
    CLI entry point. Supports both the legacy single run and running a list of
    concluded finalist configurations (see configs/) across seeds and losses.
    """
    args = _parse_args()

    euclidean_flags = [False, True] if args.both_losses else [args.euclidean]
    if args.config:
        configs = _load_configs(args.config)
    else:
        configs = [{
            "id": None,
            "scenario": None,
            "study": None,
            "trial_number": None,
            "tuned_loss": None,
            "study_value": None,
            "model_config": None,
        }]

    for cfg in configs:
        cfg_scenario = cfg.get("scenario")
        if cfg_scenario and cfg_scenario != args.scenario:
            raise SystemExit(
                f"Config '{cfg['id']}' is for scenario '{cfg_scenario}', "
                f"not '{args.scenario}'."
            )

    _, _, _, config_name = SCENARIO_GETTERS[args.scenario]()
    n_runs = len(configs) * len(args.seed) * len(euclidean_flags)

    prepared_data = None
    if n_runs > 1:
        stations, measurements, target_features, _ = SCENARIO_GETTERS[args.scenario]()
        print(f"Preparing data once for {n_runs} run(s) ...", flush=True)
        prepared_data = prepare_data_arrays(
            stations=stations,
            measurements=measurements,
            target_features=target_features,
        )

    base_outdir = args.outdir or os.path.join("models", config_name)
    os.makedirs(base_outdir, exist_ok=True)
    csv_path = os.path.join(base_outdir, f"grid_{args.scenario}.csv")
    append_csv = (
        args.config is None
        and n_runs == 1
        and args.outdir is None
        and os.path.exists(csv_path)
        and os.path.getsize(csv_path) > 0
    )
    csv_file = None
    csv_writer = None

    started = datetime.now()
    results = []
    try:
        for config_index, cfg in enumerate(configs, start=1):
            for seed in args.seed:
                for euclidean in euclidean_flags:
                    loss_name = "euclidean" if euclidean else "mse"
                    use_run_subdir = (
                        cfg["model_config"] is not None
                        or n_runs > 1
                        or args.outdir is not None
                    )
                    if use_run_subdir:
                        run_name = f"{cfg['id'] or 'default'}__{loss_name}__seed{seed}"
                        output_dir = os.path.join(base_outdir, run_name)
                    else:
                        # Legacy flat layout: models/<config_name>/ with auto name
                        run_name = None
                        output_dir = os.path.join("models", config_name)

                    label = run_name or args.scenario
                    print(
                        f"\n=== run {len(results) + 1}/{n_runs}: {label} "
                        f"(loss={loss_name}, seed={seed}) ===",
                        flush=True,
                    )
                    result = run(
                        scenario=args.scenario,
                        nitrate_only_metrics=args.nitrate_only_metrics,
                        per_target_metrics=args.per_target_metrics,
                        euclidean=euclidean,
                        model_config=cfg["model_config"],
                        seed=seed,
                        output_dir=output_dir,
                        model_name=run_name,
                        prepared_data=prepared_data,
                    )
                    metrics = result["metrics"]
                    kge = metrics.get("KGE", float("nan"))
                    kge_nit = metrics.get("KGE_nit")
                    summary = f"  -> {result['output_dir']} | KGE={kge:.4f}"
                    if kge_nit is not None:
                        summary += f"  KGE_nit={kge_nit:.4f}"
                    print(summary, flush=True)

                    study = cfg["study"]
                    if not study:
                        suffix = "_euclidean" if cfg["tuned_loss"] == "euclidean" else ""
                        study = f"lstm_tuning_{args.scenario}{suffix}"
                    effective_hp = {
                        **DEFAULT_MODEL_CONFIG,
                        **(cfg["model_config"] or {}),
                    }
                    row = {
                        "study": study,
                        "scenario": args.scenario,
                        "loss": loss_name,
                        "config": config_index,
                        "trial_number": cfg["trial_number"],
                        "study_value": cfg["study_value"],
                        "seed": seed,
                        "epochs_used": result["epochs_used"],
                        "val_loss_best": result["val_loss_best"],
                        "val_kge_best": result["val_kge_best"],
                        **metrics,
                        **{f"hp_{key}": effective_hp[key] for key in MODEL_CONFIG_KEYS},
                        "config_id": cfg["id"] or "default",
                        "model_name": result["model_name"],
                        "output_dir": result["output_dir"],
                    }
                    if csv_writer is None:
                        fieldnames = list(row.keys())
                        if append_csv:
                            with open(csv_path, newline="", encoding="utf-8") as handle:
                                header = next(csv.reader(handle), None)
                            if header != fieldnames:
                                raise SystemExit(
                                    f"{csv_path} has a different header than this "
                                    f"run. Remove it or use a different --outdir."
                                )
                            csv_file = open(csv_path, "a", newline="", encoding="utf-8")
                            csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                        else:
                            csv_file = open(csv_path, "w", newline="", encoding="utf-8")
                            csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                            csv_writer.writeheader()
                    csv_writer.writerow(row)
                    csv_file.flush()
                    results.append(result)
    finally:
        if csv_file is not None:
            csv_file.close()

    print(f"\nResults CSV written to: {csv_path}", flush=True)
    print(
        f"Finished {len(results)} run(s) in {datetime.now() - started}.",
        flush=True,
    )
    return results


if __name__ == "__main__":
    main()