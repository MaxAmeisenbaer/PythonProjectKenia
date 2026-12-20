import os
import numpy as np
import pandas as pd
import matplotlib
# Headless-safe: on the VM (no display) savefig must not need a GUI backend.
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

#TODO: This script needs a full overhaul, as it is not up to date!
def _load_split_boundaries(model_path, split_info):
    """
    Loads the start and end timestamps of the splits from a CSV file.

    :param model_path: [MISPARAM]
    :param split_info: Filename of the CSV file with columns "set", "start", "end"
    :return: dict with 'train', 'val', 'test' each as (start, end) timestamp tuple
    """
    df = pd.read_csv(os.path.join(model_path, split_info))
    boundaries = {}
    for split in ["train", "val", "test"]:
        row = df[df["set"] == split].iloc[0]
        start = pd.to_datetime(row["start"])
        end = pd.to_datetime(row["end"])
        boundaries[split] = (start, end)
    return boundaries



def _load_predictions(model_folder):
    """
    Loads the model and the consolidated prediction and time series files from the model folder. [MISDESC]

    :param model_folder: Path to the model folder (e.g., 'models/benchmark')
    :return: predictions_full, y_true_full, timestamps_full
    """
    predictions = np.load(os.path.join(model_folder, "predictions_full.npy"))
    y_true = np.load(os.path.join(model_folder, "y_true_full.npy"))
    timestamps = np.load(os.path.join(model_folder, "dates_full.npy"), allow_pickle=True)

    # Convert bytes to strings if necessary
    timestamps_str = [ts.decode('utf-8') if isinstance(ts, bytes) else ts for ts in timestamps]
    timestamps = pd.to_datetime(timestamps_str)

    return predictions, y_true, timestamps



def _plot_predictions_full_timeline(model_folder, output_path, szenario, boundaries):
    """
    Creates a time series plot for measurements and predictions over the entire period.
    The split boundaries (validation/test) are marked as vertical lines.

    :param model_folder: Path to the model folder
    :param output_path: Path to the output directory
    :param szenario: Name of the scenario (e.g., "benchmark")
    :param boundaries: Dictionary with split boundaries (train/val/test)
    """
    y_pred, y_true, full_timestamps = _load_predictions(model_folder)

    if len(full_timestamps) != len(y_pred):
        raise ValueError(f"Längen passen nicht: {len(full_timestamps)} vs. {len(y_pred)}")

    # Load split boundaries from CSV
    val_start, _ = boundaries["val"]
    test_start, _ = boundaries["test"]

    fig, ax = plt.subplots(figsize=(15, 4))
    ax.plot(full_timestamps, y_true, label='Messwert', color="black", linewidth=1.2)
    ax.plot(full_timestamps, y_pred, label='Vorhersage', color="red", linewidth=1.2, linestyle='--')

    # Vertical lines at exact timestamps
    if full_timestamps.min() < val_start < full_timestamps.max():
        ax.axvline(val_start, color='green', linestyle='--', linewidth=1.5)
    if full_timestamps.min() < test_start < full_timestamps.max():
        ax.axvline(test_start, color='blue', linestyle='--', linewidth=1.5)

    ax.set_title(szenario, fontsize = 18)
    ax.set_xlabel("Zeit", fontsize = 14)
    ax.set_ylabel("Nitrat [mg/L]", fontsize = 14)
    ax.legend(fontsize = 10)
    plt.tight_layout()

    os.makedirs(output_path, exist_ok=True)
    fig.savefig(os.path.join(output_path, f"{szenario}_zeitreihe.png"))
    plt.close(fig)

def _plot_predictions_test_timeline(model_folder, output_path, szenario, boundaries):
    """
    Creates a time series plot for measurements and predictions over the test data period

    :param model_folder: Path to the model folder
    :param output_path: Path to the output directory
    :param szenario: Name of the scenario (e.g., "benchmark")
    :param boundaries: [MISPARAM]
    """
    y_pred, y_true, full_timestamps = _load_predictions(model_folder)

    if len(full_timestamps) != len(y_pred):
        raise ValueError(f"Längen passen nicht: {len(full_timestamps)} vs. {len(y_pred)}")

    # Get start timestamp from boundaries and determine start index from it
    test_start_time = pd.to_datetime(boundaries["test"][0])
    start_index = np.searchsorted(full_timestamps, test_start_time)

    # Synchronously slice all arrays
    y_pred = y_pred[start_index:]
    y_true = y_true[start_index:]
    full_timestamps = full_timestamps[start_index:]

    fig, ax = plt.subplots(figsize=(16, 6.5))
    ax.plot(full_timestamps, y_true, label='Measurement', color="black", linewidth=1.2)
    ax.plot(full_timestamps, y_pred, label='Prediction', color="red", linewidth=1.2, linestyle='--')

    ax.set_title(szenario, fontsize = 28)
    ax.set_xlabel("Time", fontsize = 24)
    ax.set_ylabel("nitrate [mg L⁻¹]", fontsize = 24)
    ax.legend(fontsize = 20)
    plt.tight_layout()

    os.makedirs(output_path, exist_ok=True)
    fig.savefig(os.path.join(output_path, f"{szenario}_zeitreihe.svg"), format = "svg", bbox_inches='tight')
    plt.close(fig)



def _plot_scatter(model_folder, output_folder, szenario):
    """
    Creates a scatter plot (measured vs. predicted) for a model.

    :param model_folder: Path to the model folder
    :param output_folder: Path to the output directory
    :param szenario: Name of the scenario (e.g., "benchmark")
    """
    predictions, y_true, _ = _load_predictions(model_folder)

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, predictions, color="dodgerblue", edgecolor='k', alpha=0.75)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'k--', lw=2)

    plt.xlabel("Gemessen (mg/l)", fontsize=14)
    plt.ylabel("Vorhergesagt (mg/l)", fontsize=14)
    plt.title(szenario, fontsize=20)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True)
    plt.axis("equal")
    plt.tight_layout()

    os.makedirs(output_folder, exist_ok=True)

    output_path = os.path.join(output_folder, f"{szenario}_scatter.png")
    plt.savefig(output_path, dpi=300)
    plt.close()


def _combine_scatter_plots(image_names, input_folder, output_path, dpi=300):
    """
    Combines multiple scatter plots into a 2x2 grid image,
    without additional labels (for a compact presentation).

    :param image_names: List of image filenames of the scatter plots
    :param input_folder: Path to the folder with the scatter plot images
    :param output_path: Path for the combined output image
    :param dpi: Resolution of the output image (default=300)
    """
    # Target size in cm → conversion to inches
    target_width_cm = 16
    target_height_cm = 10
    cm_to_inch = 1 / 2.54
    fig_width_in = target_width_cm * cm_to_inch
    fig_height_in = target_height_cm * cm_to_inch

    fig, axes = plt.subplots(2, 2, figsize=(fig_width_in, fig_height_in), dpi=dpi)

    for ax, img_name in zip(axes.flat, image_names):
        img_path = os.path.join(input_folder, img_name)
        img = mpimg.imread(img_path)
        ax.imshow(img)
        ax.axis('off')

    plt.subplots_adjust(wspace=0.02, hspace=0.02)
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"Kombinierte Scattergrafik gespeichert unter: {output_path}")



def _plot_models_bachelor(szenarien, base_model_dir, output_zeitreihe_dir, output_scatter_dir):
    """
    Performs the creation of time series and scatter plots for all specified scenarios.

    :param szenarien: List of scenarios (e.g., ["benchmark", "low_input", ...])
    :param base_model_dir: Base folder where the models are stored
    :param output_zeitreihe_dir: Target folder for time series plots
    :param output_scatter_dir: Target folder for scatter plots
    """
    for szenario in szenarien:
        model_path = os.path.join(base_model_dir, szenario)
        if szenario == "benchmark":
            split_info = "LSTM_SHA_benchmark_nit_001_split_boundaries.csv"
        elif szenario == "low_input":
            split_info = "LSTM_SHA_low_input_nit_001_split_boundaries.csv"
        elif szenario == "not_lyser":
            split_info = "LSTM_SHA_not_lyser_nit_001_split_boundaries.csv"
        elif szenario == "not_nit":
            split_info = "LSTM_SHA_not_nit_nit_001_split_boundaries.csv"
        else:
            raise ValueError(f"Unbekannter Modellordner: {szenario}")

        boundaries = _load_split_boundaries(model_path, split_info)
        _plot_predictions_full_timeline(model_path,output_zeitreihe_dir, szenario, boundaries)
        _plot_scatter(model_path, output_scatter_dir, szenario)


def _plot_models_data_type_exclusion(szenarien, base_model_dir, output_zeitreihe_dir):
    """
    Performs the creation of time series plots for all specified scenarios.

    :param szenarien: List of scenarios (e.g., ["benchmark", "low_input", ...])
    :param base_model_dir: Base folder where the models are stored
    :param output_zeitreihe_dir: Target folder for time series plots
    """
    for szenario in szenarien:
        model_path = os.path.join(base_model_dir, szenario)
        if szenario == "benchmark":
            split_info = "LSTM_SHA_benchmark_nit_001_split_boundaries.csv"
        elif szenario == "not_prec":
            split_info = "LSTM_SHA_not_prec_nit_001_split_boundaries.csv"
        elif szenario == "not_soil":
            split_info = "LSTM_SHA_not_soil_nit_001_split_boundaries.csv"
        elif szenario == "not_water_qual":
            split_info = "LSTM_SHA_not_water_qual_nit_001_split_boundaries.csv"
        elif szenario == "not_water_lvl":
            split_info = "LSTM_SHA_not_water_lvl_nit_001_split_boundaries.csv"
        elif szenario == "not_temp":
            split_info = "LSTM_SHA_not_temp_nit_001_split_boundaries.csv"
        elif szenario == "not_wind":
            split_info = "LSTM_SHA_not_wind_nit_001_split_boundaries.csv"
        elif szenario == "not_ec":
            split_info = "LSTM_SHA_not_ec_nit_001_split_boundaries.csv"
        elif szenario == "not_atmos":
            split_info = "LSTM_SHA_not_atmos_nit_001_split_boundaries.csv"
        else:
            raise ValueError(f"Unbekannter Modellordner: {szenario}")

        boundaries = _load_split_boundaries(model_path, split_info)
        _plot_predictions_test_timeline(model_path, output_zeitreihe_dir, szenario, boundaries)


def main():
    """
    Main function: creates time series and scatter plots for all scenarios [MISDESC]
    and combines the scatter plots into a 2x2 overall image.
    """
    szenarien = ["benchmark", "low_input", "not_lyser", "not_nit","not_prec","not_soil", "not_water_qual",
                 "not_water_lvl","not_temp", "not_wind", "not_ec", "not_atmos"]
    base_model_dir = "models"
    output_zeitreihe_dir = "figures/zeitreihe"
    output_scatter_dir = "figures/scatter"


    _plot_models_bachelor(szenarien, base_model_dir, output_zeitreihe_dir, output_scatter_dir)

    image_list = [
        "benchmark_scatter.png",
        "not_nit_scatter.png",
        "not_lyser_scatter.png",
        "low_input_scatter.png"
    ]

    _combine_scatter_plots(
        image_names=image_list,
        input_folder="figures/scatter",
        output_path="figures/combined_scatter_2x2.png"
    )


#if __name__ == "__main__":
#    main()


def test_single_model():
    """
    Test function: runs plot creation only for the benchmark scenario.
    """
    szenarien = ["benchmark"]
    base_model_dir = "models"
    output_zeitreihe_dir = "figures/zeitreihe"
    output_scatter_dir = "figures/scatter"


    _plot_models_bachelor(szenarien, base_model_dir, output_zeitreihe_dir, output_scatter_dir)


#if __name__ == "__main__":
#    test_single_model()

def data_type_exclusion_graphs():
    """
    Plot creation for all scenarios of the not_x scenarios (only the test time period) (only time series)
    """
    szenarien = ["benchmark", "not_prec","not_soil", "not_water_qual",
                 "not_water_lvl","not_temp", "not_wind", "not_ec", "not_atmos"]
    base_model_dir = "models"
    output_zeitreihe_dir = "figures/zeitreihe"

    _plot_models_data_type_exclusion(szenarien, base_model_dir, output_zeitreihe_dir)


# ---------------------------------------------------------------------------
# Phase 3 grid figures  (added 2026-12-12)
#
# These figures are built from the grid CSVs only (no prediction arrays), so the
# same code runs locally and on the VM:
#
#     python create_figures.py --grid                       # find the CSVs itself
#     python create_figures.py --grid --input-dir results    # after pull_results.sh
#     python create_figures.py --grid --input-dir models/hp_tuning   # on the VM
#     python create_figures.py --grid --lang de              # German labels
#
# Everything is written to ./figures/ (PNG for slides, SVG for the thesis) plus
# figures/captions.md with ready-to-use caption text.
#
# The figures are aimed at readers who do not know the pipeline:
#   fig1  the comparison itself (two losses, same configurations, same seeds)
#   fig2  the same data paired per random seed (this is the honest version)
#   fig3  the observed difference next to what the experiment can resolve
#   fig4  per measuring station - shows that one station dominates the average
#   fig5  tuning score vs. score on new random seeds (the "winner's curse")
# ---------------------------------------------------------------------------

GRID_FILES = {"benchmark": "grid_benchmark.csv", "disch": "grid_disch.csv"}
# Search order: repo-local results/, the VM layout (~/models/hp_tuning), cwd.
GRID_SEARCH_DIRS = (
    "results",
    os.path.join("models", "hp_tuning"),
    os.path.expanduser("~/results"),
    os.path.expanduser("~/models/hp_tuning"),
    ".",
)

COLOUR = {"mse": "#1c3f6e", "euclidean": "#c8651b"}
LIGHT = {"mse": "#8ea9c9", "euclidean": "#e9b184"}
BAND_COLOUR = "#8c8c8c"
TEXT_COLOUR = "#2b2b2b"

LABELS = {
    "en": {
        "sc_benchmark": "Benchmark (nitrate only)",
        "sc_disch": "Discharge scenario (nitrate + discharge)",
        "metric": "KGE (nitrate)",
        "kge_axis": "KGE  -  1 = perfect, 0 = as good as the mean",
        "loss_mse": "global MSE loss",
        "loss_euclidean": "per-target Euclidean loss",
        "tuned": "tuned with {loss}",
        "seeds": "n = {n} random seeds",
        "whiskers": "dots = mean, whiskers = +/-1 SD over seeds",
        "noise": "seed-to-seed spread (+/-1 SD)",
        "fig1_title": "Fig. 1  Does the choice of loss change nitrate performance?",
        "fig1_sub": "Identical configurations, identical data - only the loss differs",
        "fig2_title": "Fig. 2  Same configuration, two losses, same random seed",
        "fig2_sub": "Each grey line is one seed run once with each loss; "
                    "the number is the mean difference (Euclidean - MSE)",
        "fig2_x": "configuration",
        "fig2_seed": "one random seed (both losses)",
        "fig3_title": "Fig. 3  The observed difference next to what the experiment can resolve",
        "fig3_y": "KGE difference  (Euclidean - MSE)",
        "fig3_conf": "single configuration (mean +/- 95 % CI)",
        "fig3_pool": "pooled (descriptive only)",
        "fig3_zero": "no difference",
        "fig3_mmd": "minimum difference we agreed to care about (0.01)",
        "fig3_sigma": "seed noise (+/-1 SD)",
        "fig3_yaxis": "configuration (tuned with)",
        "fig4_title": "Fig. 4  Performance per measuring station",
        "fig4_sub_nit": "nitrate stations",
        "fig4_sub_disch": "discharge stations",
        "fig4_note": "NF_nit is far below the other stations: its variance is ~10x smaller "
                     "than TTP_nit's, so it dominates any averaged score.",
        "metric_disch": "KGE (discharge)",
        "fig5_title": "Fig. 5  Score during tuning vs. score on new random seeds",
        "fig5_y": "validation loss of the tuning objective (lower = better)",
        "fig5_tuned": "best value seen while tuning (one seed)",
        "fig5_fresh": "mean over the fresh seeds",
        "fig5_ratio": "×{ratio:.2f}",
        "fig5_sub": "Each group is shown on the objective scale it was tuned under - "
                    "only the ratio within a group is meaningful.",
        "cap_fig1": "{scen}, {n} random seeds per point. Dots are means over seeds, "
                    "whiskers +/-1 SD, small dots are the individual seeds; the grey "
                    "band is the spread of a single cell caused by the seed alone "
                    "(SD = {sigma:.3f} KGE).",
        "cap_fig2": "each grey line joins the two losses for one identical seed "
                    "(blue dot = MSE, orange dot = Euclidean). Mean difference over "
                    "seeds: {diffs}.",
        "cap_fig3": "pooled difference {mean:+.3f} KGE (95 % CI {lo:+.3f} to "
                    "{hi:+.3f}), against a seed noise of {sigma:.3f} and the "
                    "pre-registered minimum meaningful difference of {mmd:.3f}. "
                    "The pooled row is descriptive only: it averages configurations "
                    "with opposing signs and is therefore not a single effect.",
        "cap_fig5": "A ratio above 1 means the tuning score was optimistic; the "
                    "fresh-seed bar re-trains the same configuration with the same "
                    "loss the tuning used.",
        "caption_file": "Figure captions",
        "caption_letters": "Letters A, B, C label the tuned configurations; the loss in "
                           "brackets is the one used during hyperparameter tuning. Each "
                           "configuration is then trained again with **both** losses on "
                           "identical data and identical random seeds.",
        "axis_note": "Note: the y-axis of Figs. 1-3 is truncated so that the small "
                     "differences are visible; the bars in Fig. 4 start at zero.",
    },
    "de": {
        "sc_benchmark": "Benchmark (nur Nitrat)",
        "sc_disch": "Abfluss-Szenario (Nitrat + Abfluss)",
        "metric": "KGE (Nitrat)",
        "kge_axis": "KGE  -  1 = perfekt, 0 = so gut wie der Mittelwert",
        "loss_mse": "globaler MSE-Loss",
        "loss_euclidean": "Euclidean-Loss pro Zielgröße",
        "tuned": "optimiert mit {loss}",
        "seeds": "n = {n} zufällige Startwerte",
        "whiskers": "Punkte = Mittelwert, Balken = +/-1 Standardabweichung",
        "noise": "Streuung durch Startwerte (+/-1 SD)",
        "fig1_title": "Abb. 1  Ändert die Loss-Funktion die Nitrat-Güte?",
        "fig1_sub": "Gleiche Konfigurationen, gleiche Daten - nur der Loss unterscheidet sich",
        "fig2_title": "Abb. 2  Gleiche Konfiguration, zwei Losses, gleicher Startwert",
        "fig2_sub": "Jede graue Linie ist ein Startwert, einmal mit jedem Loss; "
                    "die Zahl ist die mittlere Differenz (Euclidean - MSE)",
        "fig2_x": "Konfiguration",
        "fig2_seed": "ein Startwert (beide Losses)",
        "fig3_title": "Abb. 3  Beobachteter Unterschied vs. Auflösungsvermögen des Experiments",
        "fig3_y": "KGE-Differenz  (Euclidean - MSE)",
        "fig3_conf": "einzelne Konfiguration (Mittelwert +/- 95 % KI)",
        "fig3_pool": "gepoolt (nur deskriptiv)",
        "fig3_zero": "kein Unterschied",
        "fig3_mmd": "kleinster relevanter Unterschied (0,01)",
        "fig3_sigma": "Streuung durch Startwerte (+/-1 SD)",
        "fig3_yaxis": "Konfiguration (optimiert mit)",
        "fig4_title": "Abb. 4  Güte pro Messstation",
        "fig4_sub_nit": "Nitrat-Stationen",
        "fig4_sub_disch": "Abfluss-Stationen",
        "fig4_note": "NF_nit liegt deutlich unter den anderen Stationen: seine Varianz ist "
                     "~10x kleiner als die von TTP_nit und dominiert damit jeden Mittelwert.",
        "metric_disch": "KGE (Abfluss)",
        "fig5_title": "Abb. 5  Wert beim Tuning vs. Wert mit neuen Startwerten",
        "fig5_y": "Validierungs-Loss des Tuning-Ziels (kleiner = besser)",
        "fig5_tuned": "bester Wert beim Tuning (ein Startwert)",
        "fig5_fresh": "Mittelwert über die neuen Startwerte",
        "fig5_ratio": "×{ratio:.2f}",
        "fig5_sub": "Jede Gruppe ist auf der Zielskala dargestellt, unter der sie "
                    "optimiert wurde - nur das Verhältnis innerhalb einer Gruppe ist "
                    "aussagekräftig.",
        "cap_fig1": "{scen}, {n} zufällige Startwerte pro Punkt. Punkte = Mittelwerte "
                    "über die Startwerte, Balken = +/-1 SD, kleine Punkte = einzelne "
                    "Startwerte; das graue Band ist die Streuung einer Zelle allein "
                    "durch den Startwert (SD = {sigma:.3f} KGE).",
        "cap_fig2": "jede graue Linie verbindet die beiden Losses für einen identischen "
                    "Startwert (blauer Punkt = MSE, oranger Punkt = Euclidean). Mittlere "
                    "Differenz über die Startwerte: {diffs}.",
        "cap_fig3": "gepoolte Differenz {mean:+.3f} KGE (95 %-KI {lo:+.3f} bis "
                    "{hi:+.3f}), gegenüber einer Streuung durch Startwerte von "
                    "{sigma:.3f} und der vorab festgelegten kleinsten relevanten "
                    "Differenz von {mmd:.3f}. Die gepoolte Zeile ist nur deskriptiv: "
                    "Sie mittelt Konfigurationen mit gegenläufigen Vorzeichen und ist "
                    "daher kein einzelner Effekt.",
        "cap_fig5": "Ein Verhältnis über 1 bedeutet, dass der Tuning-Wert optimistisch "
                    "war; der Balken der neuen Startwerte trainiert dieselbe Konfiguration "
                    "mit demselben Loss wie beim Tuning.",
        "caption_file": "Abbildungsunterschriften",
        "caption_letters": "Die Buchstaben A, B, C bezeichnen die optimierten "
                           "Konfigurationen; der Loss in Klammern ist der, mit dem "
                           "optimiert wurde. Jede Konfiguration wird danach mit "
                           "**beiden** Losses auf identischen Daten und identischen "
                           "Startwerten erneut trainiert.",
        "axis_note": "Hinweis: Die y-Achse von Abb. 1-3 ist beschnitten, damit die "
                     "kleinen Unterschiede sichtbar sind; die Balken in Abb. 4 "
                     "beginnen bei null.",
    },
}

LOSS_NAME = {"mse": "MSE", "euclidean": "Euclidean"}


def _labels(lang):
    return LABELS.get(lang, LABELS["en"])


def _find_grid_csv(name, input_dir=None):
    """Find a grid CSV in results/, models/hp_tuning/, ~ or the project root."""
    candidates = []
    if input_dir:
        candidates.append(os.path.join(os.path.expanduser(input_dir), name))
    for d in GRID_SEARCH_DIRS:
        candidates.append(os.path.join(d, name))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _load_grids(input_dir=None, scenarios=None):
    """Load the grid CSVs and label the cells (A/B/C for readability)."""
    grids, letters = {}, {}
    for scenario in (scenarios or GRID_FILES):
        path = _find_grid_csv(GRID_FILES[scenario], input_dir)
        if path is None:
            looked = ([str(input_dir)] if input_dir else []) + list(GRID_SEARCH_DIRS)
            print(f"  ! {GRID_FILES[scenario]} not found - looked in: "
                  f"{', '.join(looked)}")
            continue
        df = _label_cells(pd.read_csv(path))
        order = sorted(df["cell"].unique(), key=lambda c: (c.startswith("C_EUC"), c))
        mapping = {c: "ABCDEFG"[i] for i, c in enumerate(order)}
        df["letter"] = df["cell"].map(mapping)
        grids[scenario], letters[scenario] = df, mapping
        print(f"  {scenario:<10} <- {path}  ({len(df)} rows, "
              f"{df['seed'].nunique()} seeds, {len(mapping)} configs)")
    return grids, letters


def _metric(df):
    return "KGE_nit" if "KGE_nit" in df.columns else "KGE"


# --- small local statistics helpers ----------------------------------------- #
# Deliberately self-contained: the figure script must run on the VM as a single
# file, without analyze_grid.py next to it.
T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
    14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
    20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _label_cells(df):
    """Add 'cell' (config + trial) and 'tuned' (loss used for tuning)."""
    out = df.copy()
    out["tuned"] = np.where(out["study"].astype(str).str.endswith("_euclidean"),
                            "euclidean", "mse")
    out["cell"] = np.where(out["tuned"] == "euclidean", "C_EUC", "C_MSE")
    out["cell"] = out["cell"] + " (t" + out["trial_number"].astype(str) + ")"
    return out


def _pooled_sigma(df, metric):
    """Pooled within-cell seed SD (degrees-of-freedom weighted)."""
    ss, dfree = 0.0, 0
    for _, g in df.groupby(["study", "trial_number", "loss"], sort=False):
        v = g[metric].dropna().to_numpy(dtype=float)
        if len(v) > 1:
            ss += float(np.sum((v - v.mean()) ** 2))
            dfree += len(v) - 1
    return float(np.sqrt(ss / dfree)) if dfree else float("nan")


def _paired_diffs(df, metric):
    """Wide (cell, seed) series of EUC - MSE for identical seeds."""
    wide = df.pivot_table(index=["cell", "seed"], columns="loss", values=metric)
    if not {"mse", "euclidean"} <= set(wide.columns):
        return None
    return wide["euclidean"] - wide["mse"]


def _describe(x):
    """Mean and 95 % CI (t-based) of a small sample."""
    d = np.asarray(x, dtype=float)
    d = d[~np.isnan(d)]
    row = dict(n=len(d), mean=float("nan"), ci_lo=float("nan"), ci_hi=float("nan"))
    if len(d) == 0:
        return row
    mean = float(d.mean())
    half = (T975.get(len(d) - 1, 1.96) * float(d.std(ddof=1)) / np.sqrt(len(d))
            if len(d) > 1 else float("nan"))
    row.update(mean=mean, ci_lo=mean - half, ci_hi=mean + half)
    return row


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e2e2e2", lw=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_COLOUR, labelsize=10)


def _save(fig, outdir, stem):
    os.makedirs(outdir, exist_ok=True)
    png = os.path.join(outdir, stem + ".png")
    svg = os.path.join(outdir, stem + ".svg")
    fig.savefig(png, dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {png}")


def _scenario_title(key, L):
    return L["sc_" + key]


def _cell_stats(df, metric):
    """mean/sd/count per (letter, loss), plus the raw seed values."""
    out = {}
    for letter in sorted(df["letter"].unique()):
        for loss in ("mse", "euclidean"):
            v = df[(df["letter"] == letter) & (df["loss"] == loss)][metric]
            out[(letter, loss)] = v.dropna().to_numpy()
    return out


# --------------------------------------------------------------------------- #
# fig 1: the comparison itself
# --------------------------------------------------------------------------- #
def _fig_cell_comparison(grids, letters, outdir, L):
    from matplotlib.lines import Line2D

    n_pan = len(grids)
    fig, axes = plt.subplots(1, n_pan, figsize=(5.6 * n_pan, 5.2), squeeze=False,
                             sharey=True)
    rng = np.random.default_rng(0)

    # one common y-range, otherwise the two panels invite wrong comparisons
    lo = min(float(df[_metric(df)].min()) for df in grids.values()) - 0.05
    hi = max(float(df[_metric(df)].max()) for df in grids.values()) + 0.05

    for ax, (scenario, df) in zip(axes[0], grids.items()):
        metric = _metric(df)
        stats = _cell_stats(df, metric)
        letters_here = sorted(df["letter"].unique())
        xs = np.arange(len(letters_here))

        sigma = _pooled_sigma(df, metric)
        grand = float(df[metric].mean())
        ax.axhspan(grand - sigma, grand + sigma, color=BAND_COLOUR, alpha=0.22,
                   lw=0, zorder=0)

        for loss, off in (("mse", -0.11), ("euclidean", 0.11)):
            means = [stats[(l, loss)].mean() for l in letters_here]
            sds = [stats[(l, loss)].std(ddof=1) if len(stats[(l, loss)]) > 1 else 0.0
                   for l in letters_here]
            ax.errorbar(xs + off, means, yerr=sds, fmt="o", ms=10, lw=1.7,
                        capsize=5, color=COLOUR[loss], label=L["loss_" + loss],
                        zorder=4)
            for x0, l in zip(xs + off, letters_here):
                v = stats[(l, loss)]
                ax.scatter(x0 + rng.uniform(-0.035, 0.035, len(v)), v, s=26,
                           color=COLOUR[loss], alpha=0.6, lw=0, zorder=3)

        ax.set_xticks(xs)
        ax.set_xticklabels([f"{l}\n({LOSS_NAME[_tuned_of(df, l)]})"
                            for l in letters_here], fontsize=9)
        ax.set_ylabel(L["kge_axis"], fontsize=10)
        ax.set_title(f"{_scenario_title(scenario, L)}\n{L['seeds'].format(n=df['seed'].nunique())}",
                     fontsize=11)
        ax.set_ylim(lo, hi)
        _style(ax)

    handles, names = axes[0][0].get_legend_handles_labels()
    band = Line2D([], [], color=BAND_COLOUR, lw=9, alpha=0.35, label=L["noise"])
    fig.legend(handles + [band], names + [band.get_label()], loc="lower center",
               ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"{L['fig1_title']}\n{L['fig1_sub']}", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    _save(fig, outdir, "fig1_loss_comparison")


def _tuned_of(df, letter):
    return df.loc[df["letter"] == letter, "tuned"].iloc[0]


# --------------------------------------------------------------------------- #
# fig 2: paired per seed
# --------------------------------------------------------------------------- #
def _fig_paired(grids, letters, outdir, L):
    n_pan = len(grids)
    fig, axes = plt.subplots(1, n_pan, figsize=(5.6 * n_pan, 5.2), squeeze=False,
                             sharey=True)
    rng = np.random.default_rng(1)

    for ax, (scenario, df) in zip(axes[0], grids.items()):
        metric = _metric(df)
        letters_here = sorted(df["letter"].unique())
        xs = np.arange(len(letters_here))

        for i, letter in enumerate(letters_here):
            sub = df[df["letter"] == letter]
            wide = sub.pivot_table(index="seed", columns="loss", values=metric)
            if not {"mse", "euclidean"} <= set(wide.columns):
                continue
            for _, row in wide.iterrows():
                x = i + rng.uniform(-0.15, 0.15)
                ax.plot([x, x], [row["mse"], row["euclidean"]], color="#c2c2c2",
                        lw=1.0, zorder=1, solid_capstyle="round")
                ax.scatter([x, x], [row["mse"], row["euclidean"]], s=20,
                           color=[LIGHT["mse"], LIGHT["euclidean"]], zorder=2, lw=0)
            m_mse = wide["mse"].mean()
            m_euc = wide["euclidean"].mean()
            ax.plot([i - 0.22, i + 0.22], [m_mse, m_mse], color=COLOUR["mse"], lw=2.4,
                    zorder=4)
            ax.plot([i - 0.22, i + 0.22], [m_euc, m_euc], color=COLOUR["euclidean"],
                    lw=2.4, zorder=4)
            diff = (wide["euclidean"] - wide["mse"]).mean()
            ax.annotate(f"Δ {diff:+.3f}", (i, max(m_mse, m_euc)), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=10,
                        color=TEXT_COLOUR, fontweight="bold")

        ax.set_xticks(xs)
        ax.set_xticklabels([f"{l}\n({LOSS_NAME[_tuned_of(df, l)]})"
                            for l in letters_here], fontsize=10)
        ax.set_xlim(-0.5, len(letters_here) - 0.5)
        ax.set_ylabel(L["metric"], fontsize=10)
        ax.set_title(f"{_scenario_title(scenario, L)}\n{L['seeds'].format(n=df['seed'].nunique())}",
                     fontsize=11)
        _style(ax)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLOUR["mse"], lw=2.4, label=L["loss_mse"]),
               Line2D([], [], color=COLOUR["euclidean"], lw=2.4, label=L["loss_euclidean"]),
               Line2D([], [], color="#c2c2c2", lw=1.0, label=L["fig2_seed"])]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"{L['fig2_title']}\n{L['fig2_sub']}", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    _save(fig, outdir, "fig2_paired_by_seed")


# --------------------------------------------------------------------------- #
# fig 3: effect size vs. resolution
# --------------------------------------------------------------------------- #
def _summary(df, metric):
    """Pooled mean/median/CI and per-config stats for the paired contrast."""
    diff = _paired_diffs(df, metric)
    per_cfg = {}
    if diff is not None:
        for letter in sorted(df["letter"].unique()):
            cells = df.loc[df["letter"] == letter, "cell"].unique()
            d = diff.loc[diff.index.get_level_values(0).isin(cells)]
            per_cfg[letter] = _describe(d.to_numpy())
        pooled = _describe(diff.groupby(level="seed").mean().to_numpy())
    else:
        pooled = _describe(np.array([]))
    return {"sigma": _pooled_sigma(df, metric), "pooled": pooled,
            "per_config": per_cfg}


def _fig_effect(grids, letters, outdir, L, mmd=0.01):
    n_pan = len(grids)
    fig, axes = plt.subplots(1, n_pan, figsize=(5.6 * n_pan, 4.4), squeeze=False)
    summaries = {}

    for ax, (scenario, df) in zip(axes[0], grids.items()):
        metric = _metric(df)
        s = _summary(df, metric)
        summaries[scenario] = s
        sigma = s["sigma"]

        # the x axis is the difference, so the reference ranges are vertical
        ax.axvspan(-sigma, sigma, color=BAND_COLOUR, alpha=0.28, lw=0, zorder=0)
        ax.axvline(0, color="#444444", lw=1.2, zorder=2)
        for sign in (-1, 1):
            ax.axvline(sign * mmd, color="#8a8a8a", lw=1.1, ls=(0, (4, 3)), zorder=1)

        ys = np.arange(len(s["per_config"]))
        for y, (letter, d) in zip(ys, s["per_config"].items()):
            ax.errorbar(d["mean"], y, xerr=[[d["mean"] - d["ci_lo"]],
                                            [d["ci_hi"] - d["mean"]]],
                        fmt="o", ms=8, color="#333333", capsize=4, lw=1.6, zorder=4)
            ax.annotate(f"{d['mean']:+.3f}", (d["mean"], y), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=9,
                        color=TEXT_COLOUR)

        p = s["pooled"]
        ax.errorbar(p["mean"], -1.2, xerr=[[p["mean"] - p["ci_lo"]],
                                           [p["ci_hi"] - p["mean"]]],
                    fmt="D", ms=9, color="#111111", capsize=5, lw=1.8, zorder=5)
        ax.annotate(f"{p['mean']:+.3f}", (p["mean"], -1.2), xytext=(0, -20),
                    textcoords="offset points", ha="center", fontsize=9,
                    color=TEXT_COLOUR, fontweight="bold")

        ax.set_yticks(list(ys) + [-1.2])
        ax.set_yticklabels(
            [f"{letter} ({LOSS_NAME[_tuned_of(df, letter)]})" for letter in s["per_config"]]
            + [L["fig3_pool"]], fontsize=10)
        ax.set_xlabel(L["fig3_y"], fontsize=10)
        ax.set_ylabel(L["fig3_yaxis"], fontsize=10)
        ax.set_title(_scenario_title(scenario, L), fontsize=11)

        edges = [p["ci_lo"], p["ci_hi"], sigma, mmd]
        for d in s["per_config"].values():
            edges += [d["ci_lo"], d["ci_hi"]]
        lim = max(abs(v) for v in edges) * 1.15
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-2.1, len(ys) - 0.35)
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#444444", lw=1.2, label=L["fig3_zero"]),
               Line2D([], [], color="#8a8a8a", lw=1.1, ls=(0, (4, 3)),
                      label=L["fig3_mmd"]),
               Line2D([], [], color=BAND_COLOUR, lw=8, alpha=0.4,
                      label=L["fig3_sigma"])]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(L["fig3_title"], fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    _save(fig, outdir, "fig3_effect_vs_noise")
    return summaries


# --------------------------------------------------------------------------- #
# fig 4: per station
# --------------------------------------------------------------------------- #
def _target_columns(df, variable):
    import re
    pat = re.compile(rf"^KGE_[A-Za-z0-9]+_{variable}$")
    return [c for c in df.columns if pat.fullmatch(c)]


def _fig_per_target(grids, letters, outdir, L):
    rows = []
    for scenario, df in grids.items():
        for variable in ("nit", "disch"):
            cols = _target_columns(df, variable)
            if cols:
                rows.append((scenario, variable, cols))

    fig, axes = plt.subplots(1, len(rows), figsize=(4.6 * len(rows), 4.8), squeeze=False)
    for ax, (scenario, variable, cols) in zip(axes[0], rows):
        stations = [c.split("_")[1] for c in cols]
        xs = np.arange(len(cols))
        for loss, off in (("mse", -0.18), ("euclidean", 0.18)):
            means, sds = [], []
            for c in cols:
                v = grids[scenario]
                v = v[v["loss"] == loss][c].dropna()
                means.append(v.mean())
                sds.append(v.std(ddof=1) if len(v) > 1 else 0.0)
            ax.bar(xs + off, means, width=0.34, color=COLOUR[loss],
                   label=L["loss_" + loss], alpha=0.92, zorder=3)
            ax.errorbar(xs + off, means, yerr=sds, fmt="none", ecolor="#333333",
                        capsize=3, lw=1.0, zorder=4)

        ax.set_xticks(xs)
        ax.set_xticklabels(stations, fontsize=10)
        ax.axhline(0, color="#666666", lw=0.9)
        ax.set_ylabel(L["metric_disch"] if variable == "disch" else L["metric"],
                      fontsize=10)
        sub = L["fig4_sub_" + variable] if variable == "nit" else L["fig4_sub_disch"]
        ax.set_title(f"{_scenario_title(scenario, L)}\n{sub}", fontsize=10.5)
        vals = grids[scenario][cols].to_numpy(dtype=float)
        lo = min(-0.15, float(np.nanmin(vals)) - 0.05) if np.nanmin(vals) < 0 else 0.0
        ax.set_ylim(lo, 1.0)
        _style(ax)

    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"{L['fig4_title']}\n{L['fig4_note']}", fontsize=12)
    fig.tight_layout(rect=(0, 0.10, 1, 0.88))
    _save(fig, outdir, "fig4_per_station")


# --------------------------------------------------------------------------- #
# fig 5: winner's curse
# --------------------------------------------------------------------------- #
def _fig_winners_curse(grids, letters, outdir, L):
    fig, axes = plt.subplots(1, len(grids), figsize=(5.0 * len(grids), 4.4),
                             squeeze=False, sharey=True)
    top = 0.0

    for ax, (scenario, df) in zip(axes[0], grids.items()):
        letters_here = sorted(df["letter"].unique())
        xs = np.arange(len(letters_here))
        for i, letter in enumerate(letters_here):
            sub = df[df["letter"] == letter]
            study = float(sub["study_value"].iloc[0])
            # same objective scale as the study value: only runs trained with
            # the loss the configuration was tuned under
            tuned = sub["tuned"].iloc[0]
            fresh = float(sub.loc[sub["loss"] == tuned, "val_loss_best"].mean())
            top = max(top, study, fresh)
            ax.bar(i - 0.19, study, width=0.36, color="#a9bdd2",
                   label=L["fig5_tuned"] if i == 0 else None, zorder=3)
            ax.bar(i + 0.19, fresh, width=0.36, color="#41618a",
                   label=L["fig5_fresh"] if i == 0 else None, zorder=3)
            ax.annotate(L["fig5_ratio"].format(ratio=fresh / study),
                        (i, max(study, fresh)), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=9.5,
                        color=TEXT_COLOUR)

        ax.set_xticks(xs)
        ax.set_xticklabels(letters_here, fontsize=11)
        ax.set_title(_scenario_title(scenario, L), fontsize=11)
        _style(ax)

    axes[0][0].set_ylim(0, top * 1.20)
    axes[0][0].set_ylabel(L["fig5_y"], fontsize=10)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"{L['fig5_title']}\n{L['fig5_sub']}", fontsize=11.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.88))
    _save(fig, outdir, "fig5_winners_curse")


# --------------------------------------------------------------------------- #
# captions
# --------------------------------------------------------------------------- #
def _write_captions(grids, letters, outdir, L, summaries, mmd=0.01):
    lines = [f"# {L['caption_file']}", ""]
    lines.append(L["caption_letters"])
    lines.append("")
    n_by_scen = {s: df["seed"].nunique() for s, df in grids.items()}
    for scenario, df in grids.items():
        n = n_by_scen[scenario]
        L_ = L["sc_" + scenario]
        lines.append(f"## {L_}")
        lines.append("")
        if scenario in summaries:
            s = summaries[scenario]
            p = s["pooled"]
            diffs = ", ".join(f"{k} {v['mean']:+.3f}" for k, v in s["per_config"].items())
            lines.append(f"- **{L['fig1_title']}** — "
                         + L["cap_fig1"].format(scen=L_, n=n, sigma=s["sigma"]))
            lines.append(f"- **{L['fig2_title']}** — "
                         + L["cap_fig2"].format(diffs=diffs))
            lines.append(f"- **{L['fig3_title']}** — "
                         + L["cap_fig3"].format(mean=p["mean"], lo=p["ci_lo"],
                                                hi=p["ci_hi"], sigma=s["sigma"],
                                                mmd=mmd))
        lines.append("")
    lines.append(f"- **{L['fig4_title']}** — {L['fig4_note']}")
    lines.append(f"- **{L['fig5_title']}** — {L['fig5_sub']} {L['cap_fig5']}")
    lines.append("")
    lines.append(f"*{L['axis_note']}*")
    lines.append("")
    path = os.path.join(outdir, "captions.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def grid_figures(input_dir=None, outdir="figures", lang="en", scenarios=None,
                 mmd=0.01):
    """Create all loss-comparison figures from the grid CSVs."""
    L = _labels(lang)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": TEXT_COLOUR,
        "axes.labelcolor": TEXT_COLOUR,
    })
    print("Loading grid CSVs ...")
    grids, letters = _load_grids(input_dir=input_dir, scenarios=scenarios)
    if not grids:
        raise SystemExit(
            "No grid CSV found. Run the grid first, or pass --input-dir "
            "(e.g. --input-dir results or --input-dir models/hp_tuning).")
    os.makedirs(outdir, exist_ok=True)

    print("Creating figures ...")
    _fig_cell_comparison(grids, letters, outdir, L)
    _fig_paired(grids, letters, outdir, L)
    summaries = _fig_effect(grids, letters, outdir, L, mmd=mmd)
    _fig_per_target(grids, letters, outdir, L)
    _fig_winners_curse(grids, letters, outdir, L)
    _write_captions(grids, letters, outdir, L, summaries, mmd=mmd)
    print(f"Done. Figures in {outdir}/")


def _grid_cli(argv):
    import argparse

    ap = argparse.ArgumentParser(
        prog="create_figures.py --grid",
        description="Loss-comparison figures from the grid CSVs.")
    ap.add_argument("--input-dir", default=None,
                    help="folder with grid_benchmark.csv / grid_disch.csv "
                         "(default: search results/, models/hp_tuning/)")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--lang", default="en", choices=sorted(LABELS))
    ap.add_argument("--mmd", type=float, default=0.01)
    ap.add_argument("--scenario", action="append", choices=sorted(GRID_FILES),
                    help="restrict to one scenario (repeatable)")
    args = ap.parse_args(argv)
    grid_figures(input_dir=args.input_dir, outdir=args.outdir, lang=args.lang,
                 scenarios=args.scenario, mmd=args.mmd)


# ---------------------------------------------------------------------------
# CLI dispatch. `--grid` is the new loss-comparison figure set; without it the
# legacy scenario figures still run exactly as before.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if "--grid" in sys.argv:
        argv = [a for a in sys.argv[1:] if a != "--grid"]
        _grid_cli(argv)
    elif not os.path.isdir("models"):
        print("The legacy figures need a ./models/ directory, which is not here.")
        print("For the loss-comparison figures run:")
        print("    python create_figures.py --grid")
        raise SystemExit(1)
    else:
        data_type_exclusion_graphs()
