from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_PROJECT = Path(os.environ.get("THESIS_DRONE_ROOT", Path(__file__).resolve().parents[1]))
DATA_FOLDER = Path(os.environ.get("THESIS_DRONE_DATA", ROOT_PROJECT / "data" / "synthetic"))
PATH_PLOTS = DATA_FOLDER / "plots.csv"
PATH_UAV = DATA_FOLDER / "uav_plot_flight.csv"
PATH_NIRS = DATA_FOLDER / "nirs_accession.csv"
DATES_FLIGHT = ("2024-06-07", "2024-06-27", "2024-07-25", "2024-08-29",
                "2024-10-21", "2024-11-06", "2024-11-27", "2024-12-12")

MIN_ACCESSIONS_INCLUDE = int(os.environ.get("THESIS_DRONE_MIN_ACCESSIONS", "5"))

OUTPUT_FOLDER = Path(os.environ.get("THESIS_DRONE_OUTPUT", ROOT_PROJECT / "results"))

SEED = 42
ALPHA = 0.05

N_INIT_KMEANS = 25
K_MAX_EXPLORED = 10
K_MAX_ANALYSIS = 7
VARIANCE_PCA = {"uav": 0.90, "nirs": 0.95, "combined": 0.90}
THRESHOLD_SILHOUETTE_GENUS = 3

MIN_ACCESSIONS_GENUS = 5
N_PERMUTATIONS = 1000

N_BOOTSTRAP = 500
THRESHOLD_OUTLIER_MAHALANOBIS = 0.975
TOP_N_VARIABLES = 15

N_FOLDS_OUTER = 5
N_FOLDS_INNER = 5
MAX_COMPONENTS_PLS = 160
RF_N_TREES = 200

GRID_PC_LOGISTIC = (2, 3, 5, 10, 20, 40, 80, 120, 160)
GRID_C_LOGISTIC = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
N_BOOTSTRAP_COMPARISON = 2000
DOF_SPLINE = 3
N_PERMUTATIONS_PARTITION = 999
N_BOOTSTRAP_GAM = 500
SCALE_PRIOR_GAM = 2.5
DATE_MIN_FLIGHT_PLOT = "2024-08-29"
WINDOW_SAVGOL = 17
ORDER_SAVGOL = 2
N_JOBS = -1

FOLDER_PHYLOGENY = ROOT_PROJECT / "data" / "phylogeny"
PATH_MEGATREE = FOLDER_PHYLOGENY / "ALLMB_SmithBrown2018_v0.1.tre"
PATH_PHYLOGENETIC_DISTANCE = FOLDER_PHYLOGENY / "phylogenetic_distance_genera_ALLMB.csv"
MAX_SPECIES_PER_GENUS = 50
MIN_ACCESSIONS_DISTANCE = 3
N_PERMUTATIONS_MANTEL = 9999
MIN_ERRORS_TRIBE = 5
GENERA_FOCAL = ("Desmodium", "Tadehagi", "Uraria")
GENERA_CONTRAST = ("Bauhinia", "Crotalaria")


@dataclass(frozen=True)
class Approach:

    key: str
    name: str
    name_short: str
    color: str
    marker: str


APPROACHES: tuple[Approach, ...] = (
    Approach("uav", "UAV only (matched)", "UAV only", "#2a78d6", "o"),
    Approach("nirs", "NIRS only", "NIRS only", "#eb6834", "s"),
    Approach("combined", "Combined UAV + NIRS (balanced, matched)", "Combined", "#1baf7a", "^"),
)
APPROACH_PER_KEY = {e.key: e for e in APPROACHES}

LANGUAGE_FIGURES = os.environ.get("THESIS_DRONE_LANGUAGE_FIGURES", "en")
SOURCE_FIGURES = "Times New Roman"
TITLE_GENERAL_FIGURES = False
NAME_APPROACH_EN = {"uav": "UAV", "nirs": "NIRS", "combined": "Combined"}


def name_approach(key: str) -> str:
    if LANGUAGE_FIGURES == "en":
        return NAME_APPROACH_EN[key]
    return APPROACH_PER_KEY[key].name_short
