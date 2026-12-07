
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_FILE = PROJECT_DIR.parent / "dataset" / "epl_raw.csv"
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"

LAST_N_MATCHES = [5, 10]

STATS = {
    "goals": "Goals",
    "xg": "xG",
    "np_xg": "NP xG",
    "ppda": "PPDA",
    "deep_completions": "Deep Completions",
    "expected_points": "xPts",
}

TEAM_FEATURES = [f"Team Av {name} Diff" for name in STATS.values()]
OPPONENT_FEATURES = [f"Opponent Av {name} Diff" for name in STATS.values()]
FEATURES = TEAM_FEATURES + OPPONENT_FEATURES

TARGET = "Team Result Indicator"
CLASS_VALUES = [-1, 0, 1]
CLASS_NAMES = ["team loses", "draw", "team wins"]

TEST_SIZE = 0.20
CV_FOLDS = 5
RANDOM_STATE = 42

PROB_ITERATIONS = 50
PROB_X_MIN = 0.3

KNN_NEIGHBOURS = 5

RF_N_TREES = 120
RF_MAX_DEPTH = 4
RF_MAX_FEATURES = 4

SVM_KERNEL = "rbf"
SVM_C = 3
SVM_GAMMA = "scale"
