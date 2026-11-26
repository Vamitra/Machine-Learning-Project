import os
from pathlib import Path

# Directories
_DEFAULT_WORK = "/content/wb_work" if Path("/content").exists() else str(Path.home() / "wb_work")
WORK = Path(os.environ.get("WB_WORK", _DEFAULT_WORK))

RAW = WORK / "raw"
WATERBIRDS_DIR = RAW / "waterbird_complete95_forest2water2"  
CUB_DIR = RAW / "CUB_200_2011"                                 
SEG_DIR = RAW / "segmentations"                                
PLACES_DIR = RAW / "places"

OUT = WORK / "out"
SPLITS_DIR = OUT / "splits"
MASK_DIR = OUT / "masks"     
SWAP_DIR = OUT / "swaps"     
DONOR_DIR = OUT / "donors"    
MANIFEST_DIR = OUT / "manifests"
REPORT_DIR = OUT / "reports"
FEATURES_DIR = OUT / "features"
HEADS_DIR = OUT / "models"

# Report filenames
CANDIDATES_FILENAME = "candidates.csv"
SELECTIONS_FILENAME = "selections.json"
EVAL_SUMMARY_FILENAME = "eval_summary.json"
CONTROLS_FILENAME = "controls.json"

SEEDS = {
    "v_sp": 101,         
    "design_eval": 202,   
    "validation": 303,    
    "donors": 404,       
    "swaps": 505,         
    "eval_halves": 606,
}

# Splits
WB_PLACE_CATEGORIES = ["/b/bamboo_forest", "/f/forest/broadleaf", "/o/ocean", "/l/lake/natural"]
BENCHMARK_JPEG_QUALITY = 75 
EXPECTED_COUNTS = {
    "train": (3498, 184, 56, 1057),
    "val_bal": (467, 466, 133, 133),
    "val_sp": (440, 23, 7, 133),
    "test": (2255, 2255, 642, 642),
    "test_D": (338, 338, 96, 96),
    "test_E": (1917, 1917, 546, 546),
    "test_E1": (958, 958, 273, 273),
    "test_E2": (959, 959, 273, 273),
}
DESIGN_FRAC = 0.15
EVAL_FRAC = 0.5

# Masks
MASK_THRESHOLD = 0.5
VALIDATION_N = 52                
VALIDATION_MAE_MAX = 3.0
DONOR_POOLS = {
    "train_aug": ["/d/desert/sand", "/f/field/wild", "/m/mountain_snowy", "/r/rainforest",
                  "/r/river", "/w/wave", "/s/street", "/p/parking_lot"],
    "audit": ["/b/badlands", "/h/hayfield", "/g/glacier", "/f/forest_path",
              "/c/creek", "/w/waterfall", "/d/downtown", "/h/highway"],
}
EXTRA_EXTRACT = ["/v/valley", "/c/canyon", "/s/ski_slope", "/c/canal/natural",
                 "/r/residential_neighborhood", "/t/tundra", "/d/desert/vegetation", "/w/wheat_field"]
DONORS_PER_CATEGORY = 1000
BIRD_SCREEN_THRESHOLD = 0.3

COPIES_PER_TRAIN_IMAGE = 2     
SWAP_JPEG_QUALITY = 75          

# Linear probe configuration
REGULARIZATION = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
WIDENED_REGULARIZATION = (1e-6, 1e-5, 10.0, 100.0, 1000.0)
JTT_LAMBDA_UP = 10.0

PROBE_MAX_ITER = 2000
PROBE_SOLVER = "lbfgs"
PROBE_RANDOM_STATE = SEEDS["design_eval"]

DELTA = 0.01
DELTAS = (0.0, 0.01, 0.02)
MIN_ACC_SPREAD = 0.10
MIN_NEAR_BEST = 3

# Audit configuration
AUDIT_SPLIT = "val_bal"
AUDIT_MASK_TYPE = "reference"
AUDIT_CANDIDATE_POOL = "initial"
PROBABILITY_EPSILON = 1e-12
BOOTSTRAP_ROUNDS = 1000
CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_SEED = 42

EIIL_NUM_STEPS = 300
EIIL_LR = 0.01
EIIL_SEED = 42

TEMPERATURES = (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)


def all_extract_categories():
    cats = WB_PLACE_CATEGORIES + [c for pool in DONOR_POOLS.values() for c in pool] + EXTRA_EXTRACT
    return sorted(set(cats))


def decisions_snapshot():
    return {
        "SEEDS": SEEDS, "MASK_THRESHOLD": MASK_THRESHOLD, "VALIDATION_N": VALIDATION_N,
        "VALIDATION_MAE_MAX": VALIDATION_MAE_MAX, "DONOR_POOLS": DONOR_POOLS,
        "DONORS_PER_CATEGORY": DONORS_PER_CATEGORY, "BIRD_SCREEN_THRESHOLD": BIRD_SCREEN_THRESHOLD,
        "COPIES_PER_TRAIN_IMAGE": COPIES_PER_TRAIN_IMAGE,
        "AUDIT_SPLIT": AUDIT_SPLIT,
        "AUDIT_MASK_TYPE": AUDIT_MASK_TYPE,
        "SWAP_JPEG_QUALITY": SWAP_JPEG_QUALITY,
    }
