"""Paths, constants and every hyper-parameter of the project, in one place.

Hyper-parameters (all runs, unless an experiment overrides one explicitly)
-------------------------------------------------------------------------
backbone        ResNet-18, ImageNet-1k weights (torchvision IMAGENET1K_V1), global average pooling -> 512-d
head            Dropout(0.3) -> Linear(512 [+64 metadata] -> 7)
metadata MLP    Linear(20->64)-BN-ReLU-Linear(64->64)-ReLU (improvement B only); the whole metadata vector is
                replaced by its "missing" encoding with probability 0.1 during training
input           each image resized once to 144x144 (252x252 for 224 px runs), random 128x128 (224x224) crop
                for training, centre crop for evaluation; ImageNet mean/std normalization
augmentation    random horizontal/vertical flip, random transpose (all 8 dihedral views), brightness and
                contrast jitter in [0.9, 1.1]
optimizer       AdamW, weight decay 1e-4, batch size 256 (last partial batch dropped)
schedule        torch OneCycleLR with its defaults (30% warm-up from max/25, cosine annealing to max/25e4,
                AdamW beta1 cycled 0.95 -> 0.85 -> 0.95), stepped every batch;
                max lr 3e-3, 16 epochs (chosen by a 3 x 3 grid search on the
                baseline's validation set: lr in {3e-4, 1e-3, 3e-3} x epochs in {8, 12, 16}, 2 seeds each)
model selection the epoch with the best validation balanced multi-class accuracy (BMA) is kept
precision       bf16 autocast on Ampere+ GPUs (fp16 + GradScaler on older GPUs), classifier head in fp32
loss            cross-entropy; improvement A = logit-adjusted cross-entropy, tau = 1 (Menon et al., 2021)
seeds           0, 1, 2 for every configuration; data split seed 42
split           lesion-grouped, class-stratified 70 / 15 / 15 (StratifiedGroupKFold, 20 folds: 3 test, 3 val)
statistics      1,000 class-stratified lesion-level bootstrap resamples, paired across configurations

Final model (checkpoints/ham10000_resnet18_224_ensemble.pt)
-----------------------------------------------------------
configuration 000 (plain cross-entropy, image only, raw colors) at 224 px, seeds 0-2, lr 3e-3, 16 epochs;
at inference the three softmax outputs are averaged, the log training prior is subtracted (post-hoc logit
adjustment) and a temperature fitted on the validation set calibrates the probabilities.

Environment variables
---------------------
HAM_ROOT         dataset and cache folder (default: <repo>/data)
HAM_RESULTS      results folder (default: <repo>/results)
HAM_CHECKPOINTS  checkpoint folder (default: <repo>/checkpoints)
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("HAM_ROOT", str(REPO / "data")))
RAW_DIR = ROOT / "raw"            # downloaded zips / tables
IMG_DIR = ROOT / "images"         # extracted HAM10000 JPEGs
TEST_IMG_DIR = ROOT / "isic2018_test"
MASK_DIR = ROOT / "masks"
CACHE_DIR = ROOT / "cache"        # uint8 .npy caches
CHECKPOINT_DIR = Path(os.environ.get("HAM_CHECKPOINTS", str(REPO / "checkpoints")))
MODEL_DIR = CHECKPOINT_DIR / "runs"   # one checkpoint per training run
FINAL_CKPT = CHECKPOINT_DIR / "ham10000_resnet18_224_ensemble.pt"
FINAL_CKPT_URL = ("https://github.com/JerryYin777/HAM10000-Skin-Lesion-Classification/releases/download/"
                  "v1.0/ham10000_resnet18_224_ensemble.pt")
RESULTS = Path(os.environ.get("HAM_RESULTS", str(REPO / "results")))
RUNS_DIR = RESULTS / "runs"       # one JSON per training run
PRED_DIR = RESULTS / "preds"      # one .npz of probabilities per run
FIG_DIR = RESULTS / "figures"
TAB_DIR = RESULTS / "tables"

# ---------------------------------------------------------------- data source
DATAVERSE = "https://dataverse.harvard.edu"
DATASET_DOI = "doi:10.7910/DVN/DBW86T"
DATAVERSE_FILES = [
    "HAM10000_images_part_1.zip",
    "HAM10000_images_part_2.zip",
    "HAM10000_metadata.tab",
    "HAM10000_segmentations_lesion_tschandl.zip",
    "ISIC2018_Task3_Test_Images.zip",
    "ISIC2018_Task3_Test_GroundTruth.tab",
]

# ---------------------------------------------------------------- labels
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]   # ISIC 2018 order
CLASS_NAMES = {
    "akiec": "Actinic keratosis / IEC",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}
MALIGNANT = {"akiec", "bcc", "mel"}
NUM_CLASSES = len(CLASSES)
MEL = CLASSES.index("mel")
NV = CLASSES.index("nv")

SEXES = ["male", "female", "unknown"]
# 15 body sites in HAM10000 (incl. "unknown"); unseen sites map to "unknown"
SITES = ["abdomen", "acral", "back", "chest", "ear", "face", "foot", "genital",
         "hand", "lower extremity", "neck", "scalp", "trunk", "unknown",
         "upper extremity"]
META_DIM = 2 + len(SEXES) + len(SITES)   # 20

# ---------------------------------------------------------------- image sizes
CACHE_SIZES = {128: 144, 224: 252}       # crop size -> cached square size
SOG_P = 6                                 # Shades-of-Gray Minkowski norm
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------- training defaults
DEFAULTS = dict(
    arch="resnet18",
    img_size=128,
    epochs=12,            # replaced by the tuned value (16) for every reported run
    lr=1e-3,              # max lr of the one-cycle schedule; replaced by the tuned value (3e-3)
    wd=1e-4,
    bs=256,
    tau=1.0,              # logit-adjustment temperature
    meta_dropout=0.1,     # prob. of hiding the whole metadata vector
    head_dropout=0.3,
)
TUNED = dict(lr=3e-3, epochs=16)          # result of the grid search (results/hparams.json)
MAIN_SEEDS = [0, 1, 2]
SPLIT_SEED = 42
N_BOOT = 1000

# hyper-parameter search on config 000's validation set
TUNE_LRS = [3e-4, 1e-3, 3e-3]
TUNE_EPOCHS = [8, 12, 16]
TUNE_SEEDS = [100, 101]

# the final model (see the module docstring)
FINAL = dict(code="000", img_size=224, seeds=[0, 1, 2], posthoc_la=True)

# HAM_SMOKE=1: tiny CPU smoke test of the whole pipeline on synthetic images
SMOKE = os.environ.get("HAM_SMOKE") == "1"
if SMOKE:
    MAIN_SEEDS = [0, 1]
    N_BOOT = 50
    TUNE_LRS, TUNE_EPOCHS, TUNE_SEEDS = [1e-3, 3e-3], [1, 2], [100]
    DEFAULTS.update(epochs=1, bs=32)
    TUNED = dict(lr=3e-3, epochs=1)
    FINAL = dict(code="000", img_size=224, seeds=[0, 1], posthoc_la=True)

# The 2^3 factorial. Code = "ABC" with 1 = on:
# A logit-adjusted loss, B metadata fusion, C Shades-of-Gray color constancy.
CONFIGS = ["000", "100", "010", "001", "110", "101", "011", "111"]


def ensure_dirs():
    for d in (ROOT, RAW_DIR, IMG_DIR, TEST_IMG_DIR, MASK_DIR, CACHE_DIR, CHECKPOINT_DIR, MODEL_DIR,
              RESULTS, RUNS_DIR, PRED_DIR, FIG_DIR, TAB_DIR):
        d.mkdir(parents=True, exist_ok=True)
