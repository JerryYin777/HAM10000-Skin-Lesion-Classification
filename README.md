# HAM10000 skin-lesion classification: which fixes really help?

EE P 596 final project, Jerry Yin. A ResNet-18 classifies dermoscopic images into the 7 diagnoses of the
HAM10000 dataset. The project tests three fixes in a full 2 x 2 x 2 factorial study, compares them with simple
baselines, and releases a final model with a one-command demo.

## Project overview

**Task.** HAM10000 holds 10,015 dermoscopic images of 7 diagnoses (actinic keratosis `akiec`, basal cell
carcinoma `bcc`, benign keratosis `bkl`, dermatofibroma `df`, melanoma `mel`, nevus `nv`, vascular lesion
`vasc`), plus the patient's age, sex and body site. Two thirds of the images are nevi, so a model that always
answers `nv` is 67% accurate. The metric is therefore **balanced multi-class accuracy (BMA)**, the mean recall
over the 7 classes (the ISIC 2018 challenge metric).

**Data handling.** 10,015 images show only 7,470 lesions, so the data is split 70 / 15 / 15 **by lesion**
(no lesion appears in two splits). The `dx_type` column, which almost reveals the label, is never used. The 1,511
images of the official **ISIC 2018 test set** serve as a second, external test set.

**The three fixes**, each switched on or off independently:

| Code | Fix | What it changes |
|---|---|---|
| A | Logit-adjusted loss (Menon et al., 2021) | trains on `f(x) + log(prior)`, so the loss targets balanced error |
| B | Metadata fusion | age, sex and body site go through a small MLP and join the image features |
| C | Shades-of-Gray color constancy | removes each image's color cast before training and testing |

A configuration is named by three bits: `000` is the plain baseline, `101` uses A and C, `111` uses all three.
All 8 configurations were trained with 3 seeds (24 runs, ImageNet ResNet-18 at 128 px), and every main effect
compares 12 runs with 12 runs, with a lesion-level bootstrap and a 3-way ANOVA.

### Results

Balanced accuracy (mean of 3 seeds for the factorial rows):

| Model | Input | Internal test (1,502 images) | ISIC 2018 test (1,511 images) |
|---|---|---|---|
| Majority class | – | 0.143 | 0.143 |
| Best hand-crafted baseline (color + texture features, logistic regression; see below) | – | 0.555 | 0.504 |
| ResNet-18 baseline, configuration 000 | 128 px | 0.686 | 0.640 |
| Factorial configuration selected on validation, 111 | 128 px | 0.721 | 0.694 |
| ResNet-18 baseline, configuration 000 | 224 px | 0.682 | 0.672 |
| Factorial configuration selected on validation, 110 | 224 px | 0.746 | 0.757 |
| **Final released model** (below) | 224 px | **0.791** | **0.772** |

The factorial and final rows are selected on the validation set only. The hand-crafted row is the best classical
model on the internal test set, which favours that baseline (the image-feature model selected on validation scores
0.524 / 0.481).

Main effects on BMA (points, 12 runs vs 12 runs, lesion-level bootstrap):

| Fix | Internal test | ISIC 2018 |
|---|---|---|
| A, logit adjustment | **+4.8** (p ≤ 0.002) | **+6.2** (p ≤ 0.002) |
| B, metadata fusion | +0.1 (n.s.) | −0.2 (n.s.) |
| C, color constancy | −1.5 (n.s.) | +0.2 (n.s.) |

No interaction is significant at 128 px (3-way ANOVA: all p ≥ 0.24 on the internal test set, all p > 0.07 on
ISIC 2018). When the whole factorial is rerun at 224 px the three main effects keep their direction (A: +6.4
points), and one interaction, A × B, reaches p = 0.03 on the internal test set only (p = 0.74 on ISIC 2018).
Pooled over both test sets, logit adjustment helps the rarest classes and melanoma most (dermatofibroma recall
+15.5 points; the share of melanomas called nevus falls from 32% in 000 to 15% with A alone and 13% in 111), at
the cost of precision on those classes. Metadata adds nothing on average, and the age field lowers melanoma
recall for patients under 50 (in all three sets of models, significantly in one).
The figures are in
[`results/figures/`](results/figures), e.g. `main_ablation.png`, `main_effects.png`, `fb_gain_vs_frequency.png`.

**Final model.** Because the class-prior correction is what matters, the released model is simpler than any
factorial configuration: three plain cross-entropy ResNet-18s (configuration 000) at 224 px, seeds 0, 1, 2; their
softmax outputs are averaged, the log training prior is subtracted (logit adjustment after training), and a
temperature fitted on the validation set calibrates the probabilities. It reaches BMA 0.791 on the internal
test set and 0.772 on ISIC 2018, with calibration error (ECE) 0.016 and 0.032 (the released checkpoint
re-evaluated, `results/final_eval.json`), and clears the proposal's target (BMA ≥ 0.72) on both test sets. At the
same 224 px input it is 4.5 points above the factorial configuration selected on validation (110) on the internal
test set and 1.5 points above it on ISIC 2018.

## Repository structure

```
README.md            this file
requirements.txt     Python dependencies
src/
  main.py            entry point (command line): predict, prepare, train, build-final, evaluate, study, ...
  config.py          paths, constants and every hyper-parameter (documented at the top of the file)
  model.py           model definitions (ResNet-18 + metadata branch, final ensemble), losses, save/load
  utils.py           metrics, color constancy, temperature scaling, image preprocessing, downloads
  dataset.py         download, lesion-grouped split, image caches
  train.py, gpu.py   training loop and GPU-resident data augmentation
  pipeline.py        the staged study, the final-model build and its evaluation
  smoke.py           synthetic data for the CPU smoke test
  experiments/       baselines, EDA, statistics, follow-up experiments, figures
data/                dataset (downloaded by `prepare`; see data/README.md)
checkpoints/         pre-trained model (downloaded automatically; see checkpoints/README.md)
demo/
  demo.py            demo script
  demo.ipynb         the same demo as a notebook, with outputs
  samples/           14 test-split images (2 per diagnosis) + labels.csv
results/             all results of the study (JSON, tables, figures, per-run predictions) + demo outputs
  report_tables_*.md text snapshots of the summary tables printed at the end of the original GPU runs
                     (kept for reference; `analyze` rebuilds the tables in results/tables/ instead)
```

## Setup

Python 3.10 to 3.13. A CPU is enough for the demo.

```bash
git clone https://github.com/JerryYin777/HAM10000-Skin-Lesion-Classification.git
cd HAM10000-Skin-Lesion-Classification
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For training on a GPU, install a CUDA build of PyTorch first (<https://pytorch.org/get-started/locally/>), then
`pip install -r requirements.txt`.

## How to run the demo

```bash
python demo/demo.py
```

The script

1. downloads the pre-trained model (64 MB) into `checkpoints/` on first use,
2. classifies the 14 sample images in `demo/samples/` (taken from the lesion-grouped **test** split, so the model
   never saw them during training or model selection),
3. writes `results/demo/predictions.csv`, `results/demo/predictions.png` and `results/demo/summary.txt`.

Other ways to run it:

```bash
python demo/demo.py path/to/image.jpg more_images/       # your own images or folders -> results/demo/custom/
python src/main.py predict path/to/images/               # same model, writes results/predictions.csv
jupyter notebook demo/demo.ipynb                         # notebook version
```

## Expected output

On a laptop CPU the demo takes a few seconds once the model is downloaded. It prints (the timing line varies):

```text
$ python demo/demo.py
model: ham10000_resnet18_224_ensemble.pt (3 x ResNet-18, 224 px, post-hoc logit adjustment, temperature 1.23)
device: cpu; 14 images in 2.1 s

       image true_label prediction  confidence
ISIC_0024401         nv         nv      0.9954
ISIC_0024410        mel         nv      0.5594
ISIC_0024517      akiec        bcc      0.5798
ISIC_0025321       vasc       vasc      0.9456
ISIC_0025504         df      akiec      0.6429
ISIC_0025842        bkl      akiec      0.5198
ISIC_0026393       vasc       vasc      1.0000
ISIC_0026571        mel        mel      0.7915
ISIC_0026714        bkl        bkl      0.6183
ISIC_0026797         nv         nv      0.9944
ISIC_0028059        bcc        bcc      0.9765
ISIC_0028973        bcc        bcc      0.8916
ISIC_0031918      akiec      akiec      0.5493
ISIC_0033808         df         df      0.9206

correct: 10 / 14 labelled images (71%)
(balanced multi-class accuracy of this model on the whole internal test set: 0.791; on the external ISIC 2018 test set: 0.772)

wrote results/demo/predictions.csv, results/demo/predictions.png, results/demo/summary.txt
```

`results/demo/predictions.png` shows every sample with its predicted probabilities (the predicted class's bar
is green when the prediction is correct; the bar and the title are red when it is wrong):

![Demo output](results/demo/predictions.png)

`results/demo/predictions.csv` has one row per image: the file, the predicted class and its probability, the true
class (for the samples), and the probability of each of the 7 classes. `results/demo/summary.txt` repeats the
accuracy on the samples and the model's BMA on the full test sets. The 14 samples are too few to measure the
model; the full-test-set numbers are in the table above and in `results/final_model.json`.

## Pre-trained model

| File | Size | Download |
|---|---|---|
| `ham10000_resnet18_224_ensemble.pt` | 64 MB | <https://github.com/JerryYin777/HAM10000-Skin-Lesion-Classification/releases/download/v1.0/ham10000_resnet18_224_ensemble.pt> |

The demo and `main.py predict` download it automatically. To load it in your own code:

```python
import sys; sys.path.insert(0, "src")
from model import load_final, predict_images
from utils import ensure_checkpoint                    # downloads the checkpoint if it is not there yet
model, meta = load_final(ensure_checkpoint())          # checkpoints/ham10000_resnet18_224_ensemble.pt, CPU
probs = predict_images(model, ["demo/samples/ISIC_0026571.jpg"], meta["img_size"])   # (1, 7), rows sum to 1
print({c: round(float(x), 3) for c, x in zip(meta["classes"], probs[0])})   # mel 0.792, akiec 0.111, ...
```

[`checkpoints/README.md`](checkpoints/README.md) describes what the file contains.

## Reproducing the results

**Hyper-parameters.** Every setting is listed and explained at the top of [`src/config.py`](src/config.py).
In short:

| Setting | Value |
|---|---|
| Backbone | ResNet-18, ImageNet weights (torchvision), dropout 0.3 before the classifier |
| Input | resize to 144 px, random 128 px crop (224 px runs: 252 and 224), 8 flips/rotations, brightness/contrast jitter 0.9–1.1 |
| Optimizer | AdamW, weight decay 1e-4, batch size 256 |
| Schedule | one-cycle, max learning rate 3e-3, 16 epochs (grid search on the baseline's validation set) |
| Model selection | the epoch with the best validation BMA |
| Fix A | logit-adjusted cross-entropy, τ = 1 |
| Fix B | 20-d metadata → MLP → 64-d, hidden with probability 0.1 during training |
| Fix C | Shades of Gray, p = 6 |
| Seeds | 0, 1, 2 per configuration; split seed 42 (lesion-grouped, stratified 70 / 15 / 15) |
| Final model | configuration 000 at 224 px, seeds 0–2, averaged; log prior subtracted; temperature fitted on validation |

**Commands.** A training run is skipped only when both its result (`results/runs/<run>.json`) and its weights
(`checkpoints/runs/<run>.pt`) exist. The weights are not in the repository, so on a fresh clone `train`, `study`,
`followup` and `build-final` retrain (and overwrite the saved results), while `analyze` only reads them. To keep
the shipped results untouched, give the commands a new folder, e.g.
`python src/main.py --results-dir results_new prepare` and then `... --results-dir results_new build-final`.

```bash
python src/main.py prepare        # download HAM10000 + ISIC 2018 test (about 3 GB) from Harvard Dataverse,
                                  # make the lesion-grouped split and the image caches (a few minutes)
python src/main.py build-final    # train the 3 final models, save the checkpoint, evaluate it
                                  # (about 8 min on a Colab T4, 7 of them training)
python src/main.py evaluate       # evaluate the checkpoint on val / test / ISIC 2018 (needs `prepare`;
                                  # downloads the checkpoint if missing)
python src/main.py train --config 101 --seed 0    # train one configuration of the factorial
python src/main.py study          # the full study: EDA, baselines, tuning, 24-run factorial, E2-E5, 224 px
                                  # rerun, Grad-CAM, statistics (about 80 min on an NVIDIA L4)
python src/main.py followup       # follow-up experiments: per-class gains, input probes, improvements
python src/main.py analyze        # rebuild every table and figure from the saved predictions
                                  # (CPU, about 5 min, no dataset needed)
python src/main.py smoke          # CPU check of every stage on tiny synthetic images (no dataset needed;
                                  # fetches the ImageNet weights once; about 80 min on a laptop CPU)
```

`results/` already contains the outputs of the full study (per-run metrics in `results/runs/`, test-set
probabilities in `results/preds/`, tables in `results/tables/`, figures in `results/figures/`), so
`python src/main.py analyze` reproduces the tables and figures without a GPU. The split is fixed by
`results/split.csv`. Seeds are fixed, but GPU kernels are not fully deterministic, so a retrained run can differ
from the saved one by about one BMA point; the released checkpoint was trained on a Colab T4.

## Acknowledgments

- **HAM10000**: P. Tschandl, C. Rosendahl and H. Kittler, "The HAM10000 dataset, a large collection of
  multi-source dermatoscopic images of common pigmented skin lesions", *Scientific Data* 5, 180161 (2018).
  Harvard Dataverse, [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T), licensed CC BY-NC 4.0. The
  sample images in `demo/samples/` and the metadata copies in `results/` come from this dataset under the same
  license.
- **ISIC 2018 test set and lesion masks**: N. Codella et al., "Skin lesion analysis toward melanoma detection
  2018: a challenge hosted by the ISIC", arXiv:1902.03368 (2019); P. Tschandl et al., *Nature Medicine* 2020
  (lesion segmentations), both from the same Dataverse record.
- **Methods**: K. He et al., "Deep residual learning for image recognition", CVPR 2016 (ResNet-18, ImageNet
  weights from torchvision); A. K. Menon et al., "Long-tail learning via logit adjustment", ICLR 2021;
  G. Finlayson and E. Trezzi, "Shades of gray and colour constancy", CIC 2004; C. Guo et al., "On calibration of
  modern neural networks", ICML 2017 (temperature scaling); R. R. Selvaraju et al., "Grad-CAM", ICCV 2017.
- **Software**: PyTorch, torchvision, NumPy, pandas, SciPy, scikit-learn, scikit-image, statsmodels, LightGBM,
  Matplotlib and Pillow.
- Training ran on Google Colab GPUs. Course: EE P 596, University of Washington.

This is a course project, not a medical device: do not use it to diagnose skin lesions.
