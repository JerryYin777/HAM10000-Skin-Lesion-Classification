# Checkpoints

| File | Size | Download |
|---|---|---|
| `ham10000_resnet18_224_ensemble.pt` | 64 MB | <https://github.com/JerryYin777/HAM10000-Skin-Lesion-Classification/releases/download/v1.0/ham10000_resnet18_224_ensemble.pt> |

`python demo/demo.py` and `python src/main.py predict ...` download it into this folder automatically when it
is missing. To fetch it by hand:

```bash
curl -L -o checkpoints/ham10000_resnet18_224_ensemble.pt \
  https://github.com/JerryYin777/HAM10000-Skin-Lesion-Classification/releases/download/v1.0/ham10000_resnet18_224_ensemble.pt
```

**What is inside.** One `torch.save` dictionary (load it with `model.load_final`, which uses
`torch.load(..., weights_only=True)`):

| Key | Content |
|---|---|
| `members` | 3 ResNet-18 state dicts (fp16), configuration 000 (plain cross-entropy, image only, raw colors) at 224 px, seeds 0, 1, 2 |
| `log_prior` | log class frequencies of the training split, subtracted from the averaged log-probabilities (post-hoc logit adjustment) |
| `temperature` | fitted on the validation set (minimum NLL) after the adjustment |
| `img_size`, `resize`, `classes`, `class_names` | preprocessing (resize to 252 x 252, centre crop 224, ImageNet normalization) and label order |
| `info` | training settings and the validation / test / ISIC 2018 metrics of the ensemble |

```python
import sys; sys.path.insert(0, "src")
from model import load_final, predict_images
model, meta = load_final("checkpoints/ham10000_resnet18_224_ensemble.pt")
probs = predict_images(model, ["demo/samples/ISIC_0026571.jpg"], meta["img_size"])   # (1, 7), rows sum to 1
```

Reproduce the file with `python src/main.py prepare && python src/main.py build-final` (GPU, about 11 minutes
on a Colab T4). Per-run checkpoints written by `train`, `study` and `build-final` go to `checkpoints/runs/`.
