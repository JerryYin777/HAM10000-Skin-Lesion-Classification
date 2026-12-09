"""Model definitions, loss functions and the final ensemble classifier.

LesionNet      ResNet-18 (or EfficientNet-B0) image backbone with an optional late-fusion metadata MLP
               (improvement B). One network = one training run.
make_loss      plain cross-entropy (baseline), logit-adjusted cross-entropy (improvement A) and the E2
               imbalance alternatives (inverse-frequency weighted CE, focal loss).
LesionEnsemble the final classifier: the average of several LesionNets, followed by post-hoc logit
               adjustment (subtract the log training prior) and temperature scaling.
save_final / load_final   the single-file checkpoint format of the final classifier.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import config as C

_PRETRAINED = {}   # arch -> ImageNet state dict kept in memory (copied for every run)


# ====================================================================== networks
def _backbone(arch: str):
    if arch == "resnet18":
        m = torchvision.models.resnet18(weights=None)
        feat = m.fc.in_features
        m.fc = nn.Identity()
        cam_layer = "layer4"
    elif arch == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights=None)
        feat = m.classifier[1].in_features
        m.classifier = nn.Identity()
        cam_layer = "features"
    else:
        raise ValueError(arch)
    return m, feat, cam_layer


def pretrained_state(arch: str, pretrained: bool = True):
    """ImageNet-1k weights of the backbone (without its classifier), downloaded once by torchvision."""
    if not pretrained:
        return None
    if arch not in _PRETRAINED:
        if arch == "resnet18":
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            sd = torchvision.models.resnet18(weights=w).state_dict()
            sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        else:
            w = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1
            sd = torchvision.models.efficientnet_b0(weights=w).state_dict()
            sd = {k: v for k, v in sd.items() if not k.startswith("classifier.")}
        _PRETRAINED[arch] = sd
    return _PRETRAINED[arch]


class MetaMLP(nn.Module):
    """Linear(20->64)-BN-ReLU-Linear(64->64)-ReLU."""

    def __init__(self, d_in=C.META_DIM, d=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
                                 nn.Linear(d, d), nn.ReLU(inplace=True))

    def forward(self, m):
        return self.net(m)


class LesionNet(nn.Module):
    """image -> 512-d (ResNet-18 GAP) [+ 64-d metadata] -> Dropout(0.3) -> Linear -> 7 logits."""

    def __init__(self, arch="resnet18", use_meta=False, head_dropout=0.3, pretrained=True):
        super().__init__()
        self.backbone, feat, self.cam_layer_name = _backbone(arch)
        sd = pretrained_state(arch, pretrained)
        if sd is not None:
            missing, unexpected = self.backbone.load_state_dict(copy.deepcopy(sd), strict=False)
            assert not unexpected and not [k for k in missing if "num_batches" not in k], (missing, unexpected)
        self.meta = MetaMLP() if use_meta else None
        self.drop = nn.Dropout(head_dropout)
        self.fc = nn.Linear(feat + (64 if use_meta else 0), C.NUM_CLASSES)

    @property
    def cam_layer(self):
        return getattr(self.backbone, self.cam_layer_name)

    def forward(self, x, m=None):
        f = self.backbone(x)
        if self.meta is not None:
            f = torch.cat([f, self.meta(m)], dim=1)
        f = self.drop(f)
        # classifier head in fp32 so logits/probabilities are not rounded to bf16
        with torch.autocast(f.device.type, enabled=False):
            return self.fc(f.float())


class MetaOnlyNet(nn.Module):
    """Metadata-only baseline (E1): the same MLP followed by a linear classifier."""

    def __init__(self):
        super().__init__()
        self.meta = MetaMLP()
        self.fc = nn.Linear(64, C.NUM_CLASSES)

    def forward(self, m):
        return self.fc(self.meta(m))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ====================================================================== losses
def make_loss(kind: str, class_counts: np.ndarray, tau: float = 1.0, gamma: float = 2.0,
              device="cpu"):
    """ce | la (logit-adjusted, improvement A) | wce (inverse-frequency weights) | focal."""
    counts = torch.as_tensor(class_counts, dtype=torch.float32, device=device)
    prior = counts / counts.sum()
    log_prior = prior.log()

    if kind == "ce":
        return lambda logits, y: F.cross_entropy(logits, y)

    if kind == "la":
        # Menon et al. (ICLR 2021): L = -log softmax(f(x) + tau * log pi)_y.
        # Fisher-consistent for the balanced error; raw f(x) is used at inference.
        offset = tau * log_prior
        return lambda logits, y: F.cross_entropy(logits + offset, y)

    if kind == "wce":
        # inverse-frequency weights, normalized so that sum_k w_k n_k = N
        w = counts.sum() / (len(counts) * counts)
        return lambda logits, y: F.cross_entropy(logits, y, weight=w)

    if kind == "focal":
        def focal(logits, y):
            logp = F.log_softmax(logits, dim=1).gather(1, y[:, None]).squeeze(1)
            return (-(1.0 - logp.exp()).pow(gamma) * logp).mean()
        return focal

    raise ValueError(kind)


# ====================================================================== final classifier
class LesionEnsemble(nn.Module):
    """Average of the members' softmax outputs -> log -> minus log training prior (post-hoc logit
    adjustment, only for members trained with plain cross-entropy) -> divide by the temperature -> softmax.

    forward(x) returns calibrated class probabilities of shape (N, 7)."""

    def __init__(self, members, log_prior, temperature=1.0, posthoc_la=True):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.register_buffer("log_prior", torch.as_tensor(np.asarray(log_prior), dtype=torch.float32))
        self.temperature = float(temperature)
        self.posthoc_la = bool(posthoc_la)

    @staticmethod
    def combine(member_probs, log_prior, temperature, posthoc_la=True):
        """The same recipe on numpy probabilities: member_probs is a list of (N, 7) softmax arrays."""
        lp = np.log(np.clip(np.mean(member_probs, 0), 1e-12, 1))
        if posthoc_la:
            lp = lp - np.asarray(log_prior)
        z = lp / temperature
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    @torch.no_grad()
    def forward(self, x, m=None):
        p = torch.stack([F.softmax(net(x, m).float(), 1) for net in self.members]).mean(0)
        lp = p.clamp(1e-12, 1).log()
        if self.posthoc_la:
            lp = lp - self.log_prior
        return F.softmax(lp / self.temperature, 1)


FORMAT = "ham10000-lesion-ensemble-v1"


def save_final(path, member_states, log_prior, temperature, info: dict):
    """One file holding every member's weights (fp16) and the calibration constants."""
    ckpt = dict(format=FORMAT, arch=info.get("arch", "resnet18"), use_meta=False,
                img_size=int(info["img_size"]), resize=int(C.CACHE_SIZES[int(info["img_size"])]),
                classes=list(C.CLASSES), class_names=dict(C.CLASS_NAMES),
                log_prior=[float(v) for v in log_prior], temperature=float(temperature),
                posthoc_la=bool(info.get("posthoc_la", True)),
                members=[{k: (v.half() if v.is_floating_point() else v).cpu() for k, v in sd.items()}
                         for sd in member_states],
                info={k: v for k, v in info.items() if k not in ("img_size",)})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)
    return path


def load_final(path, device="cpu"):
    """-> (LesionEnsemble in eval mode on `device`, checkpoint dict without the weights)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert ckpt.get("format") == FORMAT, f"{path} is not a {FORMAT} checkpoint"
    members = []
    for sd in ckpt["members"]:
        net = LesionNet(ckpt["arch"], use_meta=ckpt["use_meta"], pretrained=False)
        net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
        members.append(net)
    model = LesionEnsemble(members, ckpt["log_prior"], ckpt["temperature"], ckpt["posthoc_la"])
    model = model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "members"}
    return model, meta


@torch.no_grad()
def predict_images(model, paths, img_size=224, device="cpu", batch_size=16):
    """Class probabilities (numpy, N x 7) of the final classifier for a list of image files."""
    from utils import preprocess_image
    out = []
    for i in range(0, len(paths), batch_size):
        x = torch.stack([preprocess_image(p, img_size) for p in paths[i:i + batch_size]]).to(device)
        out.append(model(x).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, C.NUM_CLASSES), np.float32)
