"""Batched Grad-CAM (Selvaraju et al. 2017) and lesion-focus metrics using the
HAM10000 expert lesion segmentation masks (Tschandl et al. 2020)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import gpu as G


def gradcam(model, X, idx, meta, crop, target=None, bs=128, layer=None):
    """Returns (cams[N, crop, crop] in [0,1], logits[N, K]). Target = predicted class
    unless given; layer = module to explain (default: the last conv stage, layer4).
    Batched Grad-CAM is exact because BN runs in eval mode."""
    model.eval()
    acts = {}
    layer = layer if layer is not None else model.cam_layer

    def fwd_hook(_, __, out):
        out.retain_grad()
        acts["a"] = out

    h = layer.register_forward_hook(fwd_hook)
    cams, logits_all = [], []
    try:
        for i in range(0, idx.numel(), bs):
            b = idx[i:i + bs]
            x = G.make_batch(X, b, crop, train=False).float()
            m = meta[b] if meta is not None else None
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = model(x, m)
                t = logits.argmax(1) if target is None else target[i:i + bs]
                logits.gather(1, t[:, None]).sum().backward()
            a, g = acts["a"], acts["a"].grad
            w = g.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * a).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=(crop, crop), mode="bilinear", align_corners=False)[:, 0]
            cam = cam / cam.flatten(1).amax(1).clamp_min(1e-8)[:, None, None]
            cams.append(cam.detach().cpu())
            logits_all.append(logits.detach().float().cpu())
    finally:
        h.remove()
    return torch.cat(cams).numpy(), torch.cat(logits_all).numpy()


def center_prior(N, H, W, s=0.25):
    """A CAM that ignores the image and just looks at the centre (isotropic Gaussian,
    sigma = s * H). Lesions are centred in HAM10000, so a real CAM must beat this."""
    yy, xx = np.mgrid[0:H, 0:W]
    g = np.exp(-(((yy - (H - 1) / 2) ** 2 + (xx - (W - 1) / 2) ** 2) / (2 * (s * H) ** 2))).astype(np.float32)
    return np.broadcast_to(g / g.max(), (N, H, W))


def center_crop_masks(masks, crop):
    S = masks.shape[1]
    o = (S - crop) // 2
    return masks[:, o:o + crop, o:o + crop]


def focus_metrics(cams, masks):
    """Per-image lesion-focus statistics.

    energy_in_lesion: share of CAM mass inside the expert mask
    lift:             energy_in_lesion / lesion area share (1 = no preference)
    pointing_hit:     CAM maximum falls inside the mask
    corner_energy:    share of CAM mass outside the inscribed circle (dark vignette corners);
                      a uniform map would give 1 - pi/4 = 0.215"""
    N, H, W = cams.shape
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt((yy - (H - 1) / 2) ** 2 + (xx - (W - 1) / 2) ** 2)
    corner = (r > H / 2).astype(np.float32)
    m = masks.astype(np.float32)
    tot = cams.reshape(N, -1).sum(1) + 1e-8
    e_in = (cams * m).reshape(N, -1).sum(1) / tot
    area = m.reshape(N, -1).mean(1)
    flat_arg = cams.reshape(N, -1).argmax(1)
    hit = m.reshape(N, -1)[np.arange(N), flat_arg] > 0
    e_corner = (cams * corner).reshape(N, -1).sum(1) / tot
    valid = area > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = np.where(valid, e_in / np.maximum(area, 1e-8), np.nan)
    return dict(energy_in_lesion=e_in, lesion_area=area, lift=lift, pointing_hit=hit,
                corner_energy=e_corner, valid=valid)


def summarize_focus(fm):
    v = fm["valid"]
    return dict(
        n=int(v.sum()),
        energy_in_lesion=float(np.mean(fm["energy_in_lesion"][v])),
        lesion_area=float(np.mean(fm["lesion_area"][v])),
        lift=float(np.nanmedian(fm["lift"][v])),
        pointing_game=float(np.mean(fm["pointing_hit"][v])),
        corner_energy=float(np.mean(fm["corner_energy"])),
        corner_uniform=float(1 - np.pi / 4),
    )
