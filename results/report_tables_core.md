
### main: configs (mean ± std over seeds)

| Config | A | B | C | Val BMA | Test BMA | Macro-F1 | AUROC | Mel sens | ECE | Ext BMA | Ext unseen-site BMA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 000 | CE | — | — | 0.712 ± 0.012 | 0.686 ± 0.021 | 0.685 ± 0.024 | 0.959 ± 0.004 | 0.510 ± 0.074 | 0.064 ± 0.005 | 0.640 ± 0.012 | 0.546 ± 0.035 |
| 100 | LA | — | — | 0.750 ± 0.007 | 0.726 ± 0.040 | 0.625 ± 0.008 | 0.953 ± 0.002 | 0.665 ± 0.006 | 0.086 ± 0.006 | 0.681 ± 0.022 | 0.618 ± 0.036 |
| 010 | CE | ✓ | — | 0.725 ± 0.013 | 0.681 ± 0.008 | 0.694 ± 0.023 | 0.963 ± 0.005 | 0.497 ± 0.026 | 0.062 ± 0.004 | 0.608 ± 0.006 | 0.521 ± 0.057 |
| 001 | CE | — | ✓ | 0.720 ± 0.002 | 0.675 ± 0.011 | 0.704 ± 0.013 | 0.959 ± 0.001 | 0.484 ± 0.039 | 0.067 ± 0.004 | 0.625 ± 0.009 | 0.611 ± 0.016 |
| 110 | LA | ✓ | — | 0.769 ± 0.018 | 0.738 ± 0.017 | 0.640 ± 0.022 | 0.960 ± 0.001 | 0.606 ± 0.056 | 0.077 ± 0.008 | 0.691 ± 0.015 | 0.633 ± 0.008 |
| 101 | LA | — | ✓ | 0.756 ± 0.014 | 0.711 ± 0.019 | 0.602 ± 0.028 | 0.945 ± 0.009 | 0.585 ± 0.061 | 0.099 ± 0.005 | 0.683 ± 0.027 | 0.659 ± 0.027 |
| 011 | CE | ✓ | ✓ | 0.723 ± 0.012 | 0.662 ± 0.016 | 0.684 ± 0.010 | 0.961 ± 0.002 | 0.514 ± 0.070 | 0.065 ± 0.002 | 0.629 ± 0.013 | 0.542 ± 0.029 |
| 111 | LA | ✓ | ✓ | 0.771 ± 0.005 | 0.721 ± 0.014 | 0.636 ± 0.017 | 0.955 ± 0.003 | 0.649 ± 0.030 | 0.083 ± 0.002 | 0.694 ± 0.013 | 0.618 ± 0.053 |

best by val: 111

### main: factorial effects

| Term | test_bma | test_macro_f1 | test_macro_auroc | test_mel_sens | test_ece | ext_bma | best_val_bma |
|---|---|---|---|---|---|---|---|
| A | +4.84 | -6.59 | -0.73 | +12.53 | +2.16 | +6.20 | +4.17 |
| B | +0.08 | +0.94 | +0.59 | +0.59 | -0.72 | -0.15 | +1.24 |
| C | -1.54 | -0.46 | -0.36 | -1.13 | +0.59 | +0.24 | +0.36 |
| AxB | +1.00 | +1.47 | +0.29 | -0.27 | -0.51 | +1.23 | +0.44 |
| AxC | -0.06 | -0.89 | -0.30 | -0.70 | +0.33 | -0.04 | +0.07 |
| BxC | -0.26 | -0.24 | +0.05 | +4.14 | -0.20 | +0.93 | -0.30 |
| AxBxC | +0.14 | +1.19 | +0.12 | +1.99 | -0.17 | -0.87 | +0.15 |

### main: ANOVA test_bma

| Term | F | p | partial eta2 |
|---|---|---|---|
| A | 33.75 | 0.0000 | 0.678 |
| B | 0.01 | 0.9259 | 0.001 |
| C | 3.42 | 0.0828 | 0.176 |
| AxB | 1.45 | 0.2464 | 0.083 |
| AxC | 0.00 | 0.9453 | 0.000 |
| BxC | 0.10 | 0.7586 | 0.006 |
| AxBxC | 0.03 | 0.8726 | 0.002 |

ext ANOVA p: {'A': 0.0, 'B': 0.8158, 'C': 0.7219, 'AxB': 0.0789, 'AxC': 0.9476, 'BxC': 0.176, 'AxBxC': 0.2007}

### main: bootstrap (test)

- 000: 0.6858 [0.6302, 0.7459]
- 001: 0.6750 [0.6195, 0.7388]
- 010: 0.6805 [0.6248, 0.7520]
- 011: 0.6618 [0.6025, 0.7370]
- 100: 0.7261 [0.6791, 0.7818]
- 101: 0.7114 [0.6507, 0.7690]
- 110: 0.7382 [0.6975, 0.7850]
- 111: 0.7209 [0.6703, 0.7723]
- paired 100-000: +0.0403 [+0.0151, +0.0706] p=0.0040
- paired 010-000: -0.0053 [-0.0320, +0.0256] p=0.7752
- paired 001-000: -0.0109 [-0.0300, +0.0089] p=0.2857
- paired 111-000: +0.0351 [+0.0056, +0.0599] p=0.0260
- paired main_A: +0.0484 [+0.0217, +0.0683] p=0.0020
- paired main_B: +0.0008 [-0.0203, +0.0223] p=0.9151
- paired main_C: -0.0154 [-0.0371, +0.0050] p=0.1658

### main: bootstrap (ext)

- paired 100-000: +0.0414 [+0.0197, +0.0661] p=0.0020
- paired 010-000: -0.0318 [-0.0565, -0.0104] p=0.0120
- paired 001-000: -0.0152 [-0.0424, +0.0106] p=0.2557
- paired 111-000: +0.0541 [+0.0279, +0.0839] p=0.0020
- paired main_A: +0.0620 [+0.0449, +0.0797] p=0.0020
- paired main_B: -0.0015 [-0.0181, +0.0129] p=0.8472
- paired main_C: +0.0024 [-0.0151, +0.0207] p=0.7473
- unseen site main C: {'delta': 0.027862514156026807, 'ci': [-0.0014556806357507858, 0.056921929969379295], 'p': 0.07192807192807193}
- unseen site effects: {'A': 0.0767, 'B': -0.03, 'C': 0.0279, 'AxB': 0.017, 'AxC': -0.0148, 'BxC': -0.0253, 'AxBxC': -0.0028}

### main: per-class recall effects (pp)

| Factor | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| A | +6.4 | +1.8 | +3.2 | +18.2 | +12.5 | -12.4 | +4.2 |
| B | -4.6 | +0.8 | +0.1 | +0.0 | +0.6 | +2.0 | +1.6 |
| C | -7.7 | -0.6 | -0.6 | -1.5 | -1.1 | -0.9 | +1.6 |

### main: TTA

- 000: 0.6858 -> 0.6815 (-0.0043, CI [-0.0225,+0.0166], p=0.727)
- 001: 0.6750 -> 0.6693 (-0.0057, CI [-0.0257,+0.0133], p=0.525)
- 010: 0.6805 -> 0.6715 (-0.0090, CI [-0.0258,+0.0081], p=0.344)
- 011: 0.6618 -> 0.6650 (+0.0033, CI [-0.0096,+0.0163], p=0.539)
- 100: 0.7261 -> 0.7397 (+0.0136, CI [-0.0031,+0.0314], p=0.142)
- 101: 0.7114 -> 0.7308 (+0.0195, CI [+0.0056,+0.0345], p=0.010)
- 110: 0.7382 -> 0.7351 (-0.0030, CI [-0.0190,+0.0148], p=0.813)
- 111: 0.7209 -> 0.7287 (+0.0078, CI [-0.0110,+0.0262], p=0.374)

### main: subgroups (test)

- 000: histo 0.574 non-histo 0.876 | src {rosendahl: 0.544, vidir_modern: 0.678, vidir_molemax: 0.714, vienna_dias: 0.546} | mel<50 0.378 (n=37) mel>=50 0.551 | akiec<60 0.667 akiec>=60 0.591 | age acc {0-30: 0.887, 30-45: 0.879, 45-60: 0.858, 60-75: 0.730, 75-: 0.738}
- 001: histo 0.567 non-histo 0.893 | src {rosendahl: 0.501, vidir_modern: 0.730, vidir_molemax: 0.759, vienna_dias: 0.562} | mel<50 0.324 (n=37) mel>=50 0.534 | akiec<60 0.476 akiec>=60 0.495 | age acc {0-30: 0.883, 30-45: 0.906, 45-60: 0.866, 60-75: 0.732, 75-: 0.736}
- 010: histo 0.585 non-histo 0.880 | src {rosendahl: 0.544, vidir_modern: 0.668, vidir_molemax: 0.824, vienna_dias: 0.794} | mel<50 0.333 (n=37) mel>=50 0.548 | akiec<60 0.476 akiec>=60 0.559 | age acc {0-30: 0.904, 30-45: 0.912, 45-60: 0.866, 60-75: 0.735, 75-: 0.758}
- 011: histo 0.561 non-histo 0.868 | src {rosendahl: 0.493, vidir_modern: 0.680, vidir_molemax: 0.790, vienna_dias: 0.573} | mel<50 0.252 (n=37) mel>=50 0.596 | akiec<60 0.524 akiec>=60 0.441 | age acc {0-30: 0.904, 30-45: 0.913, 45-60: 0.873, 60-75: 0.720, 75-: 0.721}
- 100: histo 0.625 non-histo 0.901 | src {rosendahl: 0.573, vidir_modern: 0.708, vidir_molemax: 0.816, vienna_dias: 0.651} | mel<50 0.613 (n=37) mel>=50 0.681 | akiec<60 0.619 akiec>=60 0.613 | age acc {0-30: 0.734, 30-45: 0.832, 45-60: 0.805, 60-75: 0.685, 75-: 0.760}
- 101: histo 0.560 non-histo 0.922 | src {rosendahl: 0.455, vidir_modern: 0.755, vidir_molemax: 0.798, vienna_dias: 0.687} | mel<50 0.514 (n=37) mel>=50 0.607 | akiec<60 0.619 akiec>=60 0.602 | age acc {0-30: 0.663, 30-45: 0.787, 45-60: 0.809, 60-75: 0.624, 75-: 0.707}
- 110: histo 0.676 non-histo 0.892 | src {rosendahl: 0.615, vidir_modern: 0.704, vidir_molemax: 0.804, vienna_dias: 0.762} | mel<50 0.414 (n=37) mel>=50 0.667 | akiec<60 0.524 akiec>=60 0.634 | age acc {0-30: 0.816, 30-45: 0.869, 45-60: 0.816, 60-75: 0.656, 75-: 0.749}
- 111: histo 0.602 non-histo 0.930 | src {rosendahl: 0.514, vidir_modern: 0.741, vidir_molemax: 0.833, vienna_dias: 0.706} | mel<50 0.450 (n=37) mel>=50 0.712 | akiec<60 0.619 akiec>=60 0.495 | age acc {0-30: 0.848, 30-45: 0.865, 45-60: 0.825, 60-75: 0.624, 75-: 0.707}

### main: subgroups (ext)

- 000: src {external: 0.546, rosendahl: 0.543, vidir_modern: 0.681, vidir_molemax: 0.654, vienna_dias: 0.696} histo 0.584
- 001: src {external: 0.611, rosendahl: 0.537, vidir_modern: 0.620, vidir_molemax: 0.660, vienna_dias: 0.830} histo 0.569
- 010: src {external: 0.521, rosendahl: 0.534, vidir_modern: 0.689, vidir_molemax: 0.638, vienna_dias: 0.563} histo 0.546
- 011: src {external: 0.542, rosendahl: 0.559, vidir_modern: 0.653, vidir_molemax: 0.661, vienna_dias: 0.963} histo 0.572
- 100: src {external: 0.618, rosendahl: 0.534, vidir_modern: 0.666, vidir_molemax: 0.742, vienna_dias: 0.807} histo 0.593
- 101: src {external: 0.659, rosendahl: 0.494, vidir_modern: 0.626, vidir_molemax: 0.652, vienna_dias: 0.919} histo 0.583
- 110: src {external: 0.633, rosendahl: 0.545, vidir_modern: 0.722, vidir_molemax: 0.710, vienna_dias: 0.674} histo 0.616
- 111: src {external: 0.618, rosendahl: 0.550, vidir_modern: 0.692, vidir_molemax: 0.744, vienna_dias: 0.904} histo 0.609

### main: confusion best / 000

confusion_000 BMA 0.690 acc 0.839 recall {'akiec': '0.58', 'bcc': '0.73', 'bkl': '0.63', 'df': '0.55', 'mel': '0.52', 'nv': '0.95', 'vasc': '0.88'}
confusion_best BMA 0.735 acc 0.786 recall {'akiec': '0.53', 'bcc': '0.79', 'bkl': '0.69', 'df': '0.73', 'mel': '0.66', 'nv': '0.83', 'vasc': '0.92'}
timing {'train_seconds_sum': 587.1615078449249, 'total_seconds_sum': 683.7065563201904, 'mean_img_per_s': 4520.409615340945}

### tuning

{
 "table": [
  {
   "lr": 0.0003,
   "epochs": 8,
   "val_bma": 0.6808203851950776,
   "val_bma_std": 0.03728014796323513,
   "best_epoch": 6.0,
   "n": 2
  },
  {
   "lr": 0.0003,
   "epochs": 12,
   "val_bma": 0.6989226571439482,
   "val_bma_std": 0.017413577264676128,
   "best_epoch": 9.0,
   "n": 2
  },
  {
   "lr": 0.0003,
   "epochs": 16,
   "val_bma": 0.7107436739621196,
   "val_bma_std": 0.010621675208956472,
   "best_epoch": 13.0,
   "n": 2
  },
  {
   "lr": 0.001,
   "epochs": 8,
   "val_bma": 0.7182774929199752,
   "val_bma_std": 0.009736862739280133,
   "best_epoch": 7.5,
   "n": 2
  },
  {
   "lr": 0.001,
   "epochs": 12,
   "val_bma": 0.710779797862267,
   "val_bma_std": 0.031543071106946936,
   "best_epoch": 11.5,
   "n": 2
  },
  {
   "lr": 0.001,
   "epochs": 16,
   "val_bma": 0.706702468360239,
   "val_bma_std": 0.02313289289603857,
   "best_epoch": 16.0,
   "n": 2
  },
  {
   "lr": 0.003,
   "epochs": 8,
   "val_bma": 0.6930126143877064,
   "val_bma_std": 0.0016495046424284978,
   "best_epoch": 8.0,
   "n": 2
  },
  {
   "lr": 0.003,
   "epochs": 12,
   "val_bma": 0.6999175505723969,
   "val_bma_std": 0.027463499167511417,
   "best_epoch": 11.5,
   "n": 2
  },
  {
   "lr": 0.003,
   "epochs": 16,
   "val_bma": 0.7185345573244271,
   "val_bma_std": 0.016763902189498952,
   "best_epoch": 15.0,
   "n": 2
  }
 ],
 "chosen": {
  "lr": 0.003,
  "epochs": 16
 }
}

### e2

[
 {
  "method": "CE (baseline, 000)",
  "bma": 0.6977654658901148,
  "macro_f1": 0.6610637435713977,
  "macro_auroc": 0.9550246543402706,
  "mel_sens": 0.5806451612903226,
  "ece": 0.05919555975703814,
  "acc": 0.8042609853528628,
  "nll": 0.5776053709588042,
  "rec_akiec": 0.7105263157894737,
  "rec_bcc": 0.7428571428571429,
  "rec_bkl": 0.5647668393782384,
  "rec_df": 0.5454545454545454,
  "rec_mel": 0.5806451612903226,
  "rec_nv": 0.8939544103072349,
  "rec_vasc": 0.8461538461538461,
  "ext_bma": 0.6495960880596728,
  "val_bma": 0.7116943656715815
 },
 {
  "method": "LA tau=1 (100)",
  "bma": 0.6836508116335837,
  "macro_f1": 0.6231353200804327,
  "macro_auroc": 0.9511267185007332,
  "mel_sens": 0.6580645161290323,
  "ece": 0.08671109581461599,
  "acc": 0.7762982689747004,
  "nll": 0.6813212509683426,
  "rec_akiec": 0.5526315789473685,
  "rec_bcc": 0.8142857142857143,
  "rec_bkl": 0.6113989637305699,
  "rec_df": 0.5454545454545454,
  "rec_mel": 0.6580645161290323,
  "rec_nv": 0.8344895936570862,
  "rec_vasc": 0.7692307692307693,
  "ext_bma": 0.6578327557959162,
  "val_bma": 0.7425942936248785
 },
 {
  "method": "balsamp",
  "bma": 0.7243242569658187,
  "macro_f1": 0.6878679669351848,
  "macro_auroc": 0.945619845798436,
  "mel_sens": 0.6838709677419355,
  "ece": 0.10343230708869171,
  "acc": 0.7636484687083888,
  "nll": 0.7021914620405888,
  "rec_akiec": 0.5526315789473685,
  "rec_bcc": 0.8142857142857143,
  "rec_bkl": 0.6632124352331606,
  "rec_df": 0.6363636363636364,
  "rec_mel": 0.6838709677419355,
  "rec_nv": 0.796828543111992,
  "rec_vasc": 0.9230769230769231,
  "ext_bma": 0.6279310936595753,
  "val_bma": 0.7299134402088522
 },
 {
  "method": "focal",
  "bma": 0.6410838895538914,
  "macro_f1": 0.6732319962182254,
  "macro_auroc": 0.9491114128501739,
  "mel_sens": 0.5161290322580645,
  "ece": 0.03386209142365181,
  "acc": 0.8262316910785619,
  "nll": 0.5588455587566646,
  "rec_akiec": 0.5,
  "rec_bcc": 0.7571428571428571,
  "rec_bkl": 0.5854922279792746,
  "rec_df": 0.45454545454545453,
  "rec_mel": 0.5161290322580645,
  "rec_nv": 0.9435084241823588,
  "rec_vasc": 0.7307692307692307,
  "ext_bma": 0.6221559846526838,
  "val_bma": 0.7035753827241557
 },
 {
  "method": "la_tau0.5",
  "bma": 0.7196831624121892,
  "macro_f1": 0.6750243872920993,
  "macro_auroc": 0.9521123540775083,
  "mel_sens": 0.5032258064516129,
  "ece": 0.06255195247892104,
  "acc": 0.8129161118508655,
  "nll": 0.591938039349408,
  "rec_akiec": 0.6578947368421053,
  "rec_bcc": 0.8142857142857143,
  "rec_bkl": 0.6424870466321243,
  "rec_df": 0.6363636363636364,
  "rec_mel": 0.5032258064516129,
  "rec_nv": 0.8989098116947473,
  "rec_vasc": 0.8846153846153846,
  "ext_bma": 0.6576005121717685,
  "val_bma": 0.7308414981086974
 },
 {
  "method": "la_tau1.5",
  "bma": 0.7163431901251617,
  "macro_f1": 0.5231712179442722,
  "macro_auroc": 0.9301935645119269,
  "mel_sens": 0.5935483870967742,
  "ece": 0.10683737357218431,
  "acc": 0.6684420772303595,
  "nll": 0.9669946209955659,
  "rec_akiec": 0.8421052631578947,
  "rec_bcc": 0.8,
  "rec_bkl": 0.5544041450777202,
  "rec_df": 0.5454545454545454,
  "rec_mel": 0.5935483870967742,
  "rec_nv": 0.6788899900891973,
  "rec_vasc": 1.0,
  "ext_bma": 0.6831135125879492,
  "val_bma": 0.7288826585463856
 },
 {
  "method": "wce",
  "bma": 0.7272930956537882,
  "macro_f1": 0.5854675820144034,
  "macro_auroc": 0.9414799770127674,
  "mel_sens": 0.6645161290322581,
  "ece": 0.10271282389966206,
  "acc": 0.6990679094540613,
  "nll": 0.7421266817840982,
  "rec_akiec": 0.6052631578947368,
  "rec_bcc": 0.8714285714285714,
  "rec_bkl": 0.5699481865284974,
  "rec_df": 0.8181818181818182,
  "rec_mel": 0.6645161290322581,
  "rec_nv": 0.7155599603567889,
  "rec_vasc": 0.8461538461538461,
  "ext_bma": 0.6552439432347329,
  "val_bma": 0.7393575638156964
 }
]

### e3

{
 "grouped": {
  "test_bma": 0.6858188906907857,
  "test_bma_std": 0.021498050556434622,
  "val_bma": 0.7121696010846942
 },
 "random": {
  "test_bma": 0.7294190329564988,
  "test_bma_std": 0.026865479098798384,
  "val_bma": 0.7248877599002439
 },
 "inflation": 0.04360014226571307,
 "leaked_fraction": 0.36593479707252163,
 "bma_leaked_images": 0.685216268534402,
 "bma_clean_images": 0.7616230626874926,
 "acc_leaked_images": 0.7800000000000001,
 "acc_clean_images": 0.9024134312696747
}

### budget

{
 "n_core_runs": 32,
 "core_train_minutes": 13.04791756073634,
 "core_total_minutes": 15.152961802482604,
 "per_run_seconds": 28.411803379654884,
 "sec_per_epoch": 1.5290528391487896,
 "img_per_s": 4520.45253793669,
 "device": "NVIDIA L4",
 "all_runs": 50,
 "all_gpu_minutes": 21.143915061155955
}

### wallclock

{
 "main_minutes": 11.4131902774175,
 "e2_minutes": 2.373729685942332,
 "e3_minutes": 1.385455890496572,
 "core_minutes": 15.172397863864898,
 "budget_minutes_a100": 15,
 "budget_minutes_t4": 30,
 "budget_minutes_used": 30.0,
 "within_budget": true,
 "gpu": "NVIDIA L4"
}

### speed_benchmark

{
 "128": {
  "000": {
   "sec_per_epoch": 1.4768903255462646,
   "img_per_s": 4680.103783226709,
   "total_seconds": 1.9049537181854248
  },
  "111": {
   "sec_per_epoch": 1.483938455581665,
   "img_per_s": 4657.8751120043435,
   "total_seconds": 1.9174227714538574
  }
 },
 "budget": {
  "sec_per_epoch": 1.4804143905639648,
  "est_core_minutes": 12.790780334472657,
  "budget_minutes": 30.0,
  "within_budget": true
 },
 "224": {
  "000": {
   "sec_per_epoch": 4.823974847793579,
   "img_per_s": 1432.8432917019572,
   "total_seconds": 5.72534441947937
  },
  "111": {
   "sec_per_epoch": 4.841231346130371,
   "img_per_s": 1427.7359427420895,
   "total_seconds": 5.730458498001099
  }
 }
}

### hparams

{
 "chosen": {
  "lr": 0.003,
  "epochs": 16
 },
 "wall_seconds": 359.54246854782104
}

### env

{
 "python": "3.13.16",
 "torch": "2.14.1+cu130",
 "cuda": "13.0",
 "cpus": 12,
 "gpu": "NVIDIA L4",
 "gpu_mem_gb": 22.0343017578125,
 "bf16": true,
 "ram_gb": 52.95807647705078,
 "torchvision": "0.29.1+cu130"
}

### preprocess_time

{
 "seconds": 62.084805727005005
}

### stage_status

{
 "env": {
  "ok": true,
  "seconds": 0.0015232563018798828
 },
 "prepare": {
  "ok": true,
  "seconds": 73.40937733650208
 },
 "eda": {
  "ok": true,
  "seconds": 64.5472457408905
 },
 "baselines": {
  "ok": true,
  "seconds": 473.6743850708008
 },
 "ctx": {
  "ok": true,
  "seconds": 0.11312246322631836
 },
 "benchmark": {
  "ok": true,
  "seconds": 54.268930435180664
 },
 "tuning": {
  "ok": true,
  "seconds": 359.56273770332336
 },
 "core": {
  "ok": true,
  "seconds": 910.3486459255219
 }
}

### baselines

- majority: val — test BMA 0.143 F1 0.115 AUROC 0.500 mel 0.000 ext 0.143 hp=None
- logreg|img|raw: val 0.540 test BMA 0.555 F1 0.383 AUROC 0.865 mel 0.426 ext 0.504 hp={'C': 10.0}
- rf|img|raw: val 0.398 test BMA 0.386 F1 0.409 AUROC 0.891 mel 0.355 ext 0.388 hp={'min_samples_leaf': 3, 'max_features': 0.3}
- lgbm|img|raw: val 0.504 test BMA 0.476 F1 0.483 AUROC 0.898 mel 0.465 ext 0.427 hp={'n_estimators': 300, 'learning_rate': 0.05, 'num_leaves': 15}
- logreg|img|cc: val 0.574 test BMA 0.524 F1 0.386 AUROC 0.863 mel 0.432 ext 0.481 hp={'C': 10.0}
- rf|img|cc: val 0.437 test BMA 0.377 F1 0.411 AUROC 0.887 mel 0.258 ext 0.390 hp={'min_samples_leaf': 3, 'max_features': 0.3}
- lgbm|img|cc: val 0.488 test BMA 0.465 F1 0.487 AUROC 0.901 mel 0.439 ext 0.430 hp={'n_estimators': 300, 'learning_rate': 0.05, 'num_leaves': 15}
- logreg|img+meta|raw: val 0.618 test BMA 0.519 F1 0.390 AUROC 0.880 mel 0.394 ext 0.435 hp={'C': 1.0}
- rf|img+meta|raw: val 0.436 test BMA 0.449 F1 0.478 AUROC 0.902 mel 0.426 ext 0.387 hp={'min_samples_leaf': 3, 'max_features': 0.3}
- lgbm|img+meta|raw: val 0.509 test BMA 0.506 F1 0.511 AUROC 0.912 mel 0.471 ext 0.438 hp={'n_estimators': 300, 'learning_rate': 0.05, 'num_leaves': 15}
- logreg|img+meta|cc: val 0.632 test BMA 0.508 F1 0.395 AUROC 0.871 mel 0.452 ext 0.452 hp={'C': 0.1}
- rf|img+meta|cc: val 0.453 test BMA 0.401 F1 0.439 AUROC 0.897 mel 0.297 ext 0.407 hp={'min_samples_leaf': 3, 'max_features': 0.3}
- lgbm|img+meta|cc: val 0.541 test BMA 0.494 F1 0.520 AUROC 0.914 mel 0.445 ext 0.437 hp={'n_estimators': 300, 'learning_rate': 0.05, 'num_leaves': 15}
- logreg|meta|-: val 0.339 test BMA 0.303 F1 0.169 AUROC 0.731 mel 0.084 ext 0.244 hp={'C': 0.01}
- lgbm|meta|-: val 0.349 test BMA 0.273 F1 0.187 AUROC 0.709 mel 0.084 ext 0.251 hp={'n_estimators': 300, 'learning_rate': 0.05, 'num_leaves': 15}
- meta_mlp|ce: test BMA 0.213 ± 0.007 ext 0.190
- meta_mlp|la: test BMA 0.355 ± 0.007 ext 0.285

### eda site probe

{
 "raw": {
  "bacc": 0.7786638665093946,
  "std": 0.011168752594591057
 },
 "raw_mean_rgb_by_source": {
  "R": {
   "rosendahl": 0.7422999739646912,
   "vidir_modern": 0.6935999989509583,
   "vidir_molemax": 0.8366000056266785,
   "vienna_dias": 0.7504000067710876
  },
  "G": {
   "rosendahl": 0.59170001745224,
   "vidir_modern": 0.5641999840736389,
   "vidir_molemax": 0.5048999786376953,
   "vienna_dias": 0.5440999865531921
  },
  "B": {
   "rosendahl": 0.6040999889373779,
   "vidir_modern": 0.6079999804496765,
   "vidir_molemax": 0.5210999846458435,
   "vienna_dias": 0.555899977684021
  }
 },
 "cc": {
  "bacc": 0.6209226615618555,
  "std": 0.010890055995343017
 },
 "cc_mean_rgb_by_source": {
  "R": {
   "rosendahl": 0.6640999913215637,
   "vidir_modern": 0.6398000121116638,
   "vidir_molemax": 0.6434000134468079,
   "vienna_dias": 0.6398000121116638
  },
  "G": {
   "rosendahl": 0.6396999955177307,
   "vidir_modern": 0.614300012588501,
   "vidir_molemax": 0.6060000061988831,
   "vienna_dias": 0.6115000247955322
  },
  "B": {
   "rosendahl": 0.6306999921798706,
   "vidir_modern": 0.6093000173568726,
   "vidir_molemax": 0.6011999845504761,
   "vienna_dias": 0.5927000045776367
  }
 },
 "chance": 0.25
}
global mean rgb {'raw': [0.7634999752044678, 0.5461000204086304, 0.5705000162124634], 'cc': [0.6467000246047974, 0.616599977016449, 0.6101999878883362]}
