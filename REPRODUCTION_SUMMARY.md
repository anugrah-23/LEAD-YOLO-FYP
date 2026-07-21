# LEAD-YOLO — SSDD / HRSID / SAR-Ship Reproduction & Codebase Guide

> Final-year project: reproducing the SAR ship-detection results of **LEAD-YOLO** (a YOLOv5 fork)
> on a **CPU-only Windows laptop** (no NVIDIA GPU), and documenting how the code works.
>
> Repo: `C:\Users\vanug\LEAD-YOLO` · Date reproduced: 2026-06-19
> Results (mAP@0.5): **SSDD 98.3 · HRSID 90.7 · SAR-Ship 97.5** — all three match the paper.

---

## 0. TL;DR

- **All three datasets reproduced on CPU**, each matching the authors' own logged numbers:
  **SSDD 0.983 · HRSID 0.907 · SAR-Ship 0.975** (mAP@0.5).
- The paper's headline claim for SSDD (**mAP@0.5 ≈ 98.1**) was **reproduced on CPU: 98.3**.
- The model in `weights/lead_yolo_ssdd.pt` is the full LEAD-YOLO architecture
  **`YOLOv5s-FasterNet + RFCBAMConv + C3_CA`** — 3,131,478 params, 6.0 GFLOPs.
- LEAD-YOLO's point is **being lightweight** (≈7.0M → 3.13M params, ~55% fewer) while keeping
  accuracy essentially equal to baseline YOLOv5s — *not* beating it on raw mAP.
- Only one real extra dependency was needed beyond `requirements.txt`: **`timm`**.
- numpy 2.x worked fine for evaluation. Pillow 12 only broke the preview-image plotting
  (cosmetic) — fixed with a one-line change in `utils/plots.py`.

---

## 1. How to reproduce (exact steps)

### 1.1 Environment (already done)
```bash
# from C:\Users\vanug\LEAD-YOLO
python -m venv venv
venv/Scripts/python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
venv/Scripts/python.exe -m pip install -r requirements.txt
venv/Scripts/python.exe -m pip install "setuptools<81"   # fixes missing pkg_resources
venv/Scripts/python.exe -m pip install timm              # LEAD-YOLO backbone needs this
```

### 1.2 Dataset (already prepared in `data/SSDD`)
SSDD was converted to YOLO format using the **standard split** (test = image index ending in 1 or 9):
```
data/SSDD/images/{train,test}/   # 928 train + 232 test JPGs
data/SSDD/labels/{train,test}/   # one .txt per image:  <class> <cx> <cy> <w> <h>  (normalized)
```
Only the **test** split (232 images, 546 ship instances) is used for evaluation.
`data/SSDD.yaml` points `val:` and `test:` at `images/test`.

### 1.3 Run the evaluation
```bash
# SSDD
venv/Scripts/python.exe val.py --data data/SSDD.yaml     --weights weights/lead_yolo_ssdd.pt    --img 640 --task test
# HRSID      (test split = images/val, 1962 images)
venv/Scripts/python.exe val.py --data data/HRSID.yaml    --weights weights/lead_yolo_hrsid.pt   --img 640 --task test
# SAR-Ship   (test split = images/val, 11919 images — ~20 min on CPU)
venv/Scripts/python.exe val.py --data data/SAR-ship.yaml --weights weights/lead_yolo_sarship.pt --img 640 --task test
```
> The HRSID/SAR-Ship LEAD-YOLO weights are not in `weights/` by default — they ship inside
> `experiment results/yolov5s-FasterNet+RFCBAMConv+C3_CA(<dataset>)/weights/best.pt`. They were
> copied to clean filenames (`lead_yolo_hrsid.pt`, `lead_yolo_sarship.pt`) because parentheses/`+`
> in the original paths break the CLI. Both `HRSID.yaml` and `SAR-ship.yaml` set `test: images/val`.

### 1.4 Observed CLI output
```
YOLOv5s-FasterNet+RFCBAMConv+C3_CA summary: 263 layers, 3,131,478 parameters, 0 gradients, 6.0 GFLOPs
test: Scanning data/SSDD/labels/test... 232 images, 0 backgrounds, 0 corrupt

           Class     Images  Instances        P        R    mAP50   mAP50-95
             all        232        546    0.963    0.950    0.983      0.684

Speed: 1.7ms pre-process, 71.8ms inference, 1.1ms NMS per image
Results saved to runs\val\yolov5s+mobilenetv3(SSDD)
```
> **Note on the folder name:** `runs\val\yolov5s+mobilenetv3(SSDD)` is just a stale default
> `name=` baked into this fork's `val.py` argparse — it has nothing to do with the architecture.
> The real architecture is read from the `.pt` file and printed in the "summary" line above.

---

## 2. Results & comparison with the paper

### 2.1 Reproduction vs. paper — all three datasets
LEAD-YOLO = `YOLOv5s-FasterNet+RFCBAMConv+C3_CA` (3,131,478 params for all three).
"This CPU run" = the `val.py` output on this laptop; "Authors' logged" = final epoch of the
matching `experiment results/.../results.csv`.

| Dataset | Test images / instances | This CPU run mAP@0.5 | Authors' logged mAP@0.5 | mAP@0.5:0.95 (run / logged) | P (run) | R (run) | Match? |
|---|---|---|---|---|---|---|---|
| **SSDD** | 232 / 546 | **0.983** | 0.9837 | 0.684 / 0.6763 | 0.963 | 0.950 | ✅ |
| **HRSID** | 1962 / 5922 | **0.907** | 0.9066 | 0.627 / 0.6268 | 0.919 | 0.814 | ✅ |
| **SAR-Ship** | 11919 / 15350 | **0.975** | 0.9755 | 0.658 / 0.6581 | 0.943 | 0.949 | ✅ |

Verdict: **all three reproduced.** Every dataset matches the authors' own logged value to within
≈0.001 mAP. For SSDD the paper's stated headline is 98.1; our 98.3 sits right on the authors'
logged 98.37 and within 0.2 of the text value — the 98.1-vs-98.37 gap is the usual
"value quoted in text vs. final checkpoint" rounding, not a setup discrepancy. HRSID is lower
across the board (≈90.7) because it contains many harder inshore/near-shore scenes — this is
expected and consistent with the paper.

### 2.2 What the paper published
The paper reports results on **three SAR datasets** and ships its evidence in the repo:
- Figures: `README-LEADYOLO/Detection_methods.png`, `backbone_comparision.png`, `ablation_studies.png`
- Raw training logs: `experiment results/<model>(<dataset>)/results.csv` (one row per epoch, last row = final)

**LEAD-YOLO (FasterNet+RFCBAMConv+C3_CA) across all three datasets** (authors' final-epoch logs):

| Dataset | mAP@0.5 | mAP@0.5:0.95 | P | R |
|---|---|---|---|---|
| SSDD | 98.37 | 67.63 | 97.17 | 95.06 |
| SAR-Ship | 97.55 | 65.81 | 94.35 | 94.91 |
| HRSID | 90.66 | 62.68 | 91.91 | 81.36 |

**Ablation study on SSDD** (the four steps in `ablation_studies.png`):

| Configuration | mAP@0.5 | Approx. Params |
|---|---|---|
| YOLOv5s (baseline) | 98.46 | ~7.0M |
| + FasterNet (backbone swap) | 97.82 | ~3.6M |
| + FasterNet + RFCBAMConv | 97.82 | ~3.6M |
| + FasterNet + RFCBAMConv + C3_CA = **LEAD-YOLO** | **98.37** | **3.13M** |

**Backbone comparison on SSDD** (`backbone_comparision.png`):

| Backbone | mAP@0.5 |
|---|---|
| MobileNetV3 | 98.57 |
| CSPDarknet53 (stock yolov5s) | 98.46 |
| GhostNetV2 | 98.24 |
| FasterNet | 97.82 |
| EfficientNet | 97.04 |
| ShuffleNetV2 | 96.94 |

**Interpretation:** raw mAP barely moves (baseline yolov5s is even marginally higher). The
contribution is the **~55% parameter cut** at near-equal accuracy — i.e. an efficient/lightweight
detector. That is exactly what the `Detection_methods.png` radar chart shows (P/R/F1/AP equal,
Params much smaller).

> FPS columns in the paper were measured on GPU — ignore the CPU `FPS:` line printed here.

---

## 3. How the code works (walkthrough)

### 3.1 Repository map (what lives where)
```
LEAD-YOLO/
├─ val.py                 # ← EVALUATION entry point (what we run)
├─ train.py               # training entry point
├─ detect.py              # run inference on images/video
├─ export.py              # export weights to ONNX/TF/etc.
├─ data/
│  ├─ SSDD.yaml           # dataset config: paths + classes (nc=1, 'ship')
│  └─ SSDD/               # the converted dataset (images/ + labels/, train/test)
├─ models/
│  ├─ LEAD-YOLO.yaml      # ← the architecture definition for the final model
│  ├─ common.py           # ALL layer/block definitions (incl. custom LEAD-YOLO modules)
│  ├─ yolo.py             # parses a model .yaml into an nn.Module; Detect head; DetectionModel
│  ├─ experimental.py     # attempt_load() — loads .pt weights
│  └─ yolov5s*.yaml, *+*.yaml   # the other ablation/backbone variants
├─ utils/
│  ├─ dataloaders.py      # LoadImagesAndLabels dataset + caching (the test.cache files)
│  ├─ general.py          # non_max_suppression, scale_boxes, xywh2xyxy, logging, etc.
│  ├─ metrics.py          # ap_per_class, box_iou, ConfusionMatrix  ← computes mAP
│  ├─ plots.py            # draws val_batch*.jpg previews (the Pillow fix lives here)
│  └─ torch_utils.py      # device selection, model fusing, profiling
├─ weights/
│  └─ lead_yolo_ssdd.pt   # trained LEAD-YOLO weights for SSDD
└─ experiment results/    # authors' per-model/per-dataset training logs + curve PNGs
```

### 3.2 The evaluation pipeline — `val.py`, step by step
`val.py` → `run()` (starts ~line 105). What happens, in order:

1. **Load model** — `DetectMultiBackend(weights, device)` (`models/common.py`) wraps
   `attempt_load()` from `models/experimental.py`, which `torch.load`s `lead_yolo_ssdd.pt` onto
   CPU. `model.fuse()` merges Conv+BatchNorm for faster inference → prints the
   "Fusing layers... / ...summary: 263 layers, 3,131,478 parameters" line.
2. **Build dataloader** — `create_dataloader()` (`utils/dataloaders.py`) reads `data/SSDD.yaml`,
   finds `images/test`, derives label paths by swapping `images`→`labels` and `.jpg`→`.txt`,
   and builds/loads `labels/test.cache`. Images are letterboxed to 640 and batched (batch=32 → 8 batches for 232 images).
3. **Per-batch loop** (`val.py:206`):
   - `dt[0]` preprocess: `im = im.float() / 255` (uint8 → 0–1).  (`val.py:208-214`)
   - `dt[1]` inference: `preds = model(im)` → raw box/obj/cls predictions at 3 scales. (`val.py:218`)
   - `dt[2]` **NMS**: `non_max_suppression(preds, conf_thres=0.001, iou_thres=0.6, max_det=300)`
     (`val.py:227-234`) filters/merges overlapping boxes.
4. **Per-image metric accumulation** (`val.py:237-265`):
   - Predicted boxes are rescaled to the original image size with `scale_boxes()`.
   - `process_batch()` (`val.py:79`) matches predictions to ground-truth boxes across **10 IoU
     thresholds 0.50→0.95** using `box_iou`; produces a `correct` boolean matrix (TP table).
   - Each image appends `(correct, conf, pred_class, true_class)` to `stats`.
5. **Compute metrics** (`val.py:281-291`): stack `stats`, call
   `ap_per_class()` (`utils/metrics.py`) which sorts by confidence, builds the
   precision–recall curve, integrates it → **AP per IoU**. Column 0 is **mAP@0.5**;
   the mean over all 10 thresholds is **mAP@0.5:0.95**. The `all` row is printed.
6. **Speed/FPS** (`val.py:300-306`): averages the three `Profile` timers per image.

So the number you care about — **mAP@0.5 = 0.983** — comes out of
`ap_per_class()` (`utils/metrics.py`) and is printed at `val.py:291`.

### 3.3 The architecture — `models/LEAD-YOLO.yaml`
A YOLOv5 model is defined as a list of `[from, number, module, args]` rows; `models/yolo.py`
(`parse_model()`) instantiates each row by name from `models/common.py`. The LEAD-YOLO definition:

**Backbone (feature extraction)** — FasterNet, the lightweight part:
- `PatchEmbed_FasterNet` / `PatchMerging_FasterNet` — downsampling stem/stages (replace YOLOv5's
  Conv stem). These are what make the model small.
- `BasicStage` — FasterNet's core block (uses **partial convolution**, computing on a subset of
  channels → fewer FLOPs).
- `SPPF` — spatial pyramid pooling (kept from stock YOLOv5).

**Head (multi-scale detection / PAN-FPN)** — where the two novel modules live:
- `RFCBAMConv` — **Receptive-Field Convolutional Block Attention** convolution. Replaces the plain
  head convs; adds receptive-field-aware spatial+channel attention.
- `C3_CA` — the YOLOv5 `C3` block with **Coordinate Attention** injected. Replaces stock `C3`.
- `nn.Upsample` + `Concat` — the usual feature-pyramid up/down paths fusing P3/P4/P5.
- `Detect` (`models/yolo.py`) — final 1×1 convs producing per-anchor `(x,y,w,h,obj,cls)` at three
  scales: P3/8 (small ships), P4/16 (medium), P5/32 (large).

Mapping to the ablation table: **FasterNet** = backbone rows, **+RFCBAMConv** and **+C3_CA** = the
two head module swaps. Stacking all three = LEAD-YOLO.

### 3.4 Data format
- Each label file `labels/test/000001.txt` has one line per ship:
  `0 0.583333 0.301342 0.115385 0.305470` = `class cx cy w h`, all normalized to [0,1].
- `class` is always `0` (single class `ship`, `nc: 1` in `SSDD.yaml`).
- Image↔label pairing is by filename stem; the dataloader auto-derives label paths from image
  paths, so the `images/` and `labels/` trees must mirror each other.

---

## 4. Fixes applied to make the modern stack work

| Problem | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: pkg_resources` | setuptools ≥81 removed it | `pip install "setuptools<81"` |
| `ModuleNotFoundError: timm` | LEAD-YOLO backbone imports `timm` (SqueezeExcite/EfficientNet blocks) | `pip install timm` |
| CLI broke on weight filename | parentheses in `lead_yolo(ssdd).pt` | renamed → `lead_yolo_ssdd.pt` |
| `'FreeTypeFont' object has no attribute 'getsize'` | Pillow 12 removed `getsize` | `utils/plots.py:91` → use `getbbox` (cosmetic only; did **not** affect metrics) |

numpy 2.2.6 and Pillow 12.2.0 were otherwise fine for evaluation — no pinning needed.

### `utils/plots.py` change (line ~91)
```python
# before (broken on Pillow ≥10):
w, h = self.font.getsize(label)
# after:
_, _, w, h = self.font.getbbox(label)
```

---

## 5. Gotchas / notes for next time
- `device=` empty in the val args means "auto" → resolves to **CPU** here (no CUDA). Correct.
- `conf_thres=0.001` (very low) is intentional for mAP computation — it is **not** the threshold
  you'd use for actual detection/visualization (`detect.py` uses ~0.25).
- The `test.cache` / `test.cache.npy` files speed up label scanning; a "Cache directory is not
  writeable" warning on re-runs is harmless (the cache already exists).
- The FasterNet/timm `FutureWarning` and `pkg_resources` `UserWarning` lines are noise; ignore.

---

## 6. Project status & next steps
- ✅ **LEAD-YOLO fully reproduced on this laptop (CPU): SSDD, HRSID, and SAR-Ship all match.**
- The other three repos (**R-Sparse R-CNN, Sparse-R-CNN-OBB, jasonmanesis**) are Detectron2-based
  with custom CUDA ops → need an NVIDIA GPU → run on **Colab/Kaggle**, not this machine.
