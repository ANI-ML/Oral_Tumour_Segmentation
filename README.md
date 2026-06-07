# Oral Tumour Segmentation

Detection and segmentation of canine/feline **oral tumours** from clinical photographs,
plus a controlled study of how training-time data augmentation affects YOLO26 detection
performance on a small veterinary dataset.

> ⚠️ **Clinical data notice.** This repository contains real veterinary clinical
> photographs (`Tumour_Photos/`, `work/images/`) and notebooks whose cell outputs embed
> those images. Treat the contents as confidential clinical material and ensure use
> complies with your client-consent and data-handling obligations.

## Contents

| Path | What it is |
|------|------------|
| `OTB_V1.ipynb` | End-to-end pipeline: image ingest (incl. HEIC), Label Studio annotation, YOLO export, 5-fold CV training, MedSAM3 zero-shot baseline. |
| `OTB_YOLO26s.ipynb` | **Augmentation ablation** for YOLO26s (this repo's headline experiment — see below). |
| `Tumour_Photos/` | Raw source photographs (JPEG/JPG + HEIC). |
| `work/images/` | Normalised images (EXIF-rotated, downscaled ≤1600 px JPEGs). |
| `work/annotations/` | Annotation + prediction JSON (`bbox_annotations.json`, `seg_annotations.json`, `classes.json`, OOF predictions, ablation results). |
| `work/yolo_detect/`, `work/yolo_segment/` | YOLO-format datasets generated from the annotations. |
| `work/runs/`, `work/runs_yolo26s/` | Training run artifacts and model weights (`best.pt` / `last.pt`). |
| `work/labelstudio/`, `work/labelstudio_export.json` | Label Studio project state and the exported annotations. |

> **`*.pt` weights are not in this repo** (excluded via `.gitignore` to keep it small).
> See [Model weights](#model-weights) below for how to obtain/regenerate them.

## Dataset

- ~102 clinical images (86 JPEG/JPG + 16 iPhone HEIC).
- **Multi-class**, data-driven from the Label Studio labels — the current run covers
  `Tumour`, `Tooth`, `Tongue`, `Glove`, `Tube`. Classes are read from
  `work/annotations/classes.json` — not hardcoded.
- Box format `[x1, y1, x2, y2, cls]`; segmentation polygons `{"cls": i, "points": [...]}`.
- Predictions `[x1, y1, x2, y2, conf, cls]`.

## The augmentation ablation (`OTB_YOLO26s.ipynb`)

Two conditions over identical model / image size / folds, with the **same seeded fold
splits**, so the augmentation pipeline is the only variable:

- **A — `noaug`**: all augmentation knobs zeroed (plain fine-tune).
- **B — `transforms`**: the full augmentation pipeline enabled.

**Setup:** `yolo26s.pt` (NMS-free / end-to-end, `end2end=True`), `imgsz=1280`,
`epochs=150`, `batch=8`, 5-fold CV + out-of-fold (OOF) predictions per condition,
TTA off at eval for a fair comparison.

**Outputs:** per-condition OOF at `work/annotations/oof_{noaug,transforms}.json`,
a results table + bar chart (overall and per-class mAP) saved to
`work/annotations/yolo26s_ablation_results.json`, final models at
`work/runs_yolo26s/final/final_{label}/weights/best.pt`, and a class-aware overlap
viewer for qualitative inspection.

### Results (current run)

Out-of-fold metrics aggregated across the 5-fold CV (`work/annotations/yolo26s_ablation_results.json`).
Enabling the augmentation pipeline improves overall detection (**+8.2 pts mAP@0.5**,
**+4.2 pts mAP@0.5:0.95**) and the headline `Tumour` class in particular.

| Metric | `noaug` | `transforms` |
|--------|--------:|-------------:|
| mAP@0.5 | 0.401 | **0.483** |
| mAP@0.5:0.95 | 0.211 | **0.253** |
| Precision | **0.598** | 0.579 |
| Recall | 0.389 | **0.438** |

Per-class mAP@0.5:0.95:

| Class | `noaug` | `transforms` |
|-------|--------:|-------------:|
| Tumour | 0.313 | **0.414** |
| Glove | 0.266 | **0.322** |
| Tongue | 0.214 | **0.248** |
| Tooth | 0.166 | **0.188** |
| Tube | 0.097 | 0.095 |

`transforms` wins overall and on every class except `Tube` (essentially flat). Note the
small dataset (~100 images) — absolute mAP is modest and per-class numbers for rarer
classes are noisy.

## MedSAM3 zero-shot baseline

`OTB_V1.ipynb` includes a text-prompted MedSAM3 box baseline (`facebook/sam3` +
public LoRA `lal-Joey/MedSAM3_v1`) as a reference point. Being out-of-distribution
(human-medical model on veterinary oral photos), it typically returns one coarse box
over the mouth rather than the annotated tumour boxes — expected, and not a SOTA target.

## Model weights

To keep the repository small, **no `.pt` files are committed** (they total ~1 GB).
There are two kinds, and both are easy to obtain locally:

### 1. Pretrained seeds (`yolo26s.pt`, `yolo11s.pt`, …)

These download automatically the first time `ultralytics` references them — no manual
step needed. If you prefer to fetch one explicitly:

```python
from ultralytics import YOLO
YOLO("yolo26s.pt")   # downloads to the working dir / ultralytics cache on first use
```

(Equivalent CLI: `yolo predict model=yolo26s.pt source=...` will also trigger the
download.) Requires `ultralytics >= 8.4`, which ships the `yolo26*` configs.

### 2. Trained run weights (`work/runs*/**/weights/best.pt`)

These are **outputs**, not inputs — they are produced by running the training notebooks:

- `OTB_YOLO26s.ipynb` writes the ablation models to
  `work/runs_yolo26s/final/final_{label}/weights/best.pt`.
- `OTB_V1.ipynb` writes its CV/final models under `work/runs/`.

Re-run the relevant notebook top-to-bottom to regenerate them. If you have a set of
pretrained run weights from a previous experiment, drop them back into the matching
`work/runs*/.../weights/` path before running inference cells.

## Environment

- Python 3.12, `ANIML_Research` conda env, PyTorch 2.5.1 + CUDA 12.1, RTX 4080.
- `ultralytics` ≥ 8.4 (8.4.57 verified — ships the `yolo26*` configs), `pillow-heif`
  for HEIC ingest, `transformers` 5.x (`Sam3Model`) for the MedSAM3 baseline.
- Annotation: Label Studio 1.23.0 in a separate `labelstudio` conda env (port 8080),
  served against `work/images`. Work is done from a Mac SSH-tunnelled into a remote
  Windows host, so annotation is browser-based.

## Reproducing

1. Open `OTB_V1.ipynb` to ingest/normalise images and annotate in Label Studio, then
   export to `work/labelstudio_export.json` and run the importer cell.
2. Open `OTB_YOLO26s.ipynb` and run top-to-bottom for the augmentation ablation.
   (It reuses the shared annotations; it does not re-run ingest/annotation.)

## Authors

ANI-ML — Christopher Pinard.
