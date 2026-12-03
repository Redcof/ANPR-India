# Indian Automatic Number Plate Recognition

This project provides a reproducible ANPR research pipeline for the supplied Indian
vehicle dataset. It separates plate detection, OCR, data analysis, evaluation,
and deployment concerns.

## Assignment coverage

| Requirement | Implementation |
|---|---|
| Dataset | Existing Indian OLX and Google image data under `data/` |
| Vehicle, plate, and OCR | YOLO vehicle/plate stages plus EasyOCR in `anpr/pipeline.py` |
| One-line/two-line plates | Geometry-assisted layout classification and separate result reporting |
| Training/testing | YOLO export and training scripts |
| Data analysis | `scripts/analyze_dataset.py` |
| Interactive data analysis | FiftyOne dataset, saved views, and App |
| Model architecture | Documented below and in `docs/` |
| Performance metrics | IoU, exact OCR match, character accuracy |
| Code quality | Modular package, type hints, docstrings, unittest cases |
| Deployment target | NVIDIA Jetson Orin NX / TensorRT export guidance |

## Project layout

The installable Python package lives under `src/anpr/`. Top-level `scripts/`
contains command-line workflows, `tests/` contains automated checks, and
`data/`, `datasets/`, and `reports/` hold input and generated artifacts.

## Dataset facts

The source README identifies a Kaggle Indian vehicle dataset. It contains 1,697
Pascal VOC XML annotations across the Google and state-wise subsets. The parser
resolves 1,696 images; `State-wise_OLX/MH/MH5.xml` has no resolved image file.
Its annotations name a complete plate string instead of conventional class names
such as `license_plate`.

Important limitations:

- The XML files contain plate boxes, not vehicle boxes. Vehicle detection therefore
  requires a separate vehicle dataset or generated weak labels.
- The current XML parser and split manifests retain one plate annotation per image.
  The evaluator's matcher supports multiple ground-truth records for an image, but
  multi-object XML annotations are not yet represented in the generated manifests.
- Layout is not labelled. `two_line` is a conservative aspect-ratio proxy
  (`width / height < 2.0`) and must be replaced with real labels for reliable work.
- Plate strings include typo-like values and duplicate OCR noise.
- Train/validation/test splitting is identity-based: each known plate string is
  assigned to only one split.

## Setup

Use `Python 3.10–3.12` for the FiftyOne dependency stack. Python 3.13+ is not supported by the pinned FiftyOne/ETA versions.

Create virtual environment with `conda` or `uv`

```bash
# using conda
conda create -n anpr-india python=3.12
conda activate anpr-india
pip install uv
```

```bash
# using uv
uv python install 3.12
uv venv --python 3.12
source .venv/bin/activate
```

```bash
# using python3.12
python3.12 -m venv .venv
source .venv/bin/activate
pip install uv
```

## Install dependencies

```bash
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .
python -m pip show fiftyone
```

Install and run the scripts from the project root.

Command-line status messages use Python's standard logging at `INFO` level and
are written to stderr; long-running work keeps its `tqdm` progress bars.

### FiftyOne import error on Python 3.15

FiftyOne 1.22.1 currently requires `voxel51-eta` 0.17, whose distribution
metadata omits the legacy `Author` field accessed by ETA at import time. This
project pins FiftyOne 1.19.0 with ETA 0.16.0, which retains that field. Use the
Python 3.12 environment above and reinstall requirements; do not try to repair
the current Python 3.15 environment by editing installed package files.

## Dataset analysis

```bash
python scripts/analyze_dataset.py \
  --data-dir data \
  --manifest-dir datasets/manifests \
  --output reports/dataset_analysis.json
```

The first run reads the Pascal VOC XML files, removes exact duplicate images,
creates identity-grouped `train.csv`, `val.csv`, and `test.csv` files, then
writes the analysis report. Each CSV stores relative image and source XML paths,
image dimensions, plate text, and bounding-box coordinates. Analysis also
creates absolute-target symlinks for retained images and their XML files under
`datasets/images/{train,val,test}`; this does not copy image data. `metadata.json`
records split counts and the number of duplicate images removed.
`duplicates.csv` records each excluded image and flags any plate-text or
bounding-box annotation differences from its retained identical image for
review.

Later analysis runs use the cached CSVs without scanning XML or hashing images
again, and restore any missing symlinks. Pass `--force` when source annotations
change and the manifests and split symlinks should be rebuilt. Existing
manifests created before source XML paths were recorded require one `--force`
run.

## FiftyOne data-driven workflow

FiftyOne provides the single analysis view for source data, splits, layouts,
ground-truth boxes, OCR outputs, and hard cases.

Create and persist the FiftyOne dataset:

```bash
python scripts/fiftyone_workflow.py create \
  --data-dir data \
  --manifest-dir datasets/manifests \
  --dataset-name india_anpr
```

FiftyOne creation reads the cached manifests. If the named FiftyOne dataset
already exists, it is reused rather than deleted and recreated. After rebuilding
the manifests with `--force`, use `--replace` to refresh an existing FiftyOne
dataset from those manifests.

Inspect dataset totals and split counts:

```bash
python scripts/fiftyone_workflow.py summary \
  --dataset-name india_anpr
```

Launch the interactive App:

```bash
python scripts/fiftyone_workflow.py app \
  --dataset-name india_anpr
```

After inference, attach predictions and hard-case tags:

```bash
python scripts/evaluate.py \
  --data-dir data \
  --manifest-dir datasets/manifests \
  --predictions reports/predictions.json \
  --fiftyone-dataset india_anpr \
  --output reports/evaluation.json
```

This adds OCR text, OCR confidence, exact-match status, character accuracy,
normalized predicted boxes, `hard_case` tags, and saved views for:

- missing predictions
- low-confidence OCR
- OCR mismatches
- one-line/two-line layout mismatches

Use the App filters for image metadata, aspect ratio, box area, split, layout,
confidence, and character accuracy. Tag selected samples as add-to-training or
data-review; those decisions can be reviewed and re-exported.

## Training and testing from FiftyOne

Export the curated FiftyOne splits directly to the YOLO layout:

```bash
python scripts/export_yolo.py \
  --fiftyone-dataset india_anpr \
  --output-dir datasets
```

The export uses the `ground_truth` field and `split` field in FiftyOne. Train and
test only after reviewing the exported split and excluding accidental duplicate
images:

```bash
python scripts/train.py \
  --data datasets/data.yaml \
  --model yolo26n.pt \
  --epochs 100
```

For a hard-case retraining loop:

1. Run test inference and attach predictions to FiftyOne.
2. Open the `india_anpr_hard_cases` saved view.
3. Correct labels or remove invalid samples.
4. Tag useful corrected samples with `add_to_training`.
5. Re-export a reviewable dataset and retrain.

## YOLO plate export

```bash
python scripts/export_yolo.py \
  --data-dir data \
  --manifest-dir datasets/manifests \
  --output-dir datasets
```

The exporter reads the cached CSV splits, preserves relative source subfolders,
and writes YOLO labels and `datasets/data.yaml`. Images are the absolute
symlinks created during analysis, so this step does not make image copies or
rescan XML.
Train from the generated config:

```bash
python scripts/train.py \
  --data datasets/data.yaml \
  --model yolo26n.pt \
  --epochs 100
```

## Model selection

The recommended implementation is a two-stage system:

1. **Vehicle detection:** YOLO11 nano or YOLO11 small. Nano is the default for
   edge latency; small is preferable if accuracy is more important than FPS.
2. **Plate detection:** YOLO11 nano or YOLO11 small, trained only on plate boxes.
3. **OCR:** EasyOCR for a readable open-source baseline. For production, a
   TensorRT-optimized CRNN or an Oriented OCR model is preferable.

A single end-to-end detector is possible, but separate stages make plate crops,
one-line/two-line handling, OCR confidence, and failure diagnosis easier.

The existing plate annotations should not be treated as a vehicle-ground-truth
dataset. Before training, add vehicle boxes or merge a labelled vehicle dataset.

## Training

After exporting and reviewing vehicle labels:

```bash
python scripts/train.py \
  --data datasets/data.yaml \
  --model yolo26n.pt \
  --epochs 100 \
  --image-size 640 \
  --batch 16 \
  --device 0
```

Use held-out test data only after model and hyperparameter selection is complete.

## MLflow experiment tracking

Training and evaluation runs are recorded in the local SQLite database
`mlflow.db` by default under the `india-anpr` experiment. Training logs its
hyperparameters, per-epoch and final metrics, `results.csv`, and the best
checkpoint. Evaluation logs aggregate OCR metrics and the evaluation report.
No dataset images or prediction files are uploaded as MLflow artifacts.

Choose another experiment or tracking server with `--experiment-name` and
`--tracking-uri`, or set `MLFLOW_EXPERIMENT_NAME` and `MLFLOW_TRACKING_URI`.
Example:

```bash
python scripts/train.py \
  --data datasets/data.yaml \
  --model yolo26n.pt \
  --epochs 100 \
  --experiment-name india-anpr \
  --run-name yolo11n-baseline
```

View local runs in the browser:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Evaluation

The OCR evaluator uses every test-manifest annotation as its denominator, so
missed detections and blank OCR outputs count as errors rather than disappearing
from the score. It reports exact and raw exact match, positional character
accuracy, CER, missed detections, no-reads, unmatched predictions, and per-layout
metrics. Character accuracy is sequence-aligned edit similarity. Raw and final
OCR text are both compared after the same case/punctuation normalization.
Prediction boxes use one-to-one optimal IoU assignment; predictions without boxes
fall back to an optimal text-similarity assignment.

The evaluator consumes a JSON prediction list. `box` uses pixel coordinates in
`[x1, y1, x2, y2]` order. Optional inference metadata and timing fields are
carried into the report and MLflow:

```json
[
  {
    "image": "image.jpg",
    "text": "MH12AB1234",
    "raw_text": "mh 12 ab 1234",
    "validated_text": "MH12AB1234",
    "box": [10, 20, 180, 60],
    "confidence": 0.92,
    "detection_score": 0.97,
    "preprocess_ms": 1.2,
    "detector_ms": 8.3,
    "ocr_ms": 15.4,
    "total_ms": 24.9,
    "frame_total_ms": 24.9,
    "model_version": "plate-model-v1",
    "engine_version": "TensorRT-10"
  }
]
```

```bash
python scripts/evaluate.py \
  --data-dir data \
  --predictions reports/predictions.json \
  --iou-threshold 0.5 \
  --confidence-threshold 0.25 \
  --model-version plate-model-v1 \
  --engine-version TensorRT-10 \
  --output reports/evaluation.json
```

The confidence threshold is recorded as provenance; it does not filter the
provided predictions. `total_ms` is aggregated per prediction/crop (including
unmatched outputs) and reports mean, P50, P95, P99, plus predictions per second.
For frame-level FPS, supply `frame_total_ms`; repeated values for the same image
are counted once and must agree. Frame latency/FPS only covers images represented
in the prediction data. Detection precision/recall, mAP, GPU memory, and Orin NX
measurements require a detector-validation or device benchmark run; they are not
inferred from OCR prediction JSON.

## Choosing model

- **`↓` (Lower is better):** Fewer parameters (smaller memory footprint) and fewer FLOPs (lower compute per frame).
- **`↑` (Higher is better):** Higher COCO mAP 50-95 (stronger detection accuracy and localization).

| Model Variant | Params (`↓` Lower is better) | FLOPs (`↓` Lower is better) | COCO mAP 50-95 (`↑` Higher is better) | Post-Processing / Export Design | Jetson Multi-Stream Fit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **YOLO26n** | `2.4M` | `5.4B` | `40.9` *(40.1 NMS-free)* | NMS-free end-to-end + DFL removed (eliminates CPU NMS bottlenecks) | **Top Pick for Multi-Stream:** Lowest compute cost per stream with zero CPU NMS overhead. |
| **YOLO26s** | `~9.5M` | `~20.7B` | `~48.6` | NMS-free end-to-end + DFL removed; highest accuracy in the edge bracket | **Top Pick for Single/Dual-Stream ANPR:** Best small-plate recall without NMS latency spikes. |
| **YOLO11n** | `2.6M` | `6.5B` | `39.5` | Anchor-free + C3k2/C2PSA blocks; requires standard NMS | **Strong Proven Baseline:** Mature DeepStream & TensorRT FP16/INT8 tooling. |
| **YOLO11s** | `9.4M` | `21.5B` | `47.0` | C3k2 + C2PSA attention for small objects; requires NMS | **Proven ANPR Sweet Spot:** Reliable small-plate detection when 1–2 streams are active. |
| **YOLOv10n / s** | `2.3M / 7.2M` | `6.7B / 21.6B` | `38.5 / 46.3` | First NMS-free dual-assignment YOLO design | Good low-latency option, though largely superseded by **YOLO26n/s**. |
| **YOLOv8n / s** | `3.2M / 11.2M` | `8.7B / 28.6B` | `37.3 / 44.9` | Classic C2f backbone + DFL head + external NMS | **Legacy Compatibility:** Highest params/FLOPs for lower mAP; use only for legacy stacks. |
| **YOLO12n / s** | `~2.6M / 9.3M` | `~6.5B / 21.5B` | `~40.6 / 48.0` | Heavy Area-Attention layers in backbone | **Avoid on Jetson:** Attention ops increase memory bandwidth pressure and slow edge throughput. |

### NMS and DFL: Why They Matter on Jetson Orin NX

When picking a YOLO detector for NVIDIA Jetson Orin NX, **NMS** and **DFL** directly affect runtime latency, export stability, and quantization behavior.

#### Non-Maximum Suppression (NMS)
NMS removes overlapping duplicate boxes for the same vehicle or plate and keeps the highest-scoring box.

* **Why it causes issues:** Running NMS on the CPU or as a separate post-processing step adds extra overhead and latency spikes when many boxes or camera streams run at once. It also adds export/plugin complexity and requires tuning IoU thresholds.
* **How NMS-free helps:** End-to-end NMS-free models (such as YOLO26 and YOLOv10) output clean boxes directly without an extra NMS pass, cutting post-processing overhead and simplifying TensorRT export.

#### Distribution Focal Loss (DFL)
DFL predicts a probability distribution over discrete bins for each box edge instead of a single continuous coordinate.

* **Why it causes issues:** DFL adds extra reshape, softmax, and projection ops in the head, which can make ONNX/TensorRT conversion and FP16/INT8 quantization slightly more sensitive.
* **How removing DFL helps:** Removing DFL (as in YOLO26) trims head complexity and makes TensorRT export cleaner while keeping small-plate localization sharp.

#### References
* **YOLO26:** [arXiv:2509.25164](https://arxiv.org/abs/2509.25164) / [arXiv:2602.14582](https://arxiv.org/abs/2602.14582) / [arXiv:2606.03748](https://arxiv.org/abs/2606.03748)
* **YOLOv10:** [arXiv:2405.14458](https://arxiv.org/abs/2405.14458)
* **YOLOv8 overview:** [arXiv:2408.15857](https://arxiv.org/abs/2408.15857)

## NVIDIA Jetson Orin NX deployment

The intended deployment format is TensorRT:

```bash
python - <<'PY'
from ultralytics import YOLO
model = YOLO("runs/plate-yolo26/weights/best.pt")
model.export(format="engine", imgsz=640, half=True, device=0)
PY
```

Then benchmark:

```bash
python - <<'PY'
from ultralytics import YOLO
model = YOLO("runs/plate-yolo26/weights/best.engine")
model.val(data="datasets/data.yaml", imgsz=640, half=True)
PY
```

Record JetPack version, power mode, device clock state, batch size, image size,
and average/p95 FPS. On Orin NX, start with FP16 and a nano model, then compare
against small variants.

## Reproducibility and quality

- Fixed random seed for grouped splitting.
- Identity-level splitting prevents memorized plate strings from crossing splits.
- Unit tests cover XML parsing, normalization, character accuracy, and IoU.
- The pipeline uses lazy imports for optional GPU libraries.
- Run PEP 8 formatting with a formatter/linter and keep generated reports out of
  source control if they are environment-specific.
