# Indian ANPR

YOLO plate detection followed by EasyOCR. The source annotations contain plate
boxes and plate strings, **not vehicle boxes**. The pipeline does not detect
vehicles.

## Requirements

- Python 3.10–3.12; install dependencies from the repository root.
- NVIDIA GPU with CUDA and TensorRT to export/run `.engine` models. TensorRT
  engines are hardware/runtime specific; export on the deployment device.
- MongoDB for the persistent FiftyOne dataset.

```bash
source .venv/bin/activate
uv pip install -r requirements.txt --extra-index-url https://pypi.nvidia.com/ tensorrt-cu13-libs  --trusted-host pypi.nvidia.com
uv pip install -e .
dvc pull                 # if the DVC-tracked dataset is not present locally
```

For FiftyOne, start MongoDB and set `{"database_uri":"mongodb://localhost:27017"}`
in `~/.fiftyone/config.json`.

## Run order

Run commands from the repository root. Replace the checkpoint path below with
the `best.pt` produced by your training run.

### 1. Analyze source annotations

```bash
python scripts/analyze_dataset.py \
  --data-dir data \
  --manifest-dir datasets/manifests \
  --output reports/dataset_analysis.json
```

Creates identity-grouped `train.csv`, `val.csv`, `test.csv`, metadata,
`duplicates.csv`, the analysis report, and image/XML symlinks under
`datasets/images/`. Use `--force` only after changing source annotations.

### 2. Create the FiftyOne dataset (optional)

```bash
python scripts/fiftyone_workflow.py create \
  --data-dir data --manifest-dir datasets/manifests \
  --dataset-name india_anpr
```

Creates/reuses persistent dataset `india_anpr`, including ground-truth boxes,
plate text, and split tags. Add `--replace` to rebuild it from the manifests.

### 3. Export YOLO data

```bash
python scripts/export_yolo.py \
  --data-dir data --manifest-dir datasets/manifests --output-dir datasets
```

Writes `datasets/labels/{train,val,test}/` and `datasets/data.yaml`. The images
are symlinks created in step 1; no image copies are made.

### 4. Train the plate detector

`scripts/train.py` reads `configs/train_config.yaml`; training options are not
command-line flags. Set the desired epochs, batch, image size, and device in
that YAML before training. The checked-in config currently uses `epochs: 1`.

```bash
python scripts/train.py \
  --config configs/train_config.yaml \
  --mlflow-run-name yolo26n-plate
```

Creates the run directory under `india-anpr/` with `weights/best.pt` and
`results.csv`. MLflow records per-epoch/final metrics and the checkpoint.

### 5. Export and validate TensorRT

Run on the NVIDIA deployment device:

```bash
python scripts/tensorrt_export_validate.py \
  --model india-anpr/yolo26n-plate/weights/best.pt \
  --data datasets/data.yaml \
  --split test \
  --device 0 \
  --precision fp16 \
  --imgsz 640 \
  --batch 1 \
  --engine-output india-anpr/yolo26n-plate/weights/best-fp16.engine \
  --engine-version TensorRT-10 \
  --output reports/tensorrt_validation.json
```

Exports an `.engine` file (beside the checkpoint by default; `--engine-output`
sets its path), validates it on the requested split, writes the summary JSON,
and leaves Ultralytics plots/results in its run directory.
Use different `--engine-output` and `--output` paths for FP16/FP32 comparisons.
Keep image size and batch consistent with deployment.

### 6. Run plate detection + OCR

```bash
python scripts/predict.py \
  --model india-anpr/yolo26n-plate/weights/best-fp16.engine \
  --split test \
  --device 0 \
  --ocr-device gpu \
  --output reports/predictions-test.json
```

Writes one JSON item per detected plate: image path relative to `data/`, box in
pixel `[x1,y1,x2,y2]` coordinates, OCR text/confidence, detector score, and
frame latency. No detected plate means no item for that image. Use `--split all`
to generate predictions for all samples; use that file for FiftyOne attachment,
not for test-only scoring.

Use `--model <checkpoint.pt>` to run PyTorch instead of TensorRT. For CPU OCR,
pass `--ocr-device cpu`; `--device cpu` selects CPU detection. `--confidence`
sets the detector threshold; default is `0.25`.

### 7. Score end-to-end OCR on the test split

```bash
python scripts/evaluate.py \
  --data-dir data \
  --manifest-dir datasets/manifests \
  --predictions reports/predictions-test.json \
  --iou-threshold 0.5 \
  --output reports/evaluation-tensorrt-test.json \
  --engine-version TensorRT
```

Writes the evaluation JSON and logs aggregate metrics to MLflow (`mlflow.db` by
default). Open runs with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
Do not pass `--fiftyone-dataset` with test-only predictions: the current bridge
updates every sample in the named dataset.

### 8. Attach full-dataset predictions to FiftyOne (optional)

```bash
python scripts/predict.py \
  --model india-anpr/yolo26n-plate/weights/best-fp16.engine \
  --split all \
  --device 0 \
  --ocr-device gpu \
  --output reports/predictions-all.json

python scripts/fiftyone_workflow.py add-predictions \
  --dataset-name india_anpr \
  --predictions reports/predictions-all.json
python scripts/fiftyone_workflow.py summary --dataset-name india_anpr
python scripts/fiftyone_workflow.py app --dataset-name india_anpr
```

Prediction attachment adds OCR fields and review-candidate tags. Missing
predictions, low OCR confidence, and OCR mismatches are **review signals**, not
automatic hard cases. In the App, a person selects samples and adds the
`hard_case` tag. `summary` counts only samples currently carrying that tag.
Older datasets may retain `hard_case` tags made by earlier code; review/remove
those once if they were not human-selected.

## Metrics and decisions

### YOLO detector metrics

Training `results.csv` and MLflow report box metrics on the **validation split**:

| Ultralytics metric | Meaning | Use |
|---|---|---|
| `metrics/precision(B)` | Fraction of predicted plates that match a label | Higher means fewer false detections |
| `metrics/recall(B)` | Fraction of labelled plates detected | Higher means fewer missed plates |
| `metrics/mAP50(B)` | Mean AP at box IoU 0.50 | Quick detection comparison; allows looser boxes |
| `metrics/mAP50-95(B)` | Mean AP across IoU 0.50–0.95 | Stricter overall detection/localization comparison |

Use mAP to compare detector checkpoints, not as the ANPR success score.
Favor recall when missing a plate is costly; favor precision when false plate
reads are costly. If mAP50 is good but mAP50-95 is weak, inspect box
localization/crop quality. Tune confidence on validation data, then evaluate the
chosen threshold once on test data.

TensorRT validation reports these same detection metrics plus inference speed.
Compare FP16/FP32 and latency on the target device; do not compare timings from
different devices or image sizes.

### End-to-end metrics

`evaluate.py` associates a predicted box with ground truth at the selected IoU
threshold, then scores its text. For this dataset, exact match is the clearest
primary ANPR measure: uppercase letters/digits are compared after punctuation
and spaces are removed. A missed box or blank OCR result remains an error.

| Metric | How to read it |
|---|---|
| Exact match accuracy | Fraction of all test plates read perfectly; higher is better |
| Character accuracy | Mean per-plate edit similarity; higher is better when diagnosing near-misses |
| Character error rate (CER) | Total edit errors divided by ground-truth characters; lower is better |
| Missed detections | Ground-truth plates without a matched predicted box; lower is better |
| No-reads | Matched boxes for which OCR returned no text; lower is better |
| Unmatched predictions | Predicted boxes not matched to a ground-truth plate; lower is better |
| Frame latency / FPS | End-to-end pipeline timing; use target-device runs for deployment decisions |

Choose a model using exact match together with missed detections and unmatched
predictions; use character accuracy/CER to diagnose OCR errors. Use FPS only
after meeting the accuracy needs. The prediction confidence threshold is
recorded in the report but does not filter predictions after the fact. Frame
latency is reported only for images that produced a detection.

### Layout and annotation caveats

The pipeline groups EasyOCR text boxes by their vertical positions. Source data
has no human-labelled one-line/two-line field; analysis and per-layout metrics
still use a plate-box aspect-ratio proxy. Treat those layout metrics as
approximate, not ground truth. The manifests currently retain one plate per
image even though some images may contain multiple plates.

## Generated files

| Command | Main outputs | Used by |
|---|---|---|
| `analyze_dataset.py` | `datasets/manifests/*.csv`, `datasets/images/`, `reports/dataset_analysis.json` | Dataset review, export |
| `fiftyone_workflow.py create` | Persistent `india_anpr` database dataset | FiftyOne App and prediction review |
| `fiftyone_workflow.py add-predictions` | Per-sample OCR fields, candidate tags, saved review-candidate view | Human review in FiftyOne |
| `export_yolo.py` | `datasets/data.yaml`, `datasets/labels/` | YOLO train and validation |
| `train.py` | `india-anpr/<run>/weights/best.pt`, `results.csv`, MLflow run | TensorRT export or PyTorch prediction |
| `tensorrt_export_validate.py` | `.engine`, `reports/tensorrt_validation.json`, Ultralytics validation outputs | TensorRT deployment and detector comparison |
| `predict.py` | `reports/predictions-*.json` | `evaluate.py` or FiftyOne attachment |
| `evaluate.py` | `reports/evaluation-*.json`, MLflow evaluation run | End-to-end comparison |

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