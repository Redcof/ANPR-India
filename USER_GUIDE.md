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

Run commands from the repository root. The configured `yolo.project` is both the
YOLO output folder and MLflow experiment name.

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
python scripts/train.py --config configs/train_config.yaml
```

Creates `india-anpr/run-YYYYMMDD-HHMMSS/` with `weights/best.pt` and
`results.csv`; MLflow uses the same run name. To resume, set `resume: True`
under `yolo.train`, point `yolo.model` at that run's `weights/last.pt`, and rerun
this command. Resume attaches to the existing MLflow run; it does not create
another one.

### 5. Export and validate TensorRT

Replace `RUN_NAME` below with the directory name created in step 4. Run on the
NVIDIA deployment device:

```bash
python scripts/tensorrt_export_validate.py \
  --model india-anpr/RUN_NAME/weights/best.pt \
  --data datasets/data.yaml \
  --split test \
  --device 0 \
  --precision fp16 \
  --imgsz 640 \
  --batch 1 \
  --engine-output india-anpr/RUN_NAME/weights/best-fp16.engine \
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
  --model india-anpr/RUN_NAME/weights/best-fp16.engine \
  --split test \
  --device 0 \
  --ocr-device gpu \
  --engine-version TensorRT-10 \
  --output reports/predictions-test.json
```

Writes prediction objects plus run/model metadata to `reports/predictions-test.json`.
The metadata links evaluation to the training run, including when there are no
detections. Use `--split all` for FiftyOne attachment; use `--split test` for scoring.

Use `--model <checkpoint.pt>` to run PyTorch instead of TensorRT. For CPU OCR,
pass `--ocr-device cpu`; `--device cpu` selects CPU detection. `--confidence`
sets the detector threshold; default is `0.25`.

### 7. Score end-to-end OCR on the test split

```bash
python scripts/evaluate.py \
  --config configs/train_config.yaml \
  --data-dir data \
  --manifest-dir datasets/manifests \
  --predictions reports/predictions-test.json \
  --iou-threshold 0.5 \
  --output reports/evaluation-tensorrt-test.json
```

Writes the evaluation JSON and appends namespaced metrics and the report artifact
to the matching training MLflow run. Repeated evaluations stay in that run.
Regenerate older flat prediction files; they do not contain the run identity.
Open runs with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
Do not pass `--fiftyone-dataset` with test-only predictions: the current bridge
updates every sample in the named dataset.

### 8. Attach full-dataset predictions to FiftyOne (optional)

```bash
python scripts/predict.py \
  --model india-anpr/RUN_NAME/weights/best-fp16.engine \
  --split all \
  --device 0 \
  --ocr-device gpu \
  --engine-version TensorRT-10 \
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

Read [`here >`](METRICS_GUIDE.md)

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