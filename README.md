# Indian ANPR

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

## Data Preparation and Voxel51
- Download and extract into `./data` from `https://www.kaggle.com/datasets/saisirishan/indian-vehicle-datasets/data`
```bash
python scripts/analyze_dataset.py --seed 1
python scripts/fiftyone_workflow.py create --dataset-name india_anpr
python scripts/export_yolo.py --fiftyone-dataset india_anpr --output-dir datasets
```
| Command | Outputs | Used by |
|---|---|---|
| `analyze_dataset.py` | `datasets/manifests/*.csv`, `datasets/images/`, `reports/dataset_analysis.json` | Dataset review, export |
| `fiftyone_workflow.py create` | Persistent `india_anpr` database dataset | FiftyOne App and prediction review |
| `export_yolo.py` | `datasets/data.yaml`, `datasets/labels/` | YOLO train and validation |


## Training, MLFlow and TensorRT
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
python scripts/train.py --config configs/train_config.yaml

python scripts/tensorrt_export_validate.py --model runs/detect/india-anpr/train-7/weights/best.pt --data datasets/data.yaml --split test --device 0  --precision fp16 --imgsz 640 --batch 1 --engine-output runs/detect/india-anpr/train-7/weights/best-fp16.engine --engine-version TensorRT-10 --output reports/tensorrt_validation-test.json
```

## Resume Training
```yaml
yolo:
  model: ./models/yolo26n.pt
  train:   
    ...
    resume: True # <-- set it to True
...
```
Then run `python scripts/train.py --config configs/train_config.yaml`

> **Note:** We can only resume a failed training.


| Command | Main outputs | Used by |
|---|---|---|
| `train.py` | `run/detection/<project>/<run>/weights/best.pt`, `results.csv`, matching MLflow run | TensorRT export or prediction |
| `tensorrt_export_validate.py` | `.engine`, `reports/tensorrt_validation.json`, Ultralytics validation outputs | TensorRT deployment and detector comparison |


### Prediction
```bash
python scripts/predict.py --model runs/detect/india-anpr/train-7/weights/best-fp16.engine --split all --device 0  --ocr-device gpu --engine-version TensorRT-10 --output reports/predictions-all.json
```
| Command | Main outputs | Used by |
|---|---|---|
| `predict.py` | `reports/predictions-*.json` with YOLO run identity | `evaluate.py` or FiftyOne attachment |

### Evaluation
```bash
python scripts/evaluate.py --config configs/train_config.yaml --data-dir data --manifest-dir datasets/manifests --predictions reports/predictions-all.json --iou-threshold 0.5 --output reports/evaluation-tensorrt-all.json
```
| Command | Main outputs | Used by |
|---|---|---|
| `evaluate.py` | `reports/evaluation-*.json`, metrics/report in training MLflow run | End-to-end comparison |

### Add prediction to Voxel51
```bash
python scripts/fiftyone_workflow.py add-predictions --dataset-name india_anpr --predictions reports/predictions-all.json 
python scripts/fiftyone_workflow.py app --dataset-name india_anpr

```
| Command | Main outputs | Used by |
|---|---|---|
| `fiftyone_workflow.py add-predictions` | Per-sample OCR fields, candidate tags, saved review-candidate view | Human review in FiftyOne |


## Metrics and decisions

Read [`here >`](METRICS_GUIDE.md)

## Choosing model

Read [`here >`](USER_GUIDE.md##\Choosing-model)