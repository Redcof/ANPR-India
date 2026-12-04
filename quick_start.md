```bash
export SSL_CERT_FILE="company.crt"
OR
export SSL_CERT_FILE="company.pem"
```
1. analyze, clean, sumarize and create splits in `datasets/manifests`: `python scripts/analyze_dataset.py` use `--force` to recreate
1. start mongodb instance:
    - `docker run -d   --name mongo  -p 27017:27017  mongo:7`
    - Add `{"database_uri": "mongodb://localhost:27017"}` to `~/.fiftyone/config.json` 
1. Regester data into fifty one DB: `python scripts/fiftyone_workflow.py create` use `--replace` to recreate
1. create yolo `plate detection` dataset: `python scripts/export_yolo.py --fiftyone-dataset india_anpr --output-dir datasets`
1. Fresh training `python scripts/train.py --config configs/train_config.yaml`
1. Track experiment `mlflow ui --backend-store-uri sqlite:///mlflow.db`
1. Resume training set `config.yolo.train.resume=True` and then `python scripts/train.py --config configs/train_config.yaml`

---

1. TensorRT eval: 
```bash
python scripts/tensorrt_export_validate.py --model models/license_plate_detector.pt  --data datasets/data.yaml --split test --device 0 --precision fp16 --imgsz 640 --batch 1 --engine-output trt_export/license_plate_detector-fp16.engine --engine-version TensorRT-10 --output reports/tensorrt_validation_test.json

python scripts/tensorrt_export_validate.py --model models/license_plate_detector.pt  --data datasets/data.yaml --split val --device 0 --precision fp16 --imgsz 640 --batch 1 --engine-output trt_export/license_plate_detector-fp16.engine --engine-version TensorRT-10 --output reports/tensorrt_validation_val.json
```

1. TensorRT plate detection + OCR prediction:
```bash
python scripts/predict.py --model trt_export/license_plate_detector-fp16.engine --split all --device 0 --ocr
-device gpu --output reports/predictions-all.json
```

1. Score end-to-end OCR on the test split
```bash
python scripts/evaluate.py --data-dir data --manifest-dir datasets/manifests --predictions reports/predictions-all.json --iou-threshold 0.5 --output reports/evaluation-tensorrt-all.json --engine-version TensorRT
```


```bash
python scripts/train.py --config configs/train_config.yaml
 
python scripts/tensorrt_export_validate.py --model runs/detect/india-anpr/train-7/weights/best.pt --data datasets/data.yaml --split test --device 0  --precision fp16 --imgsz 640 --batch 1 --engine-output runs/detect/india-anpr/train-7/weights/best-fp16.engine --engine-version TensorRT-10 --output reports/tensorrt_validation-test.json

python scripts/predict.py --model runs/detect/india-anpr/train-7/weights/best-fp16.engine --split all --device 0  --ocr-device gpu --engine-version TensorRT-10 --output reports/predictions-all.json

python scripts/evaluate.py --config configs/train_config.yaml --data-dir data --manifest-dir datasets/manifests --predictions reports/predictions-all.json --iou-threshold 0.5 --output reports/evaluation-tensorrt-all.json

python scripts/fiftyone_workflow.py add-predictions --dataset-name india_anpr --predictions reports/predictions-all.json 

python scripts/fiftyone_workflow.py summary --dataset-name india_anpr

python scripts/fiftyone_workflow.py app --dataset-name india_anpr

```