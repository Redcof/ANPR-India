1. analyze, clean, sumarize and create splits in `datasets/manifests`: `python scripts/analyze_dataset.py` use `--force` to recreate
1. start mongodb instance:
    - `docker run -d   --name mongo  -p 27017:27017  mongo:7`
    - Add `{"database_uri": "mongodb://localhost:27017"}` to `~/.fiftyone/config.json` 
1. Regester data into fifty one DB: `python scripts/fiftyone_workflow.py create` use `--replace` to recreate
1. create yolo `plate detection` dataset: `python scripts/export_yolo.py --fiftyone-dataset india_anpr --output-dir datasets`
1. Fresh training `python scripts/train.py --data datasets/dataset.yaml --model ./models/yolo26n.pt --epochs 100`
1. Track experiment `mlflow ui --backend-store-uri sqlite:///mlflow.db`
1. Resume training `python scripts/train.py --data datasets/dataset.yaml --model ./runs/detect/runs/plate-yolo26/weights/best.pt --epochs 100`