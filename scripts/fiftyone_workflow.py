"""Create and analyze the ANPR FiftyOne dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from anpr.dataset import load_dataset, split_records


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create")
    create.add_argument("--data-dir", type=Path, default=Path("data"))
    create.add_argument("--dataset-name", default="india_anpr")

    predictions = subparsers.add_parser("add-predictions")
    predictions.add_argument("--dataset-name", default="india_anpr")
    predictions.add_argument("--predictions", type=Path, required=True)

    subparsers.add_parser("summary").add_argument(
        "--dataset-name",
        default="india_anpr",
    )
    subparsers.add_parser("app").add_argument(
        "--dataset-name",
        default="india_anpr",
    )

    args = parser.parse_args()
    from anpr.fiftyone_bridge import (
        add_prediction_results,
        create_dataset,
        launch_app,
        summarize,
    )

    if args.command == "create":
        records = load_dataset(args.data_dir)
        splits = split_records(records)
        _, counts = create_dataset(
            records,
            splits,
            dataset_name=args.dataset_name,
        )
        print(json.dumps({"dataset": args.dataset_name, "counts": counts}, indent=2))
    elif args.command == "add-predictions":
        metrics = add_prediction_results(args.dataset_name, args.predictions)
        print(json.dumps(metrics, indent=2))
    elif args.command == "summary":
        print(json.dumps(summarize(args.dataset_name), indent=2))
    elif args.command == "app":
        launch_app(args.dataset_name)


if __name__ == "__main__":
    main()
