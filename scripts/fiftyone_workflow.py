"""Create and analyze the ANPR FiftyOne dataset."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from anpr.dataset import SPLIT_NAMES, load_split_manifests
from anpr.logging_config import configure_logging

logger = logging.getLogger(__name__)

def verify_db_conn():
    try:
        import fiftyone as fo
    except ImportError as exc:
        raise RuntimeError(
            "FiftyOne is not installed. Run pip install -r requirements.txt"
        ) from exc
    # verify database connection
    import fiftyone.core.odm.database as foo
    logger.info("Database URI: %s"% fo.config.database_uri)
    conn = foo.get_db_conn()
    status = conn.command("ping")
    logger.info("Connection successful: %s"% status)
    logger.info("DB Version: %s"% foo.get_db_version())


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create")
    create.add_argument("--data-dir", type=Path, default=Path("data"))
    create.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("datasets/manifests"),
    )
    create.add_argument("--dataset-name", default="india_anpr")
    create.add_argument(
        "--replace",
        action="store_true",
        help="Replace an existing FiftyOne dataset with the cached manifests",
    )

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
        verify_db_conn()
        
        splits = load_split_manifests(args.manifest_dir, args.data_dir)
        records = [
            record for split_name in SPLIT_NAMES for record in splits[split_name]
        ]
        _, counts = create_dataset(
            records,
            splits,
            dataset_name=args.dataset_name,
            replace_existing=args.replace,
        )
        logger.info(
            "FiftyOne dataset created:\n%s",
            json.dumps({"dataset": args.dataset_name, "counts": counts}, indent=2),
        )
    elif args.command == "add-predictions":
        metrics = add_prediction_results(args.dataset_name, args.predictions)
        logger.info("Prediction evaluation:\n%s", json.dumps(metrics, indent=2))
    elif args.command == "summary":
        logger.info(
            "FiftyOne dataset summary:\n%s",
            json.dumps(summarize(args.dataset_name), indent=2),
        )
    elif args.command == "app":
        launch_app(args.dataset_name)


if __name__ == "__main__":
    main()
