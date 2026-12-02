"""Command-line application for HTTP log anomaly detection."""

import argparse
from pathlib import Path

from anomaly_detector import fit_detector, load_model, predict_anomalies, save_model
from read_http_logs import read_http_logs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train or run Isolation Forest HTTP anomaly detection."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train a new detector")
    train_parser.add_argument("log_file", type=Path)
    train_parser.add_argument("--model", type=Path, default=Path("model.joblib"))
    train_parser.add_argument("--contamination", type=float, default=0.05)

    detect_parser = subparsers.add_parser("detect", help="Score a log file")
    detect_parser.add_argument("log_file", type=Path)
    detect_parser.add_argument("--model", type=Path, default=Path("model.joblib"))
    detect_parser.add_argument(
        "--output", type=Path, default=Path("anomalies.csv")
    )

    args = parser.parse_args()

    if args.command == "train":
        if not 0.0 < args.contamination < 0.5:
            parser.error("--contamination must be strictly between 0 and 0.5")
        logs = read_http_logs(args.log_file)
        pipeline, scored = fit_detector(logs, args.contamination)
        save_model(pipeline, args.model)
        print(f"Trained on {len(logs)} requests.")
        print(f"Model saved to {args.model}")
        print(f"Training anomalies: {int(scored['is_anomaly'].sum())}")
        return

    logs = read_http_logs(args.log_file)
    pipeline = load_model(args.model)
    scored = predict_anomalies(pipeline, logs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    anomaly_count = int(scored["is_anomaly"].sum())
    print(f"Scored {len(scored)} requests.")
    print(f"Anomalies: {anomaly_count}")
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
