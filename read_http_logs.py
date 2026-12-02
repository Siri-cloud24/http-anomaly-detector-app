"""Read Apache/Nginx combined-format HTTP access logs with Pandas.

Install the dependency with ``python -m pip install pandas``, then run:
    python read_http_logs.py access.log
"""

import argparse
import csv
from pathlib import Path

import pandas as pd


# The regular expression splits on whitespace outside quotes and brackets.
# This keeps user agents, request lines, and timestamps together as fields.
LOG_FIELD_SEPARATOR = r'\s(?=(?:[^"]*"[^"]*")*[^"]*$)(?![^\[]*\])'
LOG_COLUMNS = [
    "client_ip",
    "identity",
    "user",
    "timestamp",
    "request",
    "status",
    "bytes_sent",
    "referer",
    "user_agent",
]


def read_http_logs(log_path: Path) -> pd.DataFrame:
    """Load a combined-format access log and normalize its common fields."""
    # Pandas handles the table; the regex delimiter preserves fields that
    # contain spaces, and QUOTE_NONE leaves quote cleanup explicit below.
    logs = pd.read_csv(
        log_path,
        sep=LOG_FIELD_SEPARATOR,
        engine="python",
        header=None,
        names=LOG_COLUMNS,
        dtype="string",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        on_bad_lines="error",
    )

    # Remove the log-format wrappers and convert the timestamp into datetimes.
    for column in ("request", "referer", "user_agent"):
        logs[column] = logs[column].str.strip('"')
    logs["timestamp"] = pd.to_datetime(
        logs["timestamp"].str.strip("[]"),
        format="%d/%b/%Y:%H:%M:%S %z",
        errors="raise",
    )

    # A dash means the server did not record a value (commonly for byte count).
    for column in ("status", "bytes_sent"):
        values = logs[column].mask(logs[column].eq("-"), pd.NA)
        logs[column] = pd.to_numeric(values, errors="raise").astype("Int64")

    # Split the quoted request line, for example "GET /login HTTP/1.1".
    request_parts = logs["request"].str.extract(
        r"^(?P<method>\S+)\s+(?P<path>\S+)\s+(?P<http_version>\S+)$"
    )
    return logs.join(request_parts)


def main() -> None:
    """Parse command-line arguments and show a small log summary."""
    parser = argparse.ArgumentParser(
        description="Read and summarize an Apache/Nginx combined access log."
    )
    parser.add_argument("log_file", type=Path, help="Path to the access log")
    args = parser.parse_args()

    logs = read_http_logs(args.log_file)
    print("First five requests:")
    print(logs.head().to_string(index=False))
    print(f"\nTotal requests: {len(logs)}")
    print("\nHTTP status counts:")
    print(logs["status"].value_counts(dropna=False).sort_index().to_string())


if __name__ == "__main__":
    main()
