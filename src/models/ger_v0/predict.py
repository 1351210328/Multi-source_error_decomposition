"""Predict from a model artifact and a public JSON request, without a dataset path."""
import argparse
import json
from pathlib import Path

from .model import Model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    response = Model.load(args.model).predict(request).response()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(response, stream, allow_nan=False)


if __name__ == "__main__":
    main()
