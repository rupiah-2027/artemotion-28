"""Check that an ST3 ZIP predicts every requested painting-language pair."""

import argparse
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from common import PHASE_INPUTS

DEV_INPUTS = PHASE_INPUTS / "dev" / "st3_test.csv"
KEYS = ["painting", "language"]
HEADER = [*KEYS, "p_positive"]
PREDICTIONS_FILE = "predictions.csv"


def validate_predictions(predictions, inputs):
    if list(predictions.columns) != HEADER:
        raise ValueError("predictions.csv must have header painting,language,p_positive")
    if inputs.empty or inputs[KEYS].isna().any().any():
        raise ValueError("Phase inputs must contain nonempty painting-language keys")
    expected = pd.MultiIndex.from_frame(inputs[KEYS])
    actual = pd.MultiIndex.from_frame(predictions[KEYS])
    if not expected.is_unique:
        raise ValueError("Phase inputs contain duplicate painting-language pairs")
    if not actual.is_unique:
        raise ValueError("Predictions contain duplicate painting-language pairs")
    missing, extra = expected.difference(actual), actual.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(f"Prediction coverage differs from phase inputs: {len(missing)} missing, {len(extra)} extra")

    probabilities = pd.to_numeric(predictions["p_positive"], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Each p_positive must be finite and in [0, 1]")
    return len(expected)


def read_predictions(handle):
    reader = csv.reader(handle, strict=True)
    if next(reader, None) != HEADER:
        raise ValueError("predictions.csv must have header painting,language,p_positive")
    rows = list(reader)
    if any(len(row) != len(HEADER) for row in rows):
        raise ValueError("Each prediction row must have exactly three fields")
    return pd.DataFrame(rows, columns=HEADER)


def validate_submission(path, inputs):
    with ZipFile(path) as archive:
        if archive.namelist() != [PREDICTIONS_FILE]:
            raise ValueError("ZIP must contain exactly predictions.csv at its root")
        with archive.open(PREDICTIONS_FILE) as member, io.TextIOWrapper(member, encoding="utf-8", newline="") as handle:
            predictions = read_predictions(handle)
    return validate_predictions(predictions, inputs)


def write_submission(path, predictions, inputs):
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        with ZipFile(staged, "w") as archive:
            archive.writestr(PREDICTIONS_FILE, predictions.to_csv(index=False))
        count = validate_submission(staged, inputs)
        staged.replace(path)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--inputs", type=Path, default=DEV_INPUTS)
    args = parser.parse_args()
    try:
        inputs = pd.read_csv(args.inputs, dtype=dict.fromkeys(KEYS, str))
        count = validate_submission(args.archive, inputs)
    except (BadZipFile, csv.Error, KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Invalid ST3 submission: {error}\n")
    print(f"{args.archive}: valid format, {count:,} painting-language pairs")


if __name__ == "__main__":
    main()
