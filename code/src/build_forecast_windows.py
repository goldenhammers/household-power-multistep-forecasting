#!/usr/bin/env python3
"""Build direct multi-step forecasting windows without fitting or training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = PROJECT_ROOT / "configs/data_protocol.json"
INPUT_LENGTH = 90
HORIZONS = [90, 365]
SPLITS = ["train", "val", "test"]
TARGET_RAW = "target_global_active_power_daily_sum_raw"
TARGET_SCALED = "target_global_active_power_daily_sum_scaled"
TARGET_MASK = "target_observed_mask"
DETERMINISTIC_GENERATED_TIME = "2026-06-24T00:00:00+08:00"


class WindowBuildError(ValueError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def project_path(relative_path: str) -> Path:
    return PROJECT_ROOT / relative_path


def scaled_feature_columns(protocol: dict[str, Any]) -> list[str]:
    continuous = set(protocol["continuous_model_input_fields"])
    cols = []
    for feature in protocol["model_input_fields_order"]:
        if feature in continuous:
            cols.append(f"{feature}_scaled")
        else:
            cols.append(feature)
    return cols


def validate_inputs(unscaled: pd.DataFrame, scaled: pd.DataFrame, protocol: dict[str, Any]) -> None:
    if len(unscaled) != len(scaled):
        raise WindowBuildError("Unscaled and scaled row counts differ")
    if not unscaled["date"].equals(scaled["date"]):
        raise WindowBuildError("Unscaled and scaled dates differ")
    if not unscaled["split"].equals(scaled["split"]):
        raise WindowBuildError("Unscaled and scaled splits differ")
    dates = pd.to_datetime(unscaled["date"], format="%Y-%m-%d")
    if unscaled["date"].duplicated().any():
        raise WindowBuildError("Duplicate dates found")
    if not (dates.diff().dropna() == pd.Timedelta(days=1)).all():
        raise WindowBuildError("Dates are not continuous")

    for col in protocol["model_input_fields_order"]:
        if col not in unscaled.columns:
            raise WindowBuildError(f"Missing unscaled feature: {col}")
    for col in scaled_feature_columns(protocol):
        if col not in scaled.columns:
            raise WindowBuildError(f"Missing scaled feature: {col}")
    for col in [TARGET_RAW, TARGET_SCALED, TARGET_MASK]:
        if col not in unscaled.columns or col not in scaled.columns:
            raise WindowBuildError(f"Missing target column: {col}")


def split_bounds(df: pd.DataFrame, protocol: dict[str, Any]) -> dict[str, tuple[int, int]]:
    bounds: dict[str, tuple[int, int]] = {}
    for split, spec in protocol["time_splits"].items():
        idx = df.index[df["split"] == split].to_numpy()
        if len(idx) != spec["days"]:
            raise WindowBuildError(f"Split {split} expected {spec['days']} rows, got {len(idx)}")
        if df.loc[idx[0], "date"] != spec["start"] or df.loc[idx[-1], "date"] != spec["end"]:
            raise WindowBuildError(f"Split {split} date range mismatch")
        bounds[split] = (int(idx[0]), int(idx[-1]))
    return bounds


def origin_indices_for_split(split: str, horizon: int, bounds: dict[str, tuple[int, int]]) -> list[int]:
    start, end = bounds[split]
    if split == "train":
        first_origin = start + INPUT_LENGTH - 1
        last_origin = end - horizon
    else:
        first_origin = start - 1
        last_origin = end - horizon
    if last_origin < first_origin:
        return []
    return list(range(first_origin, last_origin + 1))


def assert_window_rules(split: str, origin: int, horizon: int, bounds: dict[str, tuple[int, int]]) -> None:
    input_start = origin - INPUT_LENGTH + 1
    input_end = origin
    target_start = origin + 1
    target_end = origin + horizon
    split_start, split_end = bounds[split]
    if input_end >= target_start:
        raise WindowBuildError("Input must end before target starts")
    if split == "train":
        if input_start < split_start or input_end > split_end or target_start < split_start or target_end > split_end:
            raise WindowBuildError("Train window crosses train boundary")
    elif split == "val":
        test_start, _ = bounds["test"]
        if target_start < split_start or target_end > split_end:
            raise WindowBuildError("Val target crosses val boundary")
        if input_start < 0 or input_end >= test_start:
            raise WindowBuildError("Val input uses invalid dates")
    elif split == "test":
        if target_start < split_start or target_end > split_end:
            raise WindowBuildError("Test target crosses test boundary")
        if input_start < 0:
            raise WindowBuildError("Test input starts before dataset")
    else:
        raise WindowBuildError(f"Unknown split: {split}")


def build_split_windows(
    unscaled: pd.DataFrame,
    scaled: pd.DataFrame,
    protocol: dict[str, Any],
    horizon: int,
    split: str,
    bounds: dict[str, tuple[int, int]],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    feature_cols = protocol["model_input_fields_order"]
    scaled_cols = scaled_feature_columns(protocol)
    origins = origin_indices_for_split(split, horizon, bounds)

    x_unscaled_list = []
    x_scaled_list = []
    y_raw_list = []
    y_scaled_list = []
    y_mask_list = []
    rows: list[dict[str, Any]] = []

    for origin in origins:
        assert_window_rules(split, origin, horizon, bounds)
        input_slice = slice(origin - INPUT_LENGTH + 1, origin + 1)
        target_slice = slice(origin + 1, origin + horizon + 1)

        mask = unscaled.iloc[target_slice][TARGET_MASK].to_numpy(dtype=np.uint8)
        observed_count = int(mask.sum())
        if observed_count < 1:
            continue

        x_unscaled = unscaled.iloc[input_slice][feature_cols].to_numpy(dtype=np.float32)
        x_scaled = scaled.iloc[input_slice][scaled_cols].to_numpy(dtype=np.float32)
        y_raw_source = unscaled.iloc[target_slice][TARGET_RAW].to_numpy(dtype=np.float32)
        y_scaled_source = scaled.iloc[target_slice][TARGET_SCALED].to_numpy(dtype=np.float32)
        y_raw = np.where(mask.astype(bool), y_raw_source, 0.0).astype(np.float32)
        y_scaled = np.where(mask.astype(bool), y_scaled_source, 0.0).astype(np.float32)

        if not np.isfinite(x_unscaled).all() or not np.isfinite(x_scaled).all():
            raise WindowBuildError("Non-finite X values found")
        if not np.isfinite(y_raw).all() or not np.isfinite(y_scaled).all():
            raise WindowBuildError("Non-finite Y values found after masking")
        if not (y_raw[mask == 0] == 0.0).all() or not (y_scaled[mask == 0] == 0.0).all():
            raise WindowBuildError("Masked target positions must be zero-filled")

        sample_id = f"h{horizon}_{split}_{len(rows):05d}"
        row = {
            "sample_id": sample_id,
            "split": split,
            "horizon": horizon,
            "forecast_origin_date": unscaled.loc[origin, "date"],
            "input_start_date": unscaled.loc[origin - INPUT_LENGTH + 1, "date"],
            "input_end_date": unscaled.loc[origin, "date"],
            "target_start_date": unscaled.loc[origin + 1, "date"],
            "target_end_date": unscaled.loc[origin + horizon, "date"],
            "observed_target_count": observed_count,
            "observed_target_ratio": observed_count / horizon,
        }
        rows.append(row)
        x_unscaled_list.append(x_unscaled)
        x_scaled_list.append(x_scaled)
        y_raw_list.append(y_raw)
        y_scaled_list.append(y_scaled)
        y_mask_list.append(mask)

    arrays = {
        "x_scaled": np.stack(x_scaled_list).astype(np.float32),
        "x_unscaled": np.stack(x_unscaled_list).astype(np.float32),
        "y_scaled": np.stack(y_scaled_list).astype(np.float32),
        "y_raw": np.stack(y_raw_list).astype(np.float32),
        "y_observed_mask": np.stack(y_mask_list).astype(np.uint8),
    }
    return arrays, rows


def save_npz_deterministic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for name in ["x_scaled", "x_unscaled", "y_scaled", "y_raw", "y_observed_mask"]:
            buffer = io.BytesIO()
            np.save(buffer, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(2026, 6, 24, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            zf.writestr(info, buffer.getvalue())


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "split",
        "horizon",
        "forecast_origin_date",
        "input_start_date",
        "input_end_date",
        "target_start_date",
        "target_end_date",
        "observed_target_count",
        "observed_target_ratio",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def expected_counts() -> dict[int, dict[str, int]]:
    return {
        90: {"train": 461, "val": 311, "test": 311},
        365: {"train": 186, "val": 36, "test": 36},
    }


def validate_counts(counts: dict[int, dict[str, int]]) -> None:
    expected = expected_counts()
    if counts != expected:
        raise WindowBuildError(f"Window counts mismatch. expected={expected}, actual={counts}")


def build_metadata(
    protocol: dict[str, Any],
    source_paths: dict[str, Path],
    counts: dict[int, dict[str, int]],
    shapes: dict[str, dict[str, list[int]]],
) -> dict[str, Any]:
    return {
        "generated_time": DETERMINISTIC_GENERATED_TIME,
        "construction_script": "src/build_forecast_windows.py",
        "source_files": {
            key: {"path": str(path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(path)}
            for key, path in source_paths.items()
        },
        "input_length": INPUT_LENGTH,
        "forecast_horizons": HORIZONS,
        "feature_order": protocol["model_input_fields_order"],
        "target_field": TARGET_RAW,
        "scaled_target_field": TARGET_SCALED,
        "target_mask_field": TARGET_MASK,
        "target_mask_semantics": "1 means the original daily target is observed; 0 means the original target is missing and y_raw/y_scaled are zero-filled only as placeholders.",
        "time_splits": protocol["time_splits"],
        "sample_counts": {str(h): counts[h] for h in HORIZONS},
        "array_shapes": shapes,
        "window_rules": {
            "train": "Input 90 days and output H days both stay completely within train.",
            "val": "Output H days stay completely within val. Historical input may use earlier train and/or val dates, never test dates.",
            "test": "Output H days stay completely within test. Historical input may use earlier train, val, and/or test dates, but never dates after the forecast origin.",
        },
        "training_note": "Short horizon H=90 and long horizon H=365 must be trained separately in later stages. No model training is performed by this stage.",
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


def main() -> None:
    args = parse_args()
    protocol = load_json(args.protocol)
    unscaled_path = project_path(protocol["outputs"]["unscaled_daily"])
    scaled_path = project_path(protocol["outputs"]["scaled_daily"])
    fit_path = project_path(protocol["outputs"]["train_fit"])

    unscaled = pd.read_csv(unscaled_path)
    scaled = pd.read_csv(scaled_path)
    validate_inputs(unscaled, scaled, protocol)
    bounds = split_bounds(unscaled, protocol)

    all_counts: dict[int, dict[str, int]] = {}
    shapes: dict[str, dict[str, list[int]]] = {}
    manifest_rows_by_horizon: dict[int, list[dict[str, Any]]] = {90: [], 365: []}

    for horizon in HORIZONS:
        all_counts[horizon] = {}
        for split in SPLITS:
            arrays, rows = build_split_windows(unscaled, scaled, protocol, horizon, split, bounds)
            all_counts[horizon][split] = int(arrays["x_scaled"].shape[0])
            out_path = PROJECT_ROOT / f"data/processed/windows_h{horizon}_{split}.npz"
            save_npz_deterministic(out_path, arrays)
            shapes[f"h{horizon}_{split}"] = {key: list(value.shape) for key, value in arrays.items()}
            manifest_rows_by_horizon[horizon].extend(rows)
            print(f"wrote {out_path} samples={arrays['x_scaled'].shape[0]}")

    validate_counts(all_counts)

    for horizon, rows in manifest_rows_by_horizon.items():
        manifest_path = PROJECT_ROOT / f"data/processed/window_manifest_h{horizon}.csv"
        write_manifest(manifest_path, rows)
        print(f"wrote {manifest_path} rows={len(rows)}")

    metadata = build_metadata(
        protocol,
        {
            "data_protocol": args.protocol.resolve(),
            "unscaled_daily": unscaled_path,
            "scaled_daily": scaled_path,
            "preprocessor_train_fit": fit_path,
        },
        all_counts,
        shapes,
    )
    metadata_path = PROJECT_ROOT / "data/processed/window_dataset_metadata.json"
    write_json(metadata_path, metadata)
    print(f"wrote {metadata_path}")
    print("counts", all_counts)


if __name__ == "__main__":
    main()
