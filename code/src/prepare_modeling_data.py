#!/usr/bin/env python3
"""Prepare split-aware daily modeling inputs without constructing windows."""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/data_protocol.json"

RAW_PHYSICAL_FIELDS = [
    "target_global_active_power_daily_sum",
    "global_reactive_power_daily_sum",
    "voltage_daily_mean",
    "global_intensity_daily_mean",
    "sub_metering_1_daily_sum",
    "sub_metering_2_daily_sum",
    "sub_metering_3_daily_sum",
]
REMAINDER_FIELD = "sub_metering_remainder_daily_sum_wh"
TARGET_INPUT_FIELD = "target_global_active_power_daily_sum"
TARGET_RAW_FIELD = "target_global_active_power_daily_sum_raw"
TARGET_SCALED_FIELD = "target_global_active_power_daily_sum_scaled"
TARGET_MASK_FIELD = "target_observed_mask"


class ProtocolError(ValueError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def load_protocol(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def project_path(relative_path: str) -> Path:
    return PROJECT_ROOT / relative_path


def add_day_of_week_cyclical(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    angle = 2.0 * np.pi * out["day_of_week"].to_numpy(dtype=float) / 7.0
    out["day_of_week_sin"] = np.sin(angle)
    out["day_of_week_cos"] = np.cos(angle)
    return out


def assign_splits(df: pd.DataFrame, protocol: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    dates = pd.to_datetime(out["date"], format="%Y-%m-%d")
    out["split"] = pd.NA
    for split, spec in protocol["time_splits"].items():
        start = pd.Timestamp(spec["start"])
        end = pd.Timestamp(spec["end"])
        mask = (dates >= start) & (dates <= end)
        out.loc[mask, "split"] = split
    if out["split"].isna().any():
        missing_dates = out.loc[out["split"].isna(), "date"].tolist()
        raise ProtocolError(f"Dates not covered by split protocol: {missing_dates[:5]}")
    return out


def validate_split_protocol(df: pd.DataFrame, protocol: dict[str, Any]) -> None:
    if len(df) != 1440:
        raise ProtocolError(f"Expected 1440 total rows, got {len(df)}")
    dates = pd.to_datetime(df["date"], format="%Y-%m-%d")
    if int(df["date"].duplicated().sum()) != 0:
        raise ProtocolError("Duplicate dates found")
    if not (dates.diff().dropna() == pd.Timedelta(days=1)).all():
        raise ProtocolError("Dates are not continuous")

    seen: set[str] = set()
    for split, spec in protocol["time_splits"].items():
        part = df[df["split"] == split]
        if len(part) != int(spec["days"]):
            raise ProtocolError(f"Split {split} expected {spec['days']} rows, got {len(part)}")
        if part["date"].iloc[0] != spec["start"] or part["date"].iloc[-1] != spec["end"]:
            raise ProtocolError(f"Split {split} date range mismatch")
        overlap = seen.intersection(set(part["date"]))
        if overlap:
            raise ProtocolError(f"Split overlap found: {sorted(overlap)[:5]}")
        seen.update(part["date"])
    if len(seen) != len(df):
        raise ProtocolError("Split coverage does not match full frame")


def compute_train_medians(df: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    train = df[df["split"] == "train"]
    medians: dict[str, float] = {}
    for col in columns:
        median = train[col].dropna().median()
        if pd.isna(median):
            raise ProtocolError(f"Cannot compute train median for {col}")
        medians[col] = float(median)
    return medians


def forward_fill_history_inputs(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int], dict[str, float]]:
    out = df.sort_values("date").copy()
    fill_base_cols = [
        "global_active_power_daily_sum",
        "global_reactive_power_daily_sum",
        "voltage_daily_mean",
        "global_intensity_daily_mean",
        "sub_metering_1_daily_sum",
        "sub_metering_2_daily_sum",
        "sub_metering_3_daily_sum",
    ]
    medians = compute_train_medians(out, fill_base_cols)
    fill_counts: dict[str, int] = {}

    for col in fill_base_cols:
        before = out[col].copy()
        filled = before.ffill()
        leading_mask = filled.isna()
        if leading_mask.any():
            filled = filled.fillna(medians[col])
        out[col] = filled
        fill_counts[col] = int(before.isna().sum())

    before_remainder = out[REMAINDER_FIELD].copy()
    out[REMAINDER_FIELD] = (
        out["global_active_power_daily_sum"] * 1000.0 / 60.0
        - out["sub_metering_1_daily_sum"]
        - out["sub_metering_2_daily_sum"]
        - out["sub_metering_3_daily_sum"]
    )
    fill_counts[REMAINDER_FIELD] = int(before_remainder.isna().sum())
    return out, fill_counts, medians


def fit_standardization(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    train = df[df["split"] == "train"]
    params: dict[str, dict[str, float]] = {}
    for col in columns:
        values = train[col].astype(float)
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        if not math.isfinite(mean) or not math.isfinite(std):
            raise ProtocolError(f"Invalid standardization stats for {col}")
        scale = std if std > 0.0 else 1.0
        params[col] = {"mean": mean, "std": std, "scale": scale}
    return params


def apply_standardization(df: pd.DataFrame, params: dict[str, dict[str, float]]) -> pd.DataFrame:
    out = df.copy()
    for col, stat in params.items():
        out[f"{col}_scaled"] = (out[col].astype(float) - stat["mean"]) / stat["scale"]
    return out


def fit_target_scaler(df: pd.DataFrame) -> dict[str, float]:
    train_obs = df[(df["split"] == "train") & (df[TARGET_MASK_FIELD] == 1)][TARGET_RAW_FIELD].astype(float)
    if train_obs.empty:
        raise ProtocolError("No observed training labels for target scaler")
    mean = float(train_obs.mean())
    std = float(train_obs.std(ddof=0))
    scale = std if std > 0.0 else 1.0
    return {"mean": mean, "std": std, "scale": scale, "observed_train_rows": int(train_obs.shape[0])}


def apply_target_scaling(df: pd.DataFrame, target_scaler: dict[str, float]) -> pd.DataFrame:
    out = df.copy()
    scaled = (out[TARGET_RAW_FIELD].astype(float) - target_scaler["mean"]) / target_scaler["scale"]
    out[TARGET_SCALED_FIELD] = scaled.where(out[TARGET_MASK_FIELD] == 1, np.nan)
    return out


def validate_modeling_outputs(
    unscaled: pd.DataFrame,
    scaled: pd.DataFrame,
    protocol: dict[str, Any],
    fill_counts: dict[str, int],
) -> None:
    validate_split_protocol(unscaled, protocol)
    validate_split_protocol(scaled, protocol)

    feature_cols = protocol["model_input_fields_order"]
    for col in feature_cols:
        if col not in unscaled.columns:
            raise ProtocolError(f"Missing unscaled feature column: {col}")
        values = unscaled[col].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ProtocolError(f"Non-finite values in unscaled feature: {col}")

    for col in protocol["continuous_model_input_fields"]:
        scaled_col = f"{col}_scaled"
        if scaled_col not in scaled.columns:
            raise ProtocolError(f"Missing scaled feature column: {scaled_col}")
        values = scaled[scaled_col].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ProtocolError(f"Non-finite values in scaled feature: {scaled_col}")

    raw_missing = unscaled[TARGET_RAW_FIELD].isna()
    if not (unscaled[TARGET_MASK_FIELD].to_numpy() == (~raw_missing).astype(int).to_numpy()).all():
        raise ProtocolError("target_observed_mask does not match raw target missingness")
    if not scaled.loc[raw_missing, TARGET_SCALED_FIELD].isna().all():
        raise ProtocolError("Missing raw targets must remain NaN after target scaling")

    expected_remainder = (
        unscaled["global_active_power_daily_sum"] * 1000.0 / 60.0
        - unscaled["sub_metering_1_daily_sum"]
        - unscaled["sub_metering_2_daily_sum"]
        - unscaled["sub_metering_3_daily_sum"]
    )
    if not np.allclose(
        expected_remainder.to_numpy(dtype=float),
        unscaled[REMAINDER_FIELD].to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-7,
    ):
        raise ProtocolError("Filled remainder does not match formula")

    if any(count < 0 for count in fill_counts.values()):
        raise ProtocolError("Invalid negative fill count")


def prepare_frames(input_df: pd.DataFrame, protocol: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    df = input_df.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
    df = df.sort_values("date").reset_index(drop=True)
    df = add_day_of_week_cyclical(df)
    df = assign_splits(df, protocol)

    # Preserve target labels before any input filling. This label is never filled.
    df[TARGET_RAW_FIELD] = df[TARGET_INPUT_FIELD]
    df[TARGET_MASK_FIELD] = df[TARGET_RAW_FIELD].notna().astype(int)
    df["global_active_power_daily_sum"] = df[TARGET_INPUT_FIELD]

    df["measurement_missing_flag"] = df[RAW_PHYSICAL_FIELDS].isna().any(axis=1).astype(int)

    validate_split_protocol(df, protocol)
    filled, fill_counts, train_medians = forward_fill_history_inputs(df)

    input_scalers = fit_standardization(filled, protocol["continuous_model_input_fields"])
    target_scaler = fit_target_scaler(filled)
    scaled = apply_standardization(filled, input_scalers)
    scaled = apply_target_scaling(scaled, target_scaler)
    unscaled = apply_target_scaling(filled, target_scaler)

    base_cols = [
        "date",
        "split",
        TARGET_RAW_FIELD,
        TARGET_MASK_FIELD,
    ]
    feature_cols = protocol["model_input_fields_order"]
    scaled_feature_cols = [f"{col}_scaled" for col in protocol["continuous_model_input_fields"]]
    unscaled_cols = base_cols + feature_cols + [TARGET_SCALED_FIELD]
    scaled_cols = base_cols + feature_cols + scaled_feature_cols + [TARGET_SCALED_FIELD]

    unscaled_out = unscaled[unscaled_cols].copy()
    scaled_out = scaled[scaled_cols].copy()
    validate_modeling_outputs(unscaled_out, scaled_out, protocol, fill_counts)

    fit_payload = {
        "protocol_file": "configs/data_protocol.json",
        "input_file": protocol["input_file"],
        "created_by": "src/prepare_modeling_data.py",
        "time_splits": deepcopy(protocol["time_splits"]),
        "model_input_fields_order": protocol["model_input_fields_order"],
        "continuous_model_input_fields": protocol["continuous_model_input_fields"],
        "binary_unscaled_model_input_fields": protocol["binary_unscaled_model_input_fields"],
        "train_medians_for_initial_forward_fill_fallback": train_medians,
        "forward_fill_missing_counts": fill_counts,
        "input_standardization_train_fit": input_scalers,
        "target_standardization_train_observed_fit": target_scaler,
        "target_observed_counts_by_split": {
            split: int((unscaled_out.loc[unscaled_out["split"] == split, TARGET_MASK_FIELD] == 1).sum())
            for split in protocol["time_splits"]
        },
        "target_missing_counts_by_split": {
            split: int((unscaled_out.loc[unscaled_out["split"] == split, TARGET_MASK_FIELD] == 0).sum())
            for split in protocol["time_splits"]
        },
        "notes": [
            "No model windows are constructed in stage 2.",
            "No model training is performed in stage 2.",
            "Validation and test rows are never used to fit medians, means, standard deviations, or target scaling statistics.",
            "global_active_energy_kwh is excluded from model inputs."
        ],
    }
    return unscaled_out, scaled_out, fit_payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


def print_summary(unscaled: pd.DataFrame, protocol: dict[str, Any], fit_payload: dict[str, Any]) -> None:
    print("split_summary")
    for split in protocol["time_splits"]:
        part = unscaled[unscaled["split"] == split]
        print(split, part["date"].iloc[0], part["date"].iloc[-1], len(part))
    print("feature_count", len(protocol["model_input_fields_order"]))
    print("features", ",".join(protocol["model_input_fields_order"]))
    print("target_missing_counts_by_split")
    for split, count in fit_payload["target_missing_counts_by_split"].items():
        print(split, count)
    print("forward_fill_missing_counts")
    for col, count in fit_payload["forward_fill_missing_counts"].items():
        print(col, count)


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args.config)
    input_path = project_path(protocol["input_file"])
    unscaled_path = project_path(protocol["outputs"]["unscaled_daily"])
    scaled_path = project_path(protocol["outputs"]["scaled_daily"])
    fit_path = project_path(protocol["outputs"]["train_fit"])

    source = pd.read_csv(input_path)
    unscaled, scaled, fit_payload = prepare_frames(source, protocol)

    unscaled_path.parent.mkdir(parents=True, exist_ok=True)
    scaled_path.parent.mkdir(parents=True, exist_ok=True)
    unscaled.to_csv(unscaled_path, index=False)
    scaled.to_csv(scaled_path, index=False)
    write_json(fit_path, fit_payload)

    print_summary(unscaled, protocol, fit_payload)
    print(f"wrote {unscaled_path}")
    print(f"wrote {scaled_path}")
    print(f"wrote {fit_path}")


if __name__ == "__main__":
    main()
