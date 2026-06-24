#!/usr/bin/env python3
"""Prepare complete daily household power data from the UCI minute file."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data/raw/uci_household_power/household_power_consumption.txt"
INTERIM_PATH = PROJECT_ROOT / "data/interim/daily_household_power_raw.csv"
PROCESSED_PATH = PROJECT_ROOT / "data/processed/daily_features_unimputed.csv"

EXPECTED_MINUTES_PER_DAY = 1440
NUMERIC_COLUMNS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
SUM_COLUMNS = [
    "Global_active_power",
    "Global_reactive_power",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
MEAN_COLUMNS = ["Voltage", "Global_intensity"]

OUTPUT_NAMES = {
    "Global_active_power": "global_active_power_daily_sum",
    "Global_reactive_power": "global_reactive_power_daily_sum",
    "Voltage": "voltage_daily_mean",
    "Global_intensity": "global_intensity_daily_mean",
    "Sub_metering_1": "sub_metering_1_daily_sum",
    "Sub_metering_2": "sub_metering_2_daily_sum",
    "Sub_metering_3": "sub_metering_3_daily_sum",
}


@dataclass
class DailyAccumulator:
    timestamp_count: defaultdict[str, int] = field(default_factory=lambda: defaultdict(int))
    sums: dict[str, defaultdict[str, float]] = field(
        default_factory=lambda: {col: defaultdict(float) for col in NUMERIC_COLUMNS}
    )
    valid_counts: dict[str, defaultdict[str, int]] = field(
        default_factory=lambda: {col: defaultdict(int) for col in NUMERIC_COLUMNS}
    )
    total_rows: int = 0
    invalid_timestamps: int = 0
    duplicate_timestamps: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_PATH)
    parser.add_argument("--interim-output", type=Path, default=INTERIM_PATH)
    parser.add_argument("--processed-output", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--chunksize", type=int, default=200_000)
    return parser.parse_args()


def snake_valid_prefix(column: str) -> str:
    return column.lower()


def add_grouped_counts(target: defaultdict[str, int], grouped: pd.Series) -> None:
    for day, value in grouped.items():
        target[str(day)] += int(value)


def add_grouped_sums(target: defaultdict[str, float], grouped: pd.Series) -> None:
    for day, value in grouped.items():
        if not pd.isna(value):
            target[str(day)] += float(value)


def mark_first_timestamp_occurrences(timestamps: pd.Series, seen: set[int]) -> pd.Series:
    """Return True for the first occurrence of a valid timestamp, False otherwise."""
    keep = []
    for ts in timestamps:
        if pd.isna(ts):
            keep.append(False)
            continue
        key = int(ts.value)
        if key in seen:
            keep.append(False)
        else:
            seen.add(key)
            keep.append(True)
    return pd.Series(keep, index=timestamps.index, dtype=bool)


def read_and_accumulate(path: Path, chunksize: int) -> DailyAccumulator:
    if not path.exists():
        raise FileNotFoundError(f"Missing raw input: {path}")

    acc = DailyAccumulator()
    seen_timestamps: set[int] = set()

    reader = pd.read_csv(
        path,
        sep=";",
        na_values=["?"],
        keep_default_na=False,
        chunksize=chunksize,
        dtype={col: "string" for col in ["Date", "Time", *NUMERIC_COLUMNS]},
    )

    for chunk in reader:
        acc.total_rows += len(chunk)
        timestamps = pd.to_datetime(
            chunk["Date"].astype(str) + " " + chunk["Time"].astype(str),
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce",
        )
        invalid_mask = timestamps.isna()
        acc.invalid_timestamps += int(invalid_mask.sum())

        for col in NUMERIC_COLUMNS:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

        first_occurrence_mask = mark_first_timestamp_occurrences(timestamps, seen_timestamps)
        valid_timestamp_mask = timestamps.notna()
        acc.duplicate_timestamps += int((valid_timestamp_mask & ~first_occurrence_mask).sum())

        usable = chunk.loc[first_occurrence_mask, NUMERIC_COLUMNS].copy()
        usable["date"] = timestamps.loc[first_occurrence_mask].dt.date.astype(str).to_numpy()

        if usable.empty:
            continue

        day_group = usable.groupby("date", sort=True)
        add_grouped_counts(acc.timestamp_count, day_group.size())

        for col in NUMERIC_COLUMNS:
            add_grouped_counts(acc.valid_counts[col], day_group[col].count())
            add_grouped_sums(acc.sums[col], day_group[col].sum(min_count=1))

    return acc


def complete_day_strings(timestamp_count: dict[str, int]) -> list[str]:
    return sorted(
        day
        for day, count in timestamp_count.items()
        if count == EXPECTED_MINUTES_PER_DAY
    )


def aggregate_value(acc: DailyAccumulator, day: str, column: str) -> float:
    count = acc.valid_counts[column].get(day, 0)
    if count != EXPECTED_MINUTES_PER_DAY:
        return math.nan
    value_sum = acc.sums[column].get(day, math.nan)
    if column in MEAN_COLUMNS:
        return value_sum / count
    return value_sum


def build_interim_frame(acc: DailyAccumulator) -> pd.DataFrame:
    rows = []
    for day in complete_day_strings(acc.timestamp_count):
        row: dict[str, float | int | str] = {
            "date": day,
            "expected_minutes": EXPECTED_MINUTES_PER_DAY,
            "observed_unique_minutes": acc.timestamp_count[day],
        }

        for col in NUMERIC_COLUMNS:
            prefix = snake_valid_prefix(col)
            valid = acc.valid_counts[col].get(day, 0)
            row[f"{prefix}_valid_minutes"] = valid
            row[f"{prefix}_valid_ratio"] = valid / EXPECTED_MINUTES_PER_DAY

        for col in SUM_COLUMNS + MEAN_COLUMNS:
            row[OUTPUT_NAMES[col]] = aggregate_value(acc, day, col)

        gap_sum = row["global_active_power_daily_sum"]
        row["global_active_energy_kwh"] = (
            gap_sum / 60.0 if not pd.isna(gap_sum) else math.nan
        )

        required = [
            "global_active_energy_kwh",
            "sub_metering_1_daily_sum",
            "sub_metering_2_daily_sum",
            "sub_metering_3_daily_sum",
        ]
        if all(not pd.isna(row[name]) for name in required):
            row["sub_metering_remainder_daily_sum_wh"] = (
                row["global_active_energy_kwh"] * 1000.0
                - row["sub_metering_1_daily_sum"]
                - row["sub_metering_2_daily_sum"]
                - row["sub_metering_3_daily_sum"]
            )
        else:
            row["sub_metering_remainder_daily_sum_wh"] = math.nan

        rows.append(row)

    frame = pd.DataFrame(rows)
    ordered = [
        "date",
        "expected_minutes",
        "observed_unique_minutes",
    ]
    for col in NUMERIC_COLUMNS:
        prefix = snake_valid_prefix(col)
        ordered.extend([f"{prefix}_valid_minutes", f"{prefix}_valid_ratio"])
    ordered.extend(
        [
            "global_active_power_daily_sum",
            "global_active_energy_kwh",
            "global_reactive_power_daily_sum",
            "voltage_daily_mean",
            "global_intensity_daily_mean",
            "sub_metering_1_daily_sum",
            "sub_metering_2_daily_sum",
            "sub_metering_3_daily_sum",
            "sub_metering_remainder_daily_sum_wh",
        ]
    )
    return frame[ordered]


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    dates = pd.to_datetime(out["date"], format="%Y-%m-%d")
    out["year"] = dates.dt.year
    out["month"] = dates.dt.month
    out["day_of_week"] = dates.dt.dayofweek
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(int)
    out["day_of_year"] = dates.dt.dayofyear
    denominator = np.where(dates.dt.is_leap_year, 366.0, 365.0)
    angle = 2.0 * np.pi * (out["day_of_year"].to_numpy() - 1) / denominator
    out["day_of_year_sin"] = np.sin(angle)
    out["day_of_year_cos"] = np.cos(angle)
    return out


def build_processed_frame(interim: pd.DataFrame) -> pd.DataFrame:
    processed = interim.rename(
        columns={
            "global_active_power_daily_sum": "target_global_active_power_daily_sum"
        }
    )
    processed = add_calendar_features(processed)
    ordered = [
        "date",
        "target_global_active_power_daily_sum",
        "global_active_energy_kwh",
        "global_reactive_power_daily_sum",
        "voltage_daily_mean",
        "global_intensity_daily_mean",
        "sub_metering_1_daily_sum",
        "sub_metering_2_daily_sum",
        "sub_metering_3_daily_sum",
        "sub_metering_remainder_daily_sum_wh",
        "year",
        "month",
        "day_of_week",
        "is_weekend",
        "day_of_year",
        "day_of_year_sin",
        "day_of_year_cos",
        "expected_minutes",
        "observed_unique_minutes",
    ]
    valid_columns = [
        col
        for col in processed.columns
        if col.endswith("_valid_minutes") or col.endswith("_valid_ratio")
    ]
    return processed[ordered + valid_columns]


def validate_outputs(interim: pd.DataFrame, processed: pd.DataFrame) -> None:
    if len(interim) != EXPECTED_MINUTES_PER_DAY:
        raise ValueError(f"Expected 1440 complete daily rows, got {len(interim)}")
    dates = pd.to_datetime(interim["date"], format="%Y-%m-%d")
    if dates.duplicated().any():
        raise ValueError("Duplicate dates found in interim output")
    if not (dates.diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("Dates are not continuous in interim output")
    if str(dates.iloc[0].date()) != "2006-12-17":
        raise ValueError(f"Unexpected first date: {dates.iloc[0].date()}")
    if str(dates.iloc[-1].date()) != "2010-11-25":
        raise ValueError(f"Unexpected last date: {dates.iloc[-1].date()}")
    required_processed = {
        "date",
        "target_global_active_power_daily_sum",
        "global_active_energy_kwh",
        "sub_metering_remainder_daily_sum_wh",
        "year",
        "month",
        "day_of_week",
        "is_weekend",
        "day_of_year",
        "day_of_year_sin",
        "day_of_year_cos",
    }
    missing = required_processed.difference(processed.columns)
    if missing:
        raise ValueError(f"Missing processed columns: {sorted(missing)}")

    formula_mask = interim[
        [
            "global_active_energy_kwh",
            "sub_metering_1_daily_sum",
            "sub_metering_2_daily_sum",
            "sub_metering_3_daily_sum",
            "sub_metering_remainder_daily_sum_wh",
        ]
    ].notna().all(axis=1)
    if formula_mask.any():
        expected = (
            interim.loc[formula_mask, "global_active_energy_kwh"] * 1000.0
            - interim.loc[formula_mask, "sub_metering_1_daily_sum"]
            - interim.loc[formula_mask, "sub_metering_2_daily_sum"]
            - interim.loc[formula_mask, "sub_metering_3_daily_sum"]
        )
        actual = interim.loc[formula_mask, "sub_metering_remainder_daily_sum_wh"]
        if not np.allclose(expected.to_numpy(), actual.to_numpy(), rtol=1e-10, atol=1e-7):
            raise ValueError("Remainder formula validation failed")


def missing_day_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {
        col: int(frame[col].isna().sum())
        for col in frame.columns
        if col != "date" and pd.api.types.is_numeric_dtype(frame[col])
    }


def missing_runs(dates: Iterable[str], missing_mask: Iterable[bool]) -> list[tuple[str, str, int]]:
    runs: list[tuple[str, str, int]] = []
    start = None
    prev = None
    length = 0
    for day, is_missing in zip(dates, missing_mask):
        if is_missing:
            if start is None:
                start = day
                length = 1
            else:
                length += 1
            prev = day
        elif start is not None:
            runs.append((start, prev, length))
            start = None
            prev = None
            length = 0
    if start is not None:
        runs.append((start, prev, length))
    return runs


def print_summary(acc: DailyAccumulator, interim: pd.DataFrame, processed: pd.DataFrame) -> None:
    print("minute_rows", acc.total_rows)
    print("invalid_timestamps", acc.invalid_timestamps)
    print("duplicate_timestamps", acc.duplicate_timestamps)
    print("interim_shape", interim.shape)
    print("processed_shape", processed.shape)
    print("date_range", interim["date"].iloc[0], interim["date"].iloc[-1])
    print("missing_day_counts_interim")
    for col, count in missing_day_counts(interim).items():
        if count:
            print(f"{col}: {count}")
    print("head_5_interim")
    print(interim.head(5).to_string(index=False))
    print("tail_5_interim")
    print(interim.tail(5).to_string(index=False))


def main() -> None:
    args = parse_args()
    acc = read_and_accumulate(args.input, args.chunksize)
    interim = build_interim_frame(acc)
    processed = build_processed_frame(interim)
    validate_outputs(interim, processed)

    args.interim_output.parent.mkdir(parents=True, exist_ok=True)
    args.processed_output.parent.mkdir(parents=True, exist_ok=True)
    interim.to_csv(args.interim_output, index=False)
    processed.to_csv(args.processed_output, index=False)
    print_summary(acc, interim, processed)
    print(f"wrote {args.interim_output}")
    print(f"wrote {args.processed_output}")


if __name__ == "__main__":
    main()
