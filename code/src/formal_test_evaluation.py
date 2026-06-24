#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate_forecast import build_model_from_checkpoint
from forecast_dataset import ForecastWindowDataset
from masked_metrics import inverse_transform_target, masked_mae_numpy, masked_mse_numpy
from train_utils import enforce_single_gpu0, load_json, sha256_file, write_json
from formal_experiment_launcher import ROOT, PLAN_PATH, MANIFEST_PATH, validate_plan

AMENDMENT_PATH = ROOT / "outputs/formal/formal_test_evaluation_amendment.json"
LOCK_PATH = ROOT / "outputs/formal/formal_test_execution_lock.json"
LOCK_AMENDMENT_PATH = ROOT / "outputs/formal/formal_test_execution_lock_amendment.json"
MODEL_TYPES = {"lstm_direct", "transformer_direct", "decomp_tcn_transformer_direct"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--confirm-formal-test", action="store_true")
    return p.parse_args()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def atomic_write_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def load_plan():
    plan = load_json(PLAN_PATH)
    validate_plan(plan)
    return plan


def test_npz(horizon: int) -> str:
    return f"data/processed/windows_h{horizon}_test.npz"


def test_out_dir(run: dict[str, Any]) -> Path:
    return ROOT / f"outputs/formal/test/{run['model_type']}/h{run['horizon']}/seed{run['seed']}"


def train_run_complete(run: dict[str, Any]) -> bool:
    out = ROOT / run["output_dir"]
    status = out / "run_status.json"
    if not status.exists():
        return False
    st = load_json(status)
    return st.get("status") == "completed" and (out / "best_checkpoint.pt").exists()


def command_for_test(run: dict[str, Any]) -> str:
    ckpt = ROOT / run["output_dir"] / "best_checkpoint.pt"
    return " ".join([
        "CUDA_VISIBLE_DEVICES=0", "python", "src/evaluate_forecast.py",
        "--checkpoint", str(ckpt.relative_to(ROOT)),
        "--npz", test_npz(run["horizon"]),
        "--split", "test", "--allow-test-evaluation", "--device", "cuda",
    ])


def load_amendment() -> dict[str, Any]:
    if not AMENDMENT_PATH.exists():
        raise FileNotFoundError(f"missing amendment: {AMENDMENT_PATH}")
    return load_json(AMENDMENT_PATH)



def load_lock() -> dict[str, Any]:
    if not LOCK_PATH.exists():
        raise FileNotFoundError(f"missing test execution lock: {LOCK_PATH}")
    return load_json(LOCK_PATH)


def load_lock_amendment() -> dict[str, Any]:
    if not LOCK_AMENDMENT_PATH.exists():
        raise FileNotFoundError(f"missing lock amendment: {LOCK_AMENDMENT_PATH}")
    return load_json(LOCK_AMENDMENT_PATH)


def validate_test_execution_lock(read_data_files: bool) -> dict[str, Any]:
    lock = load_lock()
    lock_amendment = load_lock_amendment()
    if sha256_file(MANIFEST_PATH) != lock["current_formal_manifest_sha256"]:
        raise RuntimeError("current formal manifest SHA does not match lock")
    if sha256_file(AMENDMENT_PATH) != lock["stage_7_5_amendment_sha256"]:
        raise RuntimeError("stage 7.5 amendment SHA does not match lock")
    if lock_amendment["test_execution_lock_sha256"] != sha256_file(LOCK_PATH):
        raise RuntimeError("lock amendment does not match current lock SHA")
    if lock_amendment["stage_7_5_amendment_sha256"] != lock["stage_7_5_amendment_sha256"]:
        raise RuntimeError("lock amendment stage 7.5 SHA mismatch")
    allowed = lock_amendment["allowed_changed_files"]
    current_writer = sha256_file(ROOT / "src/formal_test_evaluation.py")
    if current_writer != allowed["src/formal_test_evaluation.py"]["amended_sha256"]:
        raise RuntimeError("formal test writer SHA does not match lock amendment")
    eval_sha = sha256_file(ROOT / "src/evaluate_forecast.py")
    if eval_sha != allowed["src/evaluate_forecast.py"]["amended_sha256"]:
        raise RuntimeError("evaluate_forecast SHA does not match lock amendment")
    manifest = load_json(MANIFEST_PATH)
    drift = []
    for rel, info in manifest["files"].items():
        if not read_data_files and rel.startswith("data/processed/windows_h") and rel.endswith("_test.npz"):
            continue
        if sha256_file(ROOT / rel) != info["sha256"]:
            drift.append(rel)
    if drift:
        raise RuntimeError("manifest inventory drift: " + ",".join(drift[:5]))
    for item in lock["checkpoint_inventory"]:
        ckpt_path = ROOT / item["best_checkpoint_path"]
        if sha256_file(ckpt_path) != item["best_checkpoint_sha256"]:
            raise RuntimeError(f"checkpoint drift: {item['run_id']}")
        summary = load_json(ROOT / item["summary_path"])
        if summary.get("horizon") != item["horizon"] or summary.get("seed") != item["seed"]:
            raise RuntimeError(f"summary identity drift: {item['run_id']}")
        if summary.get("model_type", "lstm_direct") != item["model_type"]:
            raise RuntimeError(f"summary model drift: {item['run_id']}")
    return {"lock": lock, "lock_amendment": lock_amendment}

def validate_amended_fingerprints(read_data_files: bool) -> dict[str, Any]:
    base = load_json(MANIFEST_PATH)
    amendment = load_amendment()
    allowed = amendment.get("allowed_changed_files", {})
    drift = []
    for rel, info in base["files"].items():
        if not read_data_files and rel.startswith("data/processed/windows_h") and rel.endswith("_test.npz"):
            continue
        cur = sha256_file(ROOT / rel)
        if rel in allowed:
            amended = allowed[rel].get("amended_sha256")
            original = allowed[rel].get("original_sha256")
            if original != info["sha256"]:
                drift.append({"path": rel, "error": "amendment original_sha256 does not match base manifest"})
            if cur != amended:
                drift.append({"path": rel, "error": "allowed file does not match amended_sha256", "actual": cur, "expected": amended})
        elif cur != info["sha256"]:
            drift.append({"path": rel, "error": "unexpected drift", "actual": cur, "expected": info["sha256"]})
    # formal_test_evaluation.py was omitted from the stage 7 base manifest; amendment records that explicitly.
    for rel, info in allowed.items():
        if rel not in base["files"]:
            cur = sha256_file(ROOT / rel)
            if cur != info.get("amended_sha256"):
                drift.append({"path": rel, "error": "allowed non-manifest file does not match amended_sha256"})
    if drift:
        raise RuntimeError("fingerprint validation failed: " + json.dumps(drift, ensure_ascii=False))
    return amendment


def assert_ready_for_test(plan: dict[str, Any]) -> dict[str, Any]:
    gpu_info = enforce_single_gpu0()
    lock_bundle = validate_test_execution_lock(read_data_files=True)
    amendment = load_amendment()
    incomplete = [r["run_id"] for r in plan["runs"] if not train_run_complete(r)]
    if incomplete:
        raise RuntimeError("train+val incomplete: " + ",".join(incomplete[:5]))
    for run in plan["runs"]:
        out = ROOT / run["output_dir"]
        summary = load_json(out / "summary.json")
        metadata = load_json(out / "run_metadata.json")
        if summary.get("test_evaluated") is not False or metadata.get("test_data_loaded") is not False:
            raise RuntimeError(f"training output already reports test use: {run['run_id']}")
    return {**gpu_info, "amendment": amendment, **lock_bundle}


def complete_result_is_valid(run: dict[str, Any], out: Path, amendment_sha: str, checkpoint_path: Path | None = None) -> bool:
    metrics_path = out / "test_metrics.json"
    preds_path = out / "test_predictions.npz"
    meta_path = out / "test_evaluation_metadata.json"
    if not (metrics_path.exists() and preds_path.exists() and meta_path.exists()):
        return False
    try:
        metrics = load_json(metrics_path)
        meta = load_json(meta_path)
        ckpt_sha = sha256_file(checkpoint_path or (ROOT / run["output_dir"] / "best_checkpoint.pt"))
        required = ["test_masked_mse_raw", "test_masked_mae_raw", "test_observed_count", "test_observed_ratio"]
        if any(not math.isfinite(float(metrics[k])) for k in required[:2]):
            return False
        if metrics.get("checkpoint_sha256") != ckpt_sha or meta.get("checkpoint_sha256") != ckpt_sha:
            return False
        if metrics.get("stage_7_5_amendment_sha256") != amendment_sha:
            return False
        if "formal_test_execution_lock_sha256" not in metrics or "stage_7_6_lock_amendment_sha256" not in metrics:
            return False
        with np.load(preds_path) as data:
            for key in ["prediction_scaled", "prediction_raw", "y_raw", "y_observed_mask", "model", "horizon", "seed", "checkpoint_sha256"]:
                if key not in data.files:
                    return False
        return True
    except Exception:
        return False


def evaluate_checkpoint_to_arrays(checkpoint_path: Path, npz_path: Path, device: torch.device) -> dict[str, Any]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    dataset = ForecastWindowDataset(npz_path, horizon=ckpt["horizon"])
    loader = DataLoader(dataset, batch_size=ckpt["config"]["training"]["batch_size"], shuffle=False)
    model = build_model_from_checkpoint(ckpt).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    scaler = ckpt["target_scaling_parameters"]
    pred_scaled_all, pred_raw_all, y_raw_all, mask_all = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            pred_scaled = model(batch["x_scaled"].to(device)).cpu().numpy().astype(np.float32)
            pred_raw = inverse_transform_target(pred_scaled, scaler["mean"], scaler["scale"]).astype(np.float32)
            pred_scaled_all.append(pred_scaled)
            pred_raw_all.append(pred_raw)
            y_raw_all.append(batch["y_raw"].numpy().astype(np.float32))
            mask_all.append(batch["y_observed_mask"].numpy().astype(np.uint8))
    prediction_scaled = np.concatenate(pred_scaled_all)
    prediction_raw = np.concatenate(pred_raw_all)
    y_raw = np.concatenate(y_raw_all)
    mask = np.concatenate(mask_all).astype(np.uint8)
    mse = masked_mse_numpy(prediction_raw, y_raw, mask)
    mae = masked_mae_numpy(prediction_raw, y_raw, mask)
    if not (math.isfinite(mse) and math.isfinite(mae)):
        raise RuntimeError("non-finite test metric")
    return {
        "checkpoint": ckpt,
        "prediction_scaled": prediction_scaled,
        "prediction_raw": prediction_raw,
        "y_raw": y_raw,
        "mask": mask,
        "test_masked_mse_raw": mse,
        "test_masked_mae_raw": mae,
        "test_observed_count": int(mask.astype(bool).sum()),
        "test_observed_ratio": float(mask.astype(bool).sum() / mask.size),
    }



def _write_json_file(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


def write_test_result_explicit(
    run: dict[str, Any],
    out: Path,
    checkpoint_path: Path,
    npz_path: Path,
    gpu_info: dict[str, Any],
    amendment: dict[str, Any],
    simulate_failure_before_commit: bool = False,
) -> str:
    out.mkdir(parents=True, exist_ok=True)
    amendment_sha = sha256_file(AMENDMENT_PATH)
    if complete_result_is_valid(run, out, amendment_sha, checkpoint_path):
        return "skipped"
    ckpt_sha = sha256_file(checkpoint_path)
    device = torch.device("cuda:0")
    stdout_buffer, stderr_buffer = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stderr_buffer):
        result = evaluate_checkpoint_to_arrays(checkpoint_path, npz_path, device)
    ckpt = result["checkpoint"]
    model_type = ckpt.get("model_type", ckpt["config"].get("model_type", "lstm_direct"))
    metrics = {
        "model_type": model_type,
        "horizon": int(run["horizon"]),
        "seed": int(run["seed"]),
        "checkpoint_sha256": ckpt_sha,
        "base_formal_manifest_sha256": amendment["base_manifest_sha256"],
        "current_formal_manifest_sha256": sha256_file(MANIFEST_PATH),
        "formal_test_execution_lock_sha256": sha256_file(LOCK_PATH),
        "stage_7_5_amendment_sha256": amendment_sha,
        "stage_7_6_lock_amendment_sha256": sha256_file(LOCK_AMENDMENT_PATH),
        "test_masked_mse_raw": result["test_masked_mse_raw"],
        "test_masked_mae_raw": result["test_masked_mae_raw"],
        "test_observed_count": result["test_observed_count"],
        "test_observed_ratio": result["test_observed_ratio"],
        "actual_device": gpu_info["actual_device"],
        "gpu_name": gpu_info["gpu_name"],
        "cuda_visible_devices": gpu_info["CUDA_VISIBLE_DEVICES"],
        "single_gpu_only": True,
    }
    metadata = {
        **metrics,
        "run_id": run["run_id"],
        "evaluated_time_unix": time.time(),
        "test_npz": str(npz_path),
        "test_npz_sha256": sha256_file(npz_path),
    }
    tmp_suffix = f".tmp.{os.getpid()}"
    tmp_metrics = out / ("test_metrics.json" + tmp_suffix)
    tmp_preds = out / ("test_predictions.npz" + tmp_suffix)
    tmp_meta = out / ("test_evaluation_metadata.json" + tmp_suffix)
    tmp_stdout = out / ("stdout.log" + tmp_suffix)
    tmp_stderr = out / ("stderr.log" + tmp_suffix)
    tmp_paths = [tmp_metrics, tmp_preds, tmp_meta, tmp_stdout, tmp_stderr]
    try:
        _write_json_file(tmp_metrics, metrics)
        with tmp_preds.open("wb") as f:
            np.savez(
                f,
                prediction_scaled=result["prediction_scaled"].astype(np.float32),
                prediction_raw=result["prediction_raw"].astype(np.float32),
                y_raw=result["y_raw"].astype(np.float32),
                y_observed_mask=result["mask"].astype(np.uint8),
                model=np.array(model_type),
                horizon=np.array(int(run["horizon"]), dtype=np.int32),
                seed=np.array(int(run["seed"]), dtype=np.int32),
                checkpoint_sha256=np.array(ckpt_sha),
            )
        _write_json_file(tmp_meta, metadata)
        tmp_stdout.write_text(stdout_buffer.getvalue() + json.dumps(metrics, sort_keys=True) + "\n", encoding="utf-8")
        tmp_stderr.write_text(stderr_buffer.getvalue(), encoding="utf-8")
        if simulate_failure_before_commit:
            raise RuntimeError("simulated failure before atomic commit")
        os.replace(tmp_preds, out / "test_predictions.npz")
        os.replace(tmp_meta, out / "test_evaluation_metadata.json")
        os.replace(tmp_stdout, out / "stdout.log")
        os.replace(tmp_stderr, out / "stderr.log")
        os.replace(tmp_metrics, out / "test_metrics.json")
    except Exception:
        for path in tmp_paths:
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
        raise
    return "completed"


def write_test_result(run: dict[str, Any], out: Path, gpu_info: dict[str, Any], amendment: dict[str, Any]) -> str:
    return write_test_result_explicit(
        run=run,
        out=out,
        checkpoint_path=ROOT / run["output_dir"] / "best_checkpoint.pt",
        npz_path=ROOT / test_npz(run["horizon"]),
        gpu_info=gpu_info,
        amendment=amendment,
    )

def main():
    args = parse_args()
    plan = load_plan()
    if args.dry_run:
        validate_test_execution_lock(read_data_files=False)
        for run in plan["runs"]:
            print(command_for_test(run) + " > " + str(test_out_dir(run) / "stdout.log"))
        return
    if not args.confirm_formal_test:
        raise SystemExit("Refusing formal test without --confirm-formal-test")
    ready = assert_ready_for_test(plan)
    gpu_info = {k: ready[k] for k in ["CUDA_VISIBLE_DEVICES", "cuda_available", "cuda_device_count", "actual_device", "gpu_name", "single_gpu_only"]}
    amendment = ready["amendment"]
    counts = {"completed": 0, "skipped": 0}
    for run in plan["runs"]:
        status = write_test_result(run, test_out_dir(run), gpu_info, amendment)
        counts[status] += 1
        print(status, run["run_id"])
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
