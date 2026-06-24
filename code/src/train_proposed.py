#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from forecast_dataset import ForecastWindowDataset
from masked_metrics import inverse_transform_target, masked_mae_numpy, masked_mse_numpy, masked_mse_torch
from models import DecompTCNTransformerDirect
from train_utils import count_parameters, device_info, enforce_single_gpu0, load_json, set_global_seed, sha256_file, write_json

MODEL_TYPE = "decomp_tcn_transformer_direct"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-epochs", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--batch-size", type=int)
    return p.parse_args()


def load_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_json(args.config)
    if cfg.get("model_type") != MODEL_TYPE:
        raise ValueError(f"config must set model_type={MODEL_TYPE}")
    if cfg.get("device") != "cuda:0":
        raise ValueError("proposed training requires device cuda:0")
    if args.max_epochs is not None:
        cfg["training"]["max_epochs"] = args.max_epochs
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    cfg["config_path"] = args.config
    return cfg


def make_loader(path: str, horizon: int, batch_size: int, shuffle: bool, num_workers: int, seed: int) -> DataLoader:
    if "test" in str(path).lower():
        raise ValueError("train_proposed must not load test NPZ")
    ds = ForecastWindowDataset(path, horizon=horizon)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, generator=generator)


def build_model(cfg: dict[str, Any], feature_order: list[str]) -> DecompTCNTransformerDirect:
    params = dict(cfg["model"])
    params["feature_order"] = feature_order
    return DecompTCNTransformerDirect(**params)


def evaluate(model, loader, device, target_scaler):
    model.eval()
    losses = []
    pred_scaled_all, pred_raw_all, y_raw_all, mask_all = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["x_scaled"].to(device)
            y_scaled = batch["y_scaled"].to(device)
            mask = batch["y_observed_mask"].to(device)
            pred_scaled = model(x)
            loss = masked_mse_torch(pred_scaled, y_scaled, mask)
            losses.append(float(loss.detach().cpu()))
            pred_scaled_np = pred_scaled.detach().cpu().numpy().astype(np.float32)
            pred_raw_np = inverse_transform_target(pred_scaled_np, target_scaler["mean"], target_scaler["scale"]).astype(np.float32)
            pred_scaled_all.append(pred_scaled_np)
            pred_raw_all.append(pred_raw_np)
            y_raw_all.append(batch["y_raw"].numpy().astype(np.float32))
            mask_all.append(batch["y_observed_mask"].numpy().astype(np.uint8))
    pred_scaled = np.concatenate(pred_scaled_all)
    pred_raw = np.concatenate(pred_raw_all)
    y_raw = np.concatenate(y_raw_all)
    mask = np.concatenate(mask_all)
    return {
        "val_loss": float(np.mean(losses)),
        "val_mse_raw": masked_mse_numpy(pred_raw, y_raw, mask),
        "val_mae_raw": masked_mae_numpy(pred_raw, y_raw, mask),
        "observed_count": int(mask.astype(bool).sum()),
        "observed_ratio": float(mask.astype(bool).sum() / mask.size),
        "prediction_scaled": pred_scaled,
        "prediction_raw": pred_raw,
        "y_raw": y_raw,
        "mask": mask,
    }


def save_checkpoint(path, model, optimizer, epoch, best_metric, cfg, feature_order, target_scaler):
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_validation_metric": best_metric,
        "config": cfg,
        "model_type": MODEL_TYPE,
        "feature_order": feature_order,
        "horizon": cfg["horizon"],
        "target_scaling_parameters": target_scaler,
    }, path)


def main() -> None:
    gpu_info = enforce_single_gpu0()
    args = parse_args()
    cfg = load_config(args)
    if cfg["horizon"] not in (90, 365):
        raise ValueError("Only horizon 90 or 365 is allowed")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_global_seed(int(cfg["seed"]))
    device = torch.device("cuda:0")

    protocol = load_json(cfg["data_protocol_path"])
    fit = load_json(cfg["preprocessor_fit_path"])
    feature_order = protocol["model_input_fields_order"]
    target_scaler = fit["target_standardization_train_observed_fit"]
    train_path = cfg["data"]["train_npz"]
    val_path = cfg["data"]["val_npz"]
    if "test" in str(train_path).lower() or "test" in str(val_path).lower():
        raise ValueError("proposed smoke training must not load test NPZ")

    write_json(out / "config_used.json", cfg)
    start = time.time()
    metadata = {
        "start_time_unix": start,
        "seed": cfg["seed"],
        "device": str(device),
        "device_info": device_info(),
        "model_type": MODEL_TYPE,
        "data_files": {
            "train_npz": {"path": train_path, "sha256": sha256_file(train_path)},
            "val_npz": {"path": val_path, "sha256": sha256_file(val_path)},
            "data_protocol": {"path": cfg["data_protocol_path"], "sha256": sha256_file(cfg["data_protocol_path"])},
            "preprocessor_fit": {"path": cfg["preprocessor_fit_path"], "sha256": sha256_file(cfg["preprocessor_fit_path"])},
        },
        "test_data_loaded": False,
        **gpu_info,
    }

    train_loader = make_loader(train_path, cfg["horizon"], cfg["training"]["batch_size"], True, cfg["training"]["num_workers"], int(cfg["seed"]))
    val_loader = make_loader(val_path, cfg["horizon"], cfg["training"]["batch_size"], False, cfg["training"]["num_workers"], int(cfg["seed"]))
    model = build_model(cfg, feature_order).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"], weight_decay=cfg["training"]["weight_decay"])

    best_mae = float("inf")
    best_eval = None
    best_epoch = 0
    epochs_without_improve = 0
    log_rows = []

    for epoch in range(1, cfg["training"]["max_epochs"] + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            x = batch["x_scaled"].to(device)
            y = batch["y_scaled"].to(device)
            mask = batch["y_observed_mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = masked_mse_torch(pred, y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["gradient_clip_norm"])
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        ev = evaluate(model, val_loader, device, target_scaler)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": ev["val_loss"],
            "val_mse_raw": ev["val_mse_raw"],
            "val_mae_raw": ev["val_mae_raw"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        log_rows.append(row)
        save_checkpoint(out / "last_checkpoint.pt", model, optimizer, epoch, best_mae, cfg, feature_order, target_scaler)
        if ev["val_mae_raw"] < best_mae:
            best_mae = ev["val_mae_raw"]
            best_eval = ev
            best_epoch = epoch
            epochs_without_improve = 0
            save_checkpoint(out / "best_checkpoint.pt", model, optimizer, epoch, best_mae, cfg, feature_order, target_scaler)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= cfg["training"]["early_stopping_patience"]:
                break

    with (out / "train_log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_mse_raw", "val_mae_raw", "learning_rate"], lineterminator="\n")
        writer.writeheader(); writer.writerows(log_rows)

    if best_eval is None:
        raise RuntimeError("No validation evaluation produced")
    np.savez(
        out / "val_predictions_best.npz",
        prediction_scaled=best_eval["prediction_scaled"].astype(np.float32),
        prediction_raw=best_eval["prediction_raw"].astype(np.float32),
        y_raw=best_eval["y_raw"].astype(np.float32),
        mask=best_eval["mask"].astype(np.uint8),
    )
    end = time.time()
    summary = {
        "model_type": MODEL_TYPE,
        "horizon": cfg["horizon"],
        "seed": cfg["seed"],
        "best_epoch": best_epoch,
        "best_val_masked_mse_raw": best_eval["val_mse_raw"],
        "best_val_masked_mae_raw": best_eval["val_mae_raw"],
        "best_val_observed_count": best_eval["observed_count"],
        "best_val_observed_ratio": best_eval["observed_ratio"],
        "parameter_count": count_parameters(model),
        "training_duration_seconds": end - start,
        "finished_normally": True,
        "test_evaluated": False,
        "cuda_visible_devices": gpu_info["CUDA_VISIBLE_DEVICES"],
        "actual_device": gpu_info["actual_device"],
        "gpu_name": gpu_info["gpu_name"],
        "single_gpu_only": True,
    }
    metadata["end_time_unix"] = end
    metadata["training_duration_seconds"] = end - start
    write_json(out / "summary.json", summary)
    write_json(out / "run_metadata.json", metadata)
    print(summary)


if __name__ == "__main__":
    main()
