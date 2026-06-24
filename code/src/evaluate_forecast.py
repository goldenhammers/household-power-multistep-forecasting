#!/usr/bin/env python3
from __future__ import annotations

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from forecast_dataset import ForecastWindowDataset
from masked_metrics import inverse_transform_target, masked_mae_numpy, masked_mse_numpy
from models import LSTMDirect, TransformerDirect, DecompTCNTransformerDirect


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--npz", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--allow-test-evaluation", action="store_true")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return p.parse_args()


def device(choice):
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model_from_checkpoint(ckpt):
    cfg = ckpt["config"]
    model_type = ckpt.get("model_type", cfg.get("model_type", "lstm_direct"))
    if model_type == "lstm_direct":
        return LSTMDirect(**cfg["model"])
    if model_type == "transformer_direct":
        return TransformerDirect(**cfg["model"])
    if model_type == "decomp_tcn_transformer_direct":
        params = dict(cfg["model"])
        params["feature_order"] = ckpt["feature_order"]
        return DecompTCNTransformerDirect(**params)
    raise ValueError(f"Unsupported model_type: {model_type}")


def main():
    args = parse_args()
    if args.split == "test" and not args.allow_test_evaluation:
        raise SystemExit("Refusing test evaluation without --allow-test-evaluation")
    if "test" in args.npz.lower() and not args.allow_test_evaluation:
        raise SystemExit("Refusing test NPZ without --allow-test-evaluation")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    ds = ForecastWindowDataset(args.npz, horizon=ckpt["horizon"])
    loader = DataLoader(ds, batch_size=cfg["training"]["batch_size"], shuffle=False)
    dev = device(args.device)
    model = build_model_from_checkpoint(ckpt).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    preds=[]; raws=[]; masks=[]
    scaler = ckpt["target_scaling_parameters"]
    with torch.no_grad():
        for b in loader:
            pred_scaled = model(b["x_scaled"].to(dev)).cpu().numpy().astype(np.float32)
            preds.append(inverse_transform_target(pred_scaled, scaler["mean"], scaler["scale"]).astype(np.float32))
            raws.append(b["y_raw"].numpy().astype(np.float32))
            masks.append(b["y_observed_mask"].numpy().astype(np.uint8))
    pred=np.concatenate(preds); y=np.concatenate(raws); mask=np.concatenate(masks)
    result = {
        "masked_mse_raw": masked_mse_numpy(pred, y, mask),
        "masked_mae_raw": masked_mae_numpy(pred, y, mask),
        "observed_count": int(mask.astype(bool).sum()),
        "observed_ratio": float(mask.astype(bool).sum()/mask.size),
    }
    print(result)

if __name__ == "__main__":
    main()
