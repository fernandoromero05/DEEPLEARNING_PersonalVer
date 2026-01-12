# infer.py
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.model import SmallCNNRegressor

TARGETS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
WEIGHTS = {
    "Dry_Green_g": 0.1,
    "Dry_Dead_g": 0.1,
    "Dry_Clover_g": 0.1,
    "GDM_g": 0.2,
    "Dry_Total_g": 0.5,
}


def one_hot_target(name: str) -> np.ndarray:
    v = np.zeros(len(TARGETS), dtype=np.float32)
    if name in TARGETS:
        v[TARGETS.index(name)] = 1.0
    return v


class CSIROCSV(Dataset):
    def __init__(self, csv_path: Path, img_root: Path, img_size: int = 224):
        self.df = pd.read_csv(csv_path)
        self.img_root = img_root

        self.tf = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),  # [0,1], float32
            ]
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        # image_path in the CSV is like "train/IDxxxx.jpg" or "test/IDxxxx.jpg"
        img_path = self.img_root / str(row["image_path"])
        img = Image.open(img_path).convert("RGB")
        x_img = self.tf(img)

        x_feat = torch.from_numpy(one_hot_target(str(row["target_name"])))  # (5,), float32

        sample_id = str(row["sample_id"])
        has_target = "target" in self.df.columns
        y = float(row["target"]) if has_target else None
        return x_img, x_feat, sample_id, y


def load_checkpoint_into_model(model: torch.nn.Module, ckpt_path: Path, device: torch.device):
    """
    Robust loader for PyTorch>=2.6 (weights_only default may break older pickled checkpoints).

    We try the default safe load first. If it fails (common with older checkpoints),
    we retry with weights_only=False. Only do that for checkpoints you trust
    (e.g., produced by YOUR training script).
    """
    try:
        ckpt = torch.load(ckpt_path, map_location=device)
    except Exception:
        # PyTorch 2.6+ may fail to load older pickled checkpoints unless weights_only=False
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # support different save formats
    if isinstance(ckpt, dict):
        for k in ["model_state_dict", "state_dict", "model"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                model.load_state_dict(ckpt[k])
                return

        # Sometimes people save the whole checkpoint dict as state_dict-like
        # (keys look like "conv1.weight", etc.). If so, try loading directly.
        try:
            model.load_state_dict(ckpt)
            return
        except Exception:
            pass

    # otherwise assume it's a raw state_dict
    model.load_state_dict(ckpt)


def weighted_r2(y_true: np.ndarray, y_pred: np.ndarray, target_names: np.ndarray) -> float:
    w = np.array([WEIGHTS.get(t, 1.0) for t in target_names], dtype=np.float64)
    y_true = y_true.astype(np.float64)
    y_pred = y_pred.astype(np.float64)

    y_bar_w = np.sum(w * y_true) / np.sum(w)
    ss_res = np.sum(w * (y_true - y_pred) ** 2)
    ss_tot = np.sum(w * (y_true - y_bar_w) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    ap.add_argument("--csv", type=str, required=True)
    ap.add_argument("--img-root", type=str, default="data")
    ap.add_argument("--out", type=str, default="predictions.csv")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps"])
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    csv_path = Path(args.csv)
    img_root = Path(args.img_root)
    ckpt_path = Path(args.checkpoint)

    ds = CSIROCSV(csv_path, img_root, img_size=args.img_size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = SmallCNNRegressor(in_channels=3, extra_features=5).to(device)
    load_checkpoint_into_model(model, ckpt_path, device)
    model.eval()

    preds = []
    sample_ids = []
    targets = []
    target_names = []

    df = ds.df  # keep target_name for metrics/analysis if present in CSV

    with torch.no_grad():
        idx = 0
        for x_img, x_feat, sid, y in dl:
            x_img = x_img.to(device)
            x_feat = x_feat.to(device)

            yhat = model(x_img, x_feat).detach().cpu().numpy().astype(np.float64)

            b = len(yhat)
            sample_ids.extend(list(sid))
            preds.extend(list(yhat))

            if "target" in df.columns:
                # y is a tensor if all floats
                if torch.is_tensor(y):
                    targets.extend(list(y.cpu().numpy().astype(np.float64)))
                else:
                    targets.extend([float(v) for v in y])

                tn = df.iloc[idx : idx + b]["target_name"].astype(str).values
                target_names.extend(list(tn))

            idx += b

    # Kaggle format wants columns: sample_id, target
    kaggle_df = pd.DataFrame({"sample_id": sample_ids, "target": preds})
    kaggle_df.to_csv(args.out, index=False)

    print(f"Saved: {args.out} ({len(kaggle_df)} rows)")

    if len(targets) > 0:
        y_true = np.array(targets, dtype=np.float64)
        y_pred = np.array(preds, dtype=np.float64)
        mae = float(np.mean(np.abs(y_true - y_pred)))
        mse = float(np.mean((y_true - y_pred) ** 2))

        # plain R2
        y_bar = float(np.mean(y_true))
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - y_bar) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot

        wr2 = weighted_r2(y_true, y_pred, np.array(target_names, dtype=object))

        print(f"MAE: {mae:.4f} | MSE: {mse:.4f} | R2: {r2:.4f} | weighted_R2: {wr2:.4f}")


if __name__ == "__main__":
    main()