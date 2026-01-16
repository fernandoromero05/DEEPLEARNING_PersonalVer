import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import BiomassTrainDataset, DatasetConfig
from src.model import SmallCNNRegressor
from src.metrics import weighted_r2
from src.utils import get_device, save_checkpoint


def split_train_val(df: pd.DataFrame, val_frac: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    n_val = int(len(df) * val_frac)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--train-csv", type=str, default="data/train.csv")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--num-workers", type=int, default=0)  # macOS: start with 0
    args = ap.parse_args()

    device = get_device()
    print("Using device:", device)

    data_dir = Path(args.data_dir)
    train_csv = Path(args.train_csv)

    # Build train/val split
    df = pd.read_csv(train_csv)
    # required columns: image_path, target_name, target
    train_df, val_df = split_train_val(df, args.val_frac)

    tmp_train = Path("data/_train_split.csv")
    tmp_val = Path("data/_val_split.csv")
    train_df.to_csv(tmp_train, index=False)
    val_df.to_csv(tmp_val, index=False)

    cfg_train = DatasetConfig(data_dir=data_dir, img_size=args.img_size)

    ds_train = BiomassTrainDataset(tmp_train, cfg_train, train=True)
    ds_val = BiomassTrainDataset(tmp_val, cfg_train, train=False)

    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    dl_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = SmallCNNRegressor(in_channels=3, extra_features=5).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.SmoothL1Loss()

    best = -1e9
    ckpt_path = Path("checkpoints/best.pt")

    for epoch in range(1, args.epochs + 1):
        # -------- train --------
        model.train()
        train_losses = []
        for x_img, x_feat, y in tqdm(dl_train, desc=f"Epoch {epoch}/{args.epochs} [train]"):
            x_img = x_img.to(device)
            x_feat = x_feat.to(device)
            y = y.to(device)

            opt.zero_grad(set_to_none=True)
            pred = model(x_img, x_feat)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            train_losses.append(loss.item())

        # -------- val --------
        model.eval()
        y_true, y_pred, tnames = [], [], []
        # we need target_name for weighted r2 -> reuse val_df order
        # easiest: store it from val_df directly
        tnames = val_df["target_name"].to_numpy()

        with torch.no_grad():
            for x_img, x_feat, y in tqdm(dl_val, desc=f"Epoch {epoch}/{args.epochs} [val]"):
                x_img = x_img.to(device)
                x_feat = x_feat.to(device)
                pred = model(x_img, x_feat).detach().cpu().numpy()
                y_pred.append(pred)
                y_true.append(y.numpy())

        y_true = np.concatenate(y_true)
        y_pred = np.concatenate(y_pred)

        score = weighted_r2(y_true, y_pred, tnames[: len(y_true)])
        print(f"Epoch {epoch}: train_loss={np.mean(train_losses):.4f}  val_weighted_R2={score:.4f}")

        if score > best:
            best = score
            save_checkpoint(ckpt_path, model, opt, epoch=epoch, best_score=best)
            print(f"✅ New best saved to {ckpt_path} (R2={best:.4f})")

    print("Done. Best val weighted R2:", best)


if __name__ == "__main__":
    main()
