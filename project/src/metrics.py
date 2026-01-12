import numpy as np

WEIGHTS = {
    "Dry_Green_g": 0.1,
    "Dry_Dead_g": 0.1,
    "Dry_Clover_g": 0.1,
    "GDM_g": 0.2,
    "Dry_Total_g": 0.5,
}

def weighted_r2(y_true: np.ndarray, y_pred: np.ndarray, target_name: np.ndarray) -> float:
    w = np.array([WEIGHTS[t] for t in target_name], dtype=np.float64)
    y_true = y_true.astype(np.float64)
    y_pred = y_pred.astype(np.float64)

    y_bar_w = (w * y_true).sum() / w.sum()
    ss_res = (w * (y_true - y_pred) ** 2).sum()
    ss_tot = (w * (y_true - y_bar_w) ** 2).sum()
    return 1.0 - (ss_res / ss_tot if ss_tot > 0 else 0.0)
