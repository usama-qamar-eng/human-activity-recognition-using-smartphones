import os
import numpy as np
import torch
from load_data import load_raw

VAL_SUBJECTS = [3, 15, 25, 30]


def prepare(data_dir="data"):
    """Returns {'train'|'val'|'test': (X, y)} as tensors, plus channel mean/std and activity names."""
    raw = load_raw(data_dir)
    tr, te = raw["train"], raw["test"]
    is_val = np.isin(tr["subject"], VAL_SUBJECTS)
    X = {"train": tr["X"][~is_val], "val": tr["X"][is_val], "test": te["X"]}
    y = {"train": tr["y"][~is_val] - 1, "val": tr["y"][is_val] - 1, "test": te["y"] - 1}
    mean = X["train"].mean(axis=(0, 1))   # per-channel, training windows only
    std = X["train"].std(axis=(0, 1))
    data = {k: (torch.tensor((X[k] - mean) / std, dtype=torch.float32),
                torch.tensor(y[k], dtype=torch.long)) for k in X}
    return data, mean, std, raw["activity_names"]


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    raw = load_raw()
    for s in ["train", "test"]:
        print(s, {k: raw[s][k].shape for k in ["X", "y", "subject"]})
        print(s, dict(zip(raw["activity_names"], np.bincount(raw[s]["y"] - 1))))
    data, mean, std, names = prepare()
    subj = raw["train"]["subject"]
    n_val = len(set(VAL_SUBJECTS))
    rows = [f"windows train/val/test: {len(data['train'][0])} / {len(data['val'][0])} / {len(data['test'][0])}",
            f"volunteers train/val/test: {len(set(subj)) - n_val} / {n_val} / {len(set(raw['test']['subject']))}",
            "channel,mean,std"]
    rows += [f"{c},{m:.4f},{s:.4f}" for c, m, s in zip(
        ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z",
         "total_acc_x", "total_acc_y", "total_acc_z"], mean, std)]
    open("results/table1_data.txt", "w").write("\n".join(rows))
    print("\n".join(rows))