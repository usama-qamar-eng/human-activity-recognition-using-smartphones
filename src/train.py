import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prepare import prepare
from model import build_model


def evaluate(model, X, y):
    """Mean cross-entropy and accuracy, in batches, no gradients."""
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(X[i:i + 512])[0] for i in range(0, len(X), 512)])
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = prepare()[0]
    (Xtr, ytr), (Xv, yv) = [tuple(t.to(device) for t in data[k]) for k in ("train", "val")]
    model = build_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    init_loss = evaluate(model, Xtr, ytr)[0]                 # should be close to log(6) = 1.79
    hist, best, t0 = [], float("inf"), time.time()

    for epoch in range(1, 31):
        model.train()
        perm, total = torch.randperm(len(Xtr), device=device), 0.0   # reshuffle every epoch
        for i in range(0, len(Xtr), 64):
            idx = perm[i:i + 64]
            loss = F.cross_entropy(model(Xtr[idx])[0], ytr[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        vl, va = evaluate(model, Xv, yv)
        hist.append((total / len(Xtr), vl, va))
        print(f"epoch {epoch:2d}  train {hist[-1][0]:.4f}  val {vl:.4f}  val acc {va:.4f}")
        if vl < best:                                        # keep the lowest-validation-loss epoch
            best = vl
            torch.save(model.state_dict(), "results/model.pt")

    h, elapsed = np.array(hist), time.time() - t0
    b = int(h[:, 1].argmin())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(range(1, 31), h[:, 0], label="train loss")
    ax[0].plot(range(1, 31), h[:, 1], label="validation loss")
    ax[1].plot(range(1, 31), h[:, 2], label="validation accuracy")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig("results/training_curves.png", dpi=130)

    hw = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    rows = [f"trainable parameters: {sum(p.numel() for p in model.parameters())}",
            f"initial loss: {init_loss:.4f}",
            f"best epoch: {b + 1}",
            f"train / val loss at best epoch: {h[b, 0]:.4f} / {h[b, 1]:.4f}",
            f"val accuracy at best epoch: {h[b, 2]:.4f}",
            f"training time and hardware: {elapsed / 60:.1f} min on {hw}"]
    open("results/table2_training.txt", "w").write("\n".join(rows))
    print("\n".join(rows))