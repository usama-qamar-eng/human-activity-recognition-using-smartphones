import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from load_data import load_raw, CHANNELS
from prepare import prepare
from model import build_model
from metrics import accuracy, confusion_matrix, per_class_accuracy

data, _, _, names = prepare()
X, y = data["test"]
model = build_model()
model.load_state_dict(torch.load("results/model.pt", map_location="cpu"))
model.eval()
with torch.no_grad():
    out = [model(X[i:i + 512]) for i in range(0, len(X), 512)]
pred = torch.cat([o[0] for o in out]).argmax(1).numpy()
alpha = torch.cat([o[1] for o in out]).numpy()
y = y.numpy()

# Task 4: metrics, with the correctness checks from Sec. 3.2
C = confusion_matrix(y, pred)
assert C.sum() == 2947 and (C.sum(1) == np.bincount(y)).all()
pca = per_class_accuracy(C)
peak = np.array([alpha[y == k].max(1).mean() for k in range(6)])   # mean of max_t alpha_t

fig, ax = plt.subplots(figsize=(7, 6))
ax.imshow(C, cmap="Blues")
ax.set_xticks(range(6), names, rotation=45, ha="right")
ax.set_yticks(range(6), names)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
for j in range(6):
    for k in range(6):
        ax.text(k, j, C[j, k], ha="center", va="center", color="white" if C[j, k] > C.max() / 2 else "black")
fig.tight_layout()
fig.savefig("results/confusion_matrix.png", dpi=130)

rows = [f"test accuracy: {accuracy(y, pred):.4f}", "",
        "activity,per_class_accuracy,mean_max_alpha"]
rows += [f"{names[k]},{pca[k]:.4f},{peak[k]:.4f}" for k in range(6)]
open("results/table3_test.txt", "w").write("\n".join(rows))
print("\n".join(rows), "\nconfusion matrix (rows = true):\n", C)

# Task 5.1: one correctly classified window per activity, body acceleration over attention
raw, t = load_raw()["test"]["X"], np.arange(128) / 50
fig, axes = plt.subplots(2, 6, figsize=(20, 5), sharex=True)
for k in range(6):
    i = np.flatnonzero((y == k) & (pred == k))[0]
    for c in range(3):
        axes[0, k].plot(t, raw[i, :, c], label=CHANNELS[c])
    axes[1, k].plot(t, alpha[i], color="crimson")
    axes[0, k].set_title(names[k], fontsize=9)
    axes[1, k].set_xlabel("time (s)")
axes[0, 0].set_ylabel("body acc (g)")
axes[1, 0].set_ylabel("attention")
axes[0, 0].legend(fontsize=7)
fig.tight_layout()
fig.savefig("results/attention_windows.png", dpi=130)

# Task 5.2: average attention per activity
plt.figure(figsize=(9, 4))
for k in range(6):
    plt.plot(t, alpha[y == k].mean(0), label=names[k])
plt.axhline(1 / 128, color="gray", ls="--", label="flat (1/128)")
plt.xlabel("time (s)")
plt.ylabel("mean attention")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/attention_average.png", dpi=130)