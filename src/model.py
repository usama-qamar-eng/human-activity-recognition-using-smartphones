import torch
import torch.nn as nn
from layers import BiLSTM, Attention


class HARNet(nn.Module):
    def __init__(self, D=9, H=64, n_classes=6):
        super().__init__()
        self.bilstm = BiLSTM(D, H)
        self.attn = Attention(2 * H, 64, H)
        self.fc = nn.Linear(2 * H, n_classes)

    def forward(self, x):                      # (B, 128, 9) -> logits (B, 6), alpha (B, 128)
        context, alpha = self.attn(self.bilstm(x))
        return self.fc(context), alpha


def build_model():
    """Seeded exactly as the assignment asks, so every script gets identical initial weights."""
    torch.manual_seed(0)
    return HARNet()


if __name__ == "__main__":
    model = build_model()
    print("trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))