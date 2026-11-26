import torch
import torch.nn as nn


def param(*shape, H=64):
    """Weight/bias initialised uniformly in [-1/sqrt(H), 1/sqrt(H)]."""
    return nn.Parameter(torch.empty(*shape).uniform_(-1 / H ** 0.5, 1 / H ** 0.5))


class RNNCell(nn.Module):
    def __init__(self, D=9, H=64):
        super().__init__()
        self.W, self.U, self.b = param(H, D, H=H), param(H, H, H=H), param(H, H=H)

    def forward(self, x, h):
        return torch.tanh(x @ self.W.T + h @ self.U.T + self.b)


class LSTMCell(nn.Module):
    def __init__(self, D=9, H=64):
        super().__init__()
        self.W, self.U, self.b = param(4 * H, D, H=H), param(4 * H, H, H=H), param(4 * H, H=H)

    def forward(self, x, h, c):
        i, f, g, o = (x @ self.W.T + h @ self.U.T + self.b).chunk(4, dim=1)  # order: i, f, g, o
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class LSTM(nn.Module):
    def __init__(self, D=9, H=64):
        super().__init__()
        self.cell, self.H = LSTMCell(D, H), H

    def forward(self, x):                                   # (B, T, D) -> (B, T, H)
        h = c = x.new_zeros(x.size(0), self.H)
        out = []
        for t in range(x.size(1)):
            h, c = self.cell(x[:, t], h, c)
            out.append(h)
        return torch.stack(out, dim=1)


class BiLSTM(nn.Module):
    def __init__(self, D=9, H=64):
        super().__init__()
        self.fwd, self.bwd = LSTM(D, H), LSTM(D, H)         # separate weights

    def forward(self, x):                                   # (B, T, D) -> (B, T, 2H)
        back = self.bwd(x.flip(1)).flip(1)                  # reverse outputs back into time order
        return torch.cat([self.fwd(x), back], dim=-1)


class Attention(nn.Module):
    def __init__(self, H2=128, A=64, H=64):
        super().__init__()
        self.Wa, self.ba, self.v = param(A, H2, H=H), param(A, H=H), param(A, H=H)

    def forward(self, h):                                   # (B, T, 2H) -> (B, 2H), (B, T)
        e = torch.tanh(h @ self.Wa.T + self.ba) @ self.v
        alpha = torch.softmax(e, dim=1)
        return (alpha.unsqueeze(-1) * h).sum(dim=1), alpha


if __name__ == "__main__":                                  # correctness checks (Sec. 3.2)
    x = torch.randn(5, 128, 9)
    print(LSTM()(x).shape, BiLSTM()(x).shape)
    c, a = Attention()(BiLSTM()(x))
    print(c.shape, a.shape, a.sum(1))