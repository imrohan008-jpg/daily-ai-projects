import torch, torch.nn as nn


class MovingAvg(nn.Module):
    def __init__(self, k):
        super().__init__(); self.k = k; self.avg = nn.AvgPool1d(k, stride=1)
    def forward(self, x):  # x: B,L,C
        front = x[:, :1].repeat(1, (self.k - 1) // 2, 1)
        end = x[:, -1:].repeat(1, (self.k - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class DLinear(nn.Module):
    """DLinear (Zeng et al., 2023), shared weights across channels, as in the official repo."""
    def __init__(self, seq_len, pred_len, kernel=25):
        super().__init__()
        self.ma = MovingAvg(kernel)
        self.lin_s = nn.Linear(seq_len, pred_len); self.lin_t = nn.Linear(seq_len, pred_len)
        for l in (self.lin_s, self.lin_t):
            l.weight = nn.Parameter((1 / seq_len) * torch.ones([pred_len, seq_len]))
    def forward(self, x):
        trend = self.ma(x); seas = x - trend
        out = self.lin_s(seas.permute(0, 2, 1)) + self.lin_t(trend.permute(0, 2, 1))
        return out.permute(0, 2, 1)


class PatchTSTLite(nn.Module):
    """Small channel-independent patch Transformer (in the spirit of PatchTST, Nie et al. 2023)
    with RevIN-style instance normalisation. Sized to train on a laptop CPU."""
    def __init__(self, seq_len, pred_len, patch=16, stride=8, d=64, heads=4, layers=2, drop=0.2):
        super().__init__()
        self.patch, self.stride = patch, stride
        n = (seq_len - patch) // stride + 2
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.randn(1, n, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.Flatten(1), nn.Dropout(drop), nn.Linear(n * d, pred_len))
    def forward(self, x):  # B,L,C
        B, L, C = x.shape
        mu = x.mean(1, keepdim=True); sd = x.std(1, keepdim=True) + 1e-5
        z = ((x - mu) / sd).permute(0, 2, 1).reshape(B * C, L)
        z = torch.cat([z, z[:, -1:].repeat(1, self.stride)], dim=1)  # end padding as in PatchTST
        p = z.unfold(1, self.patch, self.stride)
        h = self.enc(self.embed(p) + self.pos)
        out = self.head(h).reshape(B, C, -1).permute(0, 2, 1)
        return out * sd + mu
