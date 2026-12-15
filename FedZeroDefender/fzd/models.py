import torch
from torch import nn
import torch.nn.functional as F
import numpy as np


class Detector(nn.Module):
    def __init__(self, c):
        super().__init__()
        norm = lambda n: nn.GroupNorm(8, n) if c.get("dp") else nn.BatchNorm1d(n)
        self.embed = nn.Linear(40, 64)
        self.cnn = (
            nn.Sequential(
                nn.Conv1d(64, 64, 3, padding=1),
                norm(64),
                nn.ReLU(),
                nn.Conv1d(64, 128, 3, padding=1),
                norm(128),
                nn.ReLU(),
            )
            if c.get("cnn", True)
            else nn.Conv1d(64, 128, 1)
        )
        self.rnn = nn.LSTM(128, 128, batch_first=True) if c.get("lstm", True) else None
        self.att = (
            nn.MultiheadAttention(128, 4, batch_first=True)
            if c.get("attention", True)
            else None
        )
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1)
        )

    def forward(self, x, cam=False):
        h = self.cnn(self.embed(x).transpose(1, 2))
        z = h.transpose(1, 2)
        if self.rnn:
            z = self.rnn(z)[0]
        if self.att:
            z = self.att(z, z, z, need_weights=False)[0]
        logits = self.head(z.mean(1)).flatten()
        return (logits, h) if cam else logits


def pretrain(m, d, device, rng, steps):
    # Quantise each feature into 16 tokens. Predict adjacent columns within a flow.
    tokens = nn.Embedding(640, 64).to(device)
    context = nn.Embedding(640, 64).to(device)
    opt = torch.optim.Adam([*tokens.parameters(), *context.parameters()], lr=0.01)
    for _ in range(steps):
        x = torch.as_tensor(d.x[rng.choice(d.train, 256)], device=device)
        t = (x * 15).long() + 16 * torch.arange(40, device=device)
        a = tokens(t[:, :-1])
        b = context(t[:, 1:])
        loss = (
            F.softplus(-(a * b).sum(-1)).mean()
            + F.softplus((a * b.roll(1, 0)).sum(-1)).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        m.embed.weight.copy_(F.normalize(tokens.weight.reshape(40, 16, 64).mean(1)).T)


class Generator(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.emb = nn.Embedding(n, 16)
        self.net = nn.Sequential(
            nn.Linear(116, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 400),
            nn.Sigmoid(),
        )

    def forward(self, a, mix=False):
        e = self.emb(a)
        z = torch.randn(len(a), 100, device=a.device)
        if mix and self.emb.num_embeddings > 1:
            b = (
                a + torch.randint(1, self.emb.num_embeddings, a.shape, device=a.device)
            ) % self.emb.num_embeddings
            e = torch.lerp(e, self.emb(b), torch.rand(len(a), 1, device=a.device))
            z = z * (1 + 0.5 * torch.rand(len(a), 1, device=a.device))
        return self.net(torch.cat([z, e], 1)).reshape(-1, 10, 40)


class Critic(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.emb = nn.Embedding(n, 16)
        self.net = nn.Sequential(
            nn.Linear(416, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x, a):
        return self.net(torch.cat([x.flatten(1), self.emb(a)], 1)).flatten()

    def objective(self, x, a, G):
        fake = G(a).detach()
        h = torch.lerp(
            x, fake, torch.rand(len(x), 1, 1, device=x.device)
        ).requires_grad_()
        grad = torch.autograd.grad(self(h, a).sum(), h, create_graph=True)[0]
        return (
            self(fake, a).mean()
            - self(x, a).mean()
            + 10 * (grad.flatten(1).norm(dim=1) - 1).square().mean()
        )
