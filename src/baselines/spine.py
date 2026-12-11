"""SPINE (Subramanian et al., AAAI 2018): sparse interpretable embeddings.

A k-sparse denoising autoencoder trained on dense word vectors. The hidden
code is the interpretable object: each hidden unit is meant to fire on a
coherent set of words. Losses, as in the paper:

    RL  = mean((x - x_hat)^2)                   reconstruction, per element
    ASL = sum_j max(0, mean_batch(z_j) - rho)^2 average sparsity: each unit
                                                 active on at most rho of words
    PSL = mean(z * (1 - z))                     partial sparsity: pushes
                                                 activations to 0 or 1

with a capped ReLU (clip to [0, 1]) as the hidden activation. Hyperparameters
are the paper's defaults and are fixed here; nothing is tuned on our task.
Training is deterministic for a given seed on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpineConfig:
    hidden: int = 1000
    rho: float = 0.15
    lambda_asl: float = 1.0
    lambda_psl: float = 1.0
    epochs: int = 20
    batch_size: int = 512
    learning_rate: float = 1e-3
    noise: float = 0.2          # denoising: Gaussian noise fraction of input std
    seed: int = 0


class Spine:
    def __init__(self, config: SpineConfig):
        self.config = config
        self.encoder_weight: np.ndarray | None = None
        self.encoder_bias: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.history: list[dict] = []

    def fit(self, matrix: np.ndarray) -> "Spine":
        import torch
        cfg = self.config
        torch.manual_seed(cfg.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        x = np.asarray(matrix, dtype=np.float32)
        self.mean, self.std = x.mean(axis=0), x.std(axis=0) + 1e-8
        x = (x - self.mean) / self.std
        data = torch.from_numpy(x)
        d = data.shape[1]
        enc = torch.nn.Linear(d, cfg.hidden)
        dec = torch.nn.Linear(cfg.hidden, d)
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=cfg.learning_rate)
        gen = torch.Generator().manual_seed(cfg.seed)
        n = data.shape[0]
        for epoch in range(cfg.epochs):
            perm = torch.randperm(n, generator=gen)
            totals = np.zeros(3)
            for start in range(0, n, cfg.batch_size):
                batch = data[perm[start:start + cfg.batch_size]]
                noisy = batch + cfg.noise * torch.randn(batch.shape, generator=gen)
                z = torch.clamp(enc(noisy), 0.0, 1.0)
                recon = dec(z)
                rl = ((recon - batch) ** 2).mean()          # per element, as in the reference code
                asl = (torch.clamp(z.mean(dim=0) - cfg.rho, min=0.0) ** 2).sum()
                psl = (z * (1 - z)).mean()
                loss = rl + cfg.lambda_asl * asl + cfg.lambda_psl * psl
                opt.zero_grad(); loss.backward(); opt.step()
                totals += np.array([rl.item(), asl.item(), psl.item()])
            steps = max(1, (n + cfg.batch_size - 1) // cfg.batch_size)
            self.history.append({"epoch": epoch, "rl": totals[0] / steps, "asl": totals[1] / steps,
                                 "psl": totals[2] / steps})
        self.encoder_weight = enc.weight.detach().numpy().T.astype(np.float64)
        self.encoder_bias = enc.bias.detach().numpy().astype(np.float64)
        return self

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        x = (np.asarray(matrix, dtype=np.float64) - self.mean) / self.std
        return np.clip(x @ self.encoder_weight + self.encoder_bias, 0.0, 1.0)

    def sparsity_report(self, matrix: np.ndarray) -> dict:
        z = self.transform(matrix)
        return {"mean_activation": float(z.mean()),
                "fraction_zero": float((z <= 1e-6).mean()),
                "active_units_per_word": float((z > 1e-6).sum(axis=1).mean()),
                "hidden": int(z.shape[1])}
