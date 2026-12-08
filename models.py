"""Your models for Week 1. Run:  python grader.py models.Gaussian

Agents are allowed and expected. You will be asked to explain, predict and
change any line of this file in a spot check, with no agent.
"""
import numpy as np
import torch
import torch.nn as nn
import time
from sklearn.mixture import GaussianMixture

from genmodel import GenerativeModel


class Memorizer(GenerativeModel):
    """Complete example. Run the grader on it BEFORE reading further.
    Prediction card: will it pass? Why / why not?"""

    def fit(self, X, budget_s=60.0):
        self.X = X.copy()
        self.rng = np.random.default_rng(0)

    def sample(self, n):
        return self.X[self.rng.integers(0, len(self.X), n)]


class Gaussian(GenerativeModel):
    def fit(self, X, budget_s=60.0):
        self.rng = np.random.default_rng(0)
        self.mu = X.mean(0)
        self.cov = np.cov(X, rowvar=False)
        self.L = np.linalg.cholesky(self.cov)

    def sample(self, n):
        return self.mu + self.rng.normal(0, 1, size=(n, 2)) @ self.L.T

    def log_prob(self, X):
        delta = X - self.mu
        z = np.linalg.solve(self.L, delta.T)

        quadratic = np.sum(z ** 2, axis=0)

        log_det = 2 * np.sum(np.log(np.diag(self.L)))

        return -0.5 * quadratic - 0.5 * log_det - 0.5 * self.mu.size * np.log(2 * np.pi)



class Mixture(GenerativeModel):
    def fit(self, X, budget_s=60.0):
        candidates = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]

        bic = np.zeros(len(candidates))

        for i, K in enumerate(candidates):
            bic[i] = GaussianMixture(K).fit(X).bic(X)

        self.K = candidates[np.argmin(bic)]
        self.g = GaussianMixture(self.K, covariance_type="full", random_state=0).fit(X)

    def sample(self, n):
        X, _ = self.g.sample(n)
        return X[np.random.default_rng(0).permutation(n)]

    def log_prob(self, X):
        return self.g.score_samples(X)

def make_grid(X, B, pad_frac=0.1):
    # TODO: return lo (2,), hi (2,), w (2,) : a box around the data padded by pad_frac of its range,
    #       split into B equal bins per axis (w = bin width per axis)
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    data_range = (X_max - X_min)
    lo = X_min - pad_frac * data_range
    hi = X_max + pad_frac * data_range
    w = (hi - lo) / B
    return lo, hi, w


def tokenize(X, lo, w, B):
    # TODO: (n, 2) int tokens in [0, B-1]  (clip points that fall outside)
    tokens = np.floor((X - lo) / w).astype(int)
    return np.clip(tokens, 0, B - 1)
class TwoTokenGPT(GenerativeModel):
    B = 64
    STEPS = 1500

    def _feat(self, tok):
        # tok: LongTensor (n,) with values in 0..B (B = START). Return (n, F) float features.
        # TODO: start with one-hot: nn.functional.one_hot(tok, self.B + 1).float()
        return nn.functional.one_hot(tok, self.B + 1).float()

    def fit(self, X, budget_s=60.0):
        torch.manual_seed(0)
        B = self.B
        self.lo, self.hi, self.w = make_grid(X, B)
        T = torch.tensor(tokenize(X, self.lo, self.w, B))
        t1, t2 = T[:, 0], T[:, 1]
        start = torch.full_like(t1, B)
        inp, tgt = torch.cat([start, t1]), torch.cat([t1, t2])        # teacher forcing pairs
        in_dim = self._feat(torch.tensor([0])).shape[1]
        # TODO: self.net = an MLP  in_dim -> 128 -> 128 -> B  (ReLU)
        # TODO: Adam; for STEPS steps: random mini-batch of 512 pairs, cross-entropy, backward, step;
        #       stop early if you've used 80% of budget_s
        self.rng = np.random.default_rng(0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, B)
        )

        optimizer = torch.optim.Adam(self.net.parameters())
        self.losses = []

        start_time = time.perf_counter()
        time_limit = 0.8 * budget_s

        for step in range(self.STEPS):
            if time.perf_counter() - start_time >= time_limit:
              break
            batch_size = min(512, len(inp))
            indices = self.rng.choice(len(inp), batch_size, replace=False)

            optimizer.zero_grad()
            logits = self.net(self._feat(inp[indices]))
            loss = nn.functional.cross_entropy(logits, tgt[indices])
            loss.backward()
            optimizer.step()

            self.losses.append(loss.item())

    def _probs(self, prev_tokens):
        # (n,) previous tokens -> (n, B) next-token probabilities
        with torch.no_grad():
            return torch.softmax(self.net(self._feat(torch.as_tensor(prev_tokens))), -1).numpy()

    def sample(self, n):
        p1 = self._probs([self.B])[0]
        t1 = self.rng.choice(self.B, n, p=p1)

        p2 = self._probs(t1)

        cdf2 = np.cumsum(p2, axis=1)
        u2 = self.rng.uniform(0, 1, size=n)
        t2 = np.sum(u2[:, None] >= cdf2, axis=1)

        T = np.column_stack([t1, t2])

        U = self.rng.uniform(0, 1, size=(n, 2))
        return self.lo + self.w * (T + U)

    def log_prob(self, X):
        # TODO: log P(t1) + log P(t2|t1) - log(cell area); -inf outside the grid
        inside = np.all((X >= self.lo) & (X < self.hi), axis=1)
        
        T = tokenize(X, self.lo, self.w, self.B)

        t1, t2 = T[:, 0], T[:, 1]

        p1 = self._probs([self.B])[0]
        p2 = self._probs(t1)

        log_p = np.log(p1[t1]) + np.log(p2[np.arange(len(t1)), t2])
        log_p -= np.log(np.prod(self.w))

        log_p[~inside] = -np.inf
        return log_p

