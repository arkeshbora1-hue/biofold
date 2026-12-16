"""Two peptide generators, built to be compared against each other.

  EvolutionaryDesigner -- constrained mutate/crossover search, scored by the
      trained classifier. Exploits the classifier hard, which means it also
      exploits the classifier's blind spots; novelty and filter checks are what
      stop it returning 50 near-copies of one training AMP.

  SequenceVAE -- a small character-level VAE over the positive set. Samples from
      a learned prior instead of hill-climbing, so its candidates look more like
      natural AMPs and score lower on the classifier. That difference is the
      point of running both.

Both are scored by the same classifier and pushed through the same filters, so
the comparison in reports/<run>/generator_comparison.json is like for like.
"""
from __future__ import annotations

import numpy as np

from .. import AA20


class EvolutionaryDesigner:
    def __init__(self, score_fn, *, seed: int = 0, length_range=(12, 45),
                 pop_size: int = 300, generations: int = 60, elite_frac: float = 0.2,
                 mutation_rate: float = 0.08, crossover_rate: float = 0.5,
                 charge_range=(2.0, 11.0), max_cys: int = 2):
        self.score_fn = score_fn          # list[str] -> np.ndarray of scores
        self.rng = np.random.default_rng(seed)
        self.length_range = length_range
        self.pop_size = pop_size
        self.generations = generations
        self.elite_frac = elite_frac
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.charge_range = charge_range
        self.max_cys = max_cys
        self.history: list[dict] = []

    def _random_seq(self, length: int | None = None) -> str:
        L = length or int(self.rng.integers(*self.length_range))
        # Bias the initial draw toward the composition of natural AMPs -- cationic
        # and partly hydrophobic -- so the search does not spend its budget
        # escaping uniformly random sequence space.
        weights = np.array([
            0.08 if a in "AILVF" else 0.11 if a in "KR" else 0.06 if a in "GS"
            else 0.01 if a == "C" else 0.035 for a in AA20
        ])
        weights = weights / weights.sum()
        return "".join(self.rng.choice(list(AA20), size=L, p=weights))

    def _legal(self, seq: str) -> bool:
        from ..features.descriptors import net_charge
        if not (self.length_range[0] <= len(seq) <= self.length_range[1]):
            return False
        if seq.count("C") > self.max_cys:
            return False
        q = net_charge(seq)
        return self.charge_range[0] <= q <= self.charge_range[1]

    def _mutate(self, seq: str) -> str:
        s = list(seq)
        for i in range(len(s)):
            if self.rng.random() < self.mutation_rate:
                s[i] = str(self.rng.choice(list(AA20)))
        # Occasional indel, so length is explored and not frozen at init.
        r = self.rng.random()
        if r < 0.05 and len(s) > self.length_range[0]:
            del s[int(self.rng.integers(len(s)))]
        elif r < 0.10 and len(s) < self.length_range[1]:
            s.insert(int(self.rng.integers(len(s) + 1)), str(self.rng.choice(list(AA20))))
        return "".join(s)

    def _crossover(self, a: str, b: str) -> str:
        n = min(len(a), len(b))
        if n < 4:
            return a
        cut = int(self.rng.integers(1, n))
        return a[:cut] + b[cut:]

    def run(self, *, seeds: list[str] | None = None) -> list[tuple[str, float]]:
        pop: list[str] = []
        if seeds:
            pop.extend([s for s in seeds if self._legal(s)][: self.pop_size // 2])
        while len(pop) < self.pop_size:
            c = self._random_seq()
            if self._legal(c):
                pop.append(c)

        n_elite = max(2, int(self.pop_size * self.elite_frac))
        best_overall: dict[str, float] = {}

        for gen in range(self.generations):
            scores = np.asarray(self.score_fn(pop), dtype=float)
            order = np.argsort(-scores)
            elite = [pop[i] for i in order[:n_elite]]
            for i in order[:n_elite]:
                best_overall[pop[i]] = float(scores[i])

            self.history.append({
                "generation": gen,
                "best": round(float(scores.max()), 4),
                "mean": round(float(scores.mean()), 4),
                "unique": len(set(pop)),
            })

            children: list[str] = list(elite)
            guard = 0
            while len(children) < self.pop_size and guard < self.pop_size * 40:
                guard += 1
                a = elite[int(self.rng.integers(len(elite)))]
                if self.rng.random() < self.crossover_rate:
                    b = elite[int(self.rng.integers(len(elite)))]
                    child = self._mutate(self._crossover(a, b))
                else:
                    child = self._mutate(a)
                if self._legal(child):
                    children.append(child)
            pop = children[: self.pop_size]

        return sorted(best_overall.items(), key=lambda kv: -kv[1])


class SequenceVAE:
    """Character-level VAE over fixed-width, right-padded peptides."""

    def __init__(self, *, max_len: int = 48, latent: int = 32, hidden: int = 256,
                 seed: int = 0, device: str = "auto", beta: float = 0.5):
        import torch
        nn = torch.nn
        torch.manual_seed(seed)
        self.max_len = max_len
        self.latent = latent
        self.beta = beta
        self.vocab = "-" + AA20            # index 0 is the pad/stop symbol
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        V = len(self.vocab)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") \
            if device == "auto" else device
        self.rng = np.random.default_rng(seed)

        class _VAE(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(V, 32)
                self.enc = nn.GRU(32, hidden, batch_first=True, bidirectional=True)
                self.mu = nn.Linear(hidden * 2, latent)
                self.logvar = nn.Linear(hidden * 2, latent)
                self.z2h = nn.Linear(latent, hidden)
                self.dec = nn.GRU(32, hidden, batch_first=True)
                self.out = nn.Linear(hidden, V)

            def encode(self, x):
                h, _ = self.enc(self.emb(x))
                pooled = h.mean(1)
                return self.mu(pooled), self.logvar(pooled)

            def decode(self, z, x_in):
                h0 = torch.tanh(self.z2h(z)).unsqueeze(0).contiguous()
                o, _ = self.dec(self.emb(x_in), h0)
                return self.out(o)

            def forward(self, x):
                mu, logvar = self.encode(x)
                std = torch.exp(0.5 * logvar)
                z = mu + std * torch.randn_like(std)
                shifted = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
                return self.decode(z, shifted), mu, logvar

        self.net = _VAE().to(self.device)
        self.history: list[dict] = []

    def _encode_batch(self, seqs: list[str]):
        import torch
        arr = np.zeros((len(seqs), self.max_len), dtype=np.int64)
        for i, s in enumerate(seqs):
            for j, c in enumerate(s[: self.max_len]):
                arr[i, j] = self.stoi.get(c, 0)
        return torch.as_tensor(arr, device=self.device)

    def fit(self, seqs: list[str], *, epochs: int = 120, batch_size: int = 64,
            lr: float = 1e-3, val_frac: float = 0.1):
        import torch
        X = self._encode_batch(seqs)
        n_val = max(1, int(len(seqs) * val_frac))
        perm = torch.randperm(len(seqs), device=self.device)
        Xva, Xtr = X[perm[:n_val]], X[perm[n_val:]]

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr)
        ce = torch.nn.CrossEntropyLoss(reduction="mean")
        best, bad, best_state = float("inf"), 0, None

        for ep in range(epochs):
            self.net.train()
            idx = torch.randperm(Xtr.shape[0], device=self.device)
            tot, nb = 0.0, 0
            for i in range(0, Xtr.shape[0], batch_size):
                xb = Xtr[idx[i:i + batch_size]]
                opt.zero_grad()
                logits, mu, logvar = self.net(xb)
                rec = ce(logits.reshape(-1, logits.shape[-1]), xb.reshape(-1))
                kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                # KL warm-up: without it the decoder ignores z and the samples
                # collapse to the most common residue pattern.
                warm = min(1.0, (ep + 1) / max(epochs * 0.3, 1))
                loss = rec + self.beta * warm * kld
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tot += float(loss); nb += 1

            self.net.eval()
            with torch.no_grad():
                logits, mu, logvar = self.net(Xva)
                v = float(ce(logits.reshape(-1, logits.shape[-1]), Xva.reshape(-1)))
            self.history.append({"epoch": ep, "train_loss": round(tot / max(nb, 1), 4),
                                 "val_reconstruction": round(v, 4)})
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k: t.detach().clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= 15:
                    self.history.append({"early_stop_epoch": ep})
                    break
        if best_state:
            self.net.load_state_dict(best_state)
        return self

    def sample(self, n: int, *, temperature: float = 0.9) -> list[str]:
        import torch
        self.net.eval()
        out: list[str] = []
        with torch.no_grad():
            z = torch.randn(n, self.latent, device=self.device)
            h = torch.tanh(self.net.z2h(z)).unsqueeze(0).contiguous()
            tok = torch.zeros(n, 1, dtype=torch.long, device=self.device)
            seqs = [[] for _ in range(n)]
            done = np.zeros(n, dtype=bool)
            for _ in range(self.max_len):
                o, h = self.net.dec(self.net.emb(tok), h)
                logits = self.net.out(o[:, -1, :]) / max(temperature, 1e-6)
                probs = torch.softmax(logits, dim=-1)
                tok = torch.multinomial(probs, 1)
                for i, t in enumerate(tok[:, 0].tolist()):
                    if done[i]:
                        continue
                    if t == 0:
                        done[i] = True
                    else:
                        seqs[i].append(self.vocab[t])
            out = ["".join(s) for s in seqs]
        return [s for s in out if len(s) >= 8]
