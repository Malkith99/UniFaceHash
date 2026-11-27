# =============================================================================
# UniFaceHash — core components
# =============================================================================
# Key matrix, neural hashing network, loss functions, PK batch sampler and the
# training loop. full_pipeline.py contains the same definitions in PART 2.
#
#   z = H_theta(e)          projection network: Linear(512->512) -> BN -> Linear(512->128)
#   v = tanh(R_k z)         key rotation (R_k orthogonal, derived from the user key)
#   b = sign(v)             protected binary template
# =============================================================================

import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_curve


# =============================================================================
# 1. Key matrix
# =============================================================================

def make_key_matrix(key, bits, device='cpu'):
    """Key-seeded random orthogonal bits x bits matrix. Same key -> same matrix."""
    g = torch.Generator().manual_seed(int(key))
    A = torch.randn(bits, bits, generator=g)
    Q, upper = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(upper))      # remove the QR sign bias
    return Q.to(device)


def block_keys(key, n):
    """Seeds of the B key blocks. Block 1 is the user key itself."""
    extra = np.random.RandomState(int(key) % (2**32)).randint(1, 2**31 - 1, n - 1)
    return [int(key)] + [int(k) for k in extra]


def stacked_key_matrix(key, n, bits=128, device='cpu'):
    """R_k = [R_1; ...; R_B], shape (B*bits, bits): templates of B*bits bits."""
    return torch.cat([make_key_matrix(k, bits, device) for k in block_keys(key, n)])


# =============================================================================
# 2. Neural hashing network
# =============================================================================

class HashHead(nn.Module):
    """Projection network + key rotation + binarization.
    forward(e, R) returns the continuous code v and the binary code b."""

    def __init__(self, in_dim=512, hidden_dim=512, bits=128, activation='none'):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim)]
        if activation == 'relu':
            layers.append(nn.ReLU())
        elif activation == 'leaky_relu':
            layers.append(nn.LeakyReLU(0.1))
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(hidden_dim, bits)

    def forward(self, e, R):
        z = self.out(self.body(e))
        v = torch.tanh(z @ R.T)                        # key rotation before binarization
        b = v + (torch.sign(v) - v).detach()           # STE: forward = sign, backward = identity
        return v, b


# =============================================================================
# 3. Loss functions
# =============================================================================

def batch_contrastive_loss(v, labels, temperature=0.1):
    """Discriminative loss: supervised contrastive loss over all pairs in the batch."""
    N = v.shape[0]
    v_norm = F.normalize(v, dim=1)
    sim = v_norm @ v_norm.T / temperature
    self_mask = torch.eye(N, dtype=torch.bool, device=v.device)
    sim = sim.masked_fill(self_mask, -1e4)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    pos_mask = pos_mask.masked_fill(self_mask, 0.0)
    pos_count = pos_mask.sum(dim=1).clamp(min=1)
    loss = -(pos_mask * log_prob).sum(dim=1) / pos_count
    return loss.mean()


def stability_loss(model, embeddings, R, n_augs=4, noise_std=0.01):
    """Stability loss: a perturbed embedding should give the same bits (same key)."""
    v_orig, b_orig = model(embeddings, R)
    total_dist = 0.0
    for _ in range(n_augs):
        e_aug = F.normalize(embeddings + torch.randn_like(embeddings) * noise_std, dim=1)
        v_aug, _ = model(e_aug, R)
        total_dist += ((1.0 - b_orig * v_aug).sum(dim=1) / 2.0).mean()
    return total_dist / n_augs


def quantisation_loss(v):
    """Quantization loss: push the continuous code towards +-1."""
    return (1.0 - v.abs()).mean()


def margin_loss(v1, v2, same_person):
    """Pairwise margin loss (ablation)."""
    dist = (1.0 - v1 * v2).sum(dim=1) / 2.0
    margin = v1.shape[1] * 0.5
    loss_same = dist[same_person].mean() if same_person.any() else torch.tensor(0.0)
    loss_diff = torch.clamp(margin - dist[~same_person], min=0).mean() if (~same_person).any() else torch.tensor(0.0)
    return loss_same + loss_diff


# =============================================================================
# 4. PK batch sampler
# =============================================================================

class PKSampler:
    """P identities x K embeddings per batch."""

    def __init__(self, emb, labels, P=128, K=4):
        self.emb, self.P, self.K = emb, P, K
        rows = defaultdict(list)
        for r, ident in enumerate(labels):
            rows[ident].append(r)
        self.id_to_rows = {k: np.array(v) for k, v in rows.items()}
        self.identities = np.array(sorted(self.id_to_rows.keys()))

    def sample(self, rng):
        chosen = rng.choice(self.identities, size=self.P, replace=False)
        rows = []
        for ident in chosen:
            pool = self.id_to_rows[ident]
            rows.extend(rng.choice(pool, size=self.K, replace=len(pool) < self.K))
        e = torch.from_numpy(np.asarray(self.emb[np.array(rows)])).float()
        y = torch.arange(self.P).repeat_interleave(self.K)
        return e, y


def make_margin_pairs(P, K, rng):
    """Genuine pairs of every identity block + the same number of impostor pairs."""
    g1, g2 = [], []
    for p in range(P):
        for i in range(K):
            for j in range(i + 1, K):
                g1.append(p * K + i); g2.append(p * K + j)
    g1, g2 = np.array(g1), np.array(g2)
    n = len(g1)
    b1, b2 = rng.randint(0, P, size=n), rng.randint(0, P, size=n)
    clash = b1 == b2
    while clash.any():
        b2[clash] = rng.randint(0, P, size=clash.sum())
        clash = b1 == b2
    i1 = b1 * K + rng.randint(0, K, size=n)
    i2 = b2 * K + rng.randint(0, K, size=n)
    idx1 = torch.from_numpy(np.concatenate([g1, i1])).long()
    idx2 = torch.from_numpy(np.concatenate([g2, i2])).long()
    same = torch.cat([torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)])
    return idx1, idx2, same


# =============================================================================
# 5. Training
# =============================================================================

CONFIG = dict(
    seed=1, bits=128, hidden_dim=512, activation='none',
    steps=50_000, lr=3e-4, lr_min=1e-5, P=128, K=4,
    loss_type='batch_contrastive', temperature=0.1,
    lambda_stab=0.1, lambda_quant=0.3, n_augs=4,
    keyed=True,            # a new random key matrix at every training step
    eval_every=1000, val_key=777,
)


def compute_eer(scores, is_same):
    fpr, tpr, _ = roc_curve(is_same, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return (fpr[i] + fnr[i]) / 2


@torch.no_grad()
def val_eer(model, e1, e2, is_same, R):
    model.eval()
    _, b1 = model(e1, R)
    _, b2 = model(e2, R)
    model.train()
    return compute_eer(-(b1 != b2).sum(dim=1).float().cpu().numpy(), is_same)


def train_unifacehash(cfg, sampler, val, run_dir, device):
    """Train the network; keeps the checkpoint with the lowest validation EER (best.pt)."""
    os.makedirs(run_dir, exist_ok=True)
    e1_val, e2_val, val_same = val
    L = cfg['bits']
    torch.manual_seed(cfg['seed'])
    rng = np.random.RandomState(cfg['seed'])
    model = HashHead(512, cfg['hidden_dim'], L, activation=cfg['activation']).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['steps'], eta_min=cfg['lr_min'])
    R_val = make_key_matrix(cfg['val_key'], L, device)
    R_identity = torch.eye(L, device=device)
    best, log = 1.0, []

    for step in range(1, cfg['steps'] + 1):
        e, y = sampler.sample(rng)
        e, y = e.to(device), y.to(device)
        R = make_key_matrix(rng.randint(1_000_000_000), L, device) if cfg['keyed'] else R_identity
        v, b = model(e, R)
        if cfg['loss_type'] == 'batch_contrastive':
            l_disc = batch_contrastive_loss(v, y, cfg['temperature'])
        else:
            i1, i2, same = make_margin_pairs(cfg['P'], cfg['K'], rng)
            l_disc = margin_loss(v[i1.to(device)], v[i2.to(device)], same.to(device)) / L
        loss = (l_disc
                + cfg['lambda_stab'] * stability_loss(model, e, R, n_augs=cfg['n_augs']) / L
                + cfg['lambda_quant'] * quantisation_loss(v))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

        if step % cfg['eval_every'] == 0:
            eer = val_eer(model, e1_val, e2_val, val_same, R_val)
            log.append({'step': step, 'val_eer': eer})
            if eer < best:
                best = eer
                torch.save(model.state_dict(), f'{run_dir}/best.pt')
            torch.save(model.state_dict(), f'{run_dir}/last.pt')
            pd.DataFrame(log).to_csv(f'{run_dir}/log.csv', index=False)
            print(f"step {step:6d} | val EER {eer*100:.2f}% | best {best*100:.2f}%")
    return best
