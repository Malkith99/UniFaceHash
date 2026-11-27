# =============================================================================
# UniFaceHash — full pipeline
# =============================================================================
# Cells are separated by "# %%". Run them in order.
#   PART 1  data: ArcFace embeddings and identity-disjoint split
#   PART 2  UniFaceHash core (same as unifacehash.py)
#   PART 3  training and ablation
#   PART 4  evaluation pairs and LFW
#   PART 5  baselines: fixed-threshold, BioHashing, MLP-Hash, PolyProtect
#   PART 6  recognition accuracy
#   PART 7  irreversibility (attacker without the password)
#   PART 8  unlinkability
#   PART 9  revocability
#   PART 10 security of 512-bit templates
#   PART 11 figures
# =============================================================================


# %% [0.1] Setup: imports, paths, constants
import os, io, json, math, time, pickle, hashlib
from collections import defaultdict
import numpy as np
import numpy                                   # the verbatim official code uses `numpy.`
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_curve

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Device:", device)

# ── Paths (adjust to your environment) ──
VGG_IMG_ROOT = 'data/vggface2_112x112'          # aligned 112x112 VGGFace2 images
EMB_DIR      = 'data/embeddings'                # embeddings.npy, labels.npy, filenames.npy
SPLIT_DIR    = 'data/split'                     # embeddings_/labels_/filenames_{train,val,test}.npy
LFW_BIN      = 'data/lfw.bin'                   # InsightFace LFW evaluation file
OUT          = 'outputs'

# ── Constants used everywhere ──
BITS      = 128         # network output dimension d (one key block = 128 bits)
VAL_KEY   = 777         # evaluation / deployment key (both sides of every pair)
WRONG_KEY = 12345       # the attacker's own key
GUESS_KEYS = [int(k) for k in np.random.RandomState(2311).randint(1, 2**31 - 1, 11)
              if k != VAL_KEY][:10]                                  # ten guessed keys
KEY_POOL  = np.random.RandomState(21).randint(1, 2**31 - 1, 100)     # unlinkability key pool
os.makedirs(OUT, exist_ok=True)


# %% [1.1] ArcFace embeddings of VGGFace2
# MTCNN pre-aligned 112x112 images -> buffalo_l w600k_r50 (ONNX converted to PyTorch
# with onnx2torch) -> L2-normalized 512-d.
# Output: embeddings.npy (3,137,807 x 512), labels.npy (identity folder), filenames.npy.
import cv2
from torch.utils.data import Dataset
from insightface.app import FaceAnalysis
from onnx2torch import convert

app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=-1)                                    # downloads buffalo_l
onnx_path = os.path.expanduser('~/.insightface/models/buffalo_l/w600k_r50.onnx')
arcface = convert(onnx_path).to(device).eval()

class VGGFace2Dataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []
        for identity in sorted(os.listdir(root_dir)):
            id_dir = os.path.join(root_dir, identity)
            if not os.path.isdir(id_dir):
                continue
            for img_name in sorted(os.listdir(id_dir)):
                self.samples.append((os.path.join(id_dir, img_name), identity, img_name))
        print(f"Found {len(self.samples)} images")
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        path, identity, fname = self.samples[idx]
        img = cv2.imread(path)
        if img is None:                                   # corrupted file
            return torch.zeros(3, 112, 112), identity, fname
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = (img.astype(np.float32) - 127.5) / 127.5
        return torch.from_numpy(np.transpose(img, (2, 0, 1))), identity, fname

dataset = VGGFace2Dataset(VGG_IMG_ROOT)
loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
ckpt_path = os.path.join(OUT, 'checkpoint.npz')
start_idx, all_emb, all_lbl, all_fn = 0, [], [], []
if os.path.exists(ckpt_path):
    ck = np.load(ckpt_path, allow_pickle=True)
    all_emb, all_lbl, all_fn = [ck['embeddings']], list(ck['labels']), list(ck['filenames'])
    start_idx = len(all_lbl)
    print(f"Resuming from {start_idx} images")
total = start_idx
with torch.no_grad():
    for batch_idx, (images, lbls, fnames) in enumerate(loader):
        if (batch_idx + 1) * loader.batch_size <= start_idx:
            continue
        all_emb.append(F.normalize(arcface(images.to(device)), dim=1).cpu().numpy())
        all_lbl.extend(lbls); all_fn.extend(fnames); total += len(lbls)
        if total % 500_000 < loader.batch_size and total > start_idx:
            np.savez(ckpt_path, embeddings=np.concatenate(all_emb), labels=np.array(all_lbl),
                     filenames=np.array(all_fn))
            print(f"  checkpoint: {total} images")
np.save(os.path.join(OUT, 'embeddings.npy'), np.concatenate(all_emb))
np.save(os.path.join(OUT, 'labels.npy'), np.array(all_lbl))
np.save(os.path.join(OUT, 'filenames.npy'), np.array(all_fn))
print("Saved embeddings.npy, labels.npy, filenames.npy")


# %% [1.2] Identity-disjoint train / val / test split
# 8,631 identities -> 80 / 10 / 10 % with a fixed seed (6,904 / 863 / 864 identities).
labels = np.load(os.path.join(EMB_DIR, 'labels.npy'))
identities = np.unique(labels)
rng = np.random.RandomState(42)
rng.shuffle(identities)
n = len(identities); n_train, n_val = int(n * 0.80), int(n * 0.10)
split = {'train': sorted(identities[:n_train].tolist()),
         'val':   sorted(identities[n_train:n_train + n_val].tolist()),
         'test':  sorted(identities[n_train + n_val:].tolist()),
         'seed': 42, 'note': 'Identity-disjoint split. Fixed once, reused for all runs and baselines.'}
for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
    assert not set(split[a]) & set(split[b]), f"{a}/{b} overlap"
json.dump(split, open(os.path.join(OUT, 'split.json'), 'w'), indent=2)

embeddings = np.load(os.path.join(EMB_DIR, 'embeddings.npy'))
filenames = np.load(os.path.join(EMB_DIR, 'filenames.npy'))
for name in ['train', 'val', 'test']:
    mask = np.isin(labels, split[name])
    np.save(os.path.join(OUT, f'embeddings_{name}.npy'), embeddings[mask])
    np.save(os.path.join(OUT, f'labels_{name}.npy'), labels[mask])
    np.save(os.path.join(OUT, f'filenames_{name}.npy'), filenames[mask])
    print(f"{name:5s}: {len(split[name])} identities, {mask.sum():,} embeddings")


# %% [PART 2] UniFaceHash core (same as unifacehash.py)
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


# %% [3.1] Training data and PK sampler
emb_train = np.load(os.path.join(SPLIT_DIR, 'embeddings_train.npy'), mmap_mode='r')  # 5 GB stays on disk
lbl_train = np.load(os.path.join(SPLIT_DIR, 'labels_train.npy'))
sampler = PKSampler(emb_train, lbl_train, P=CONFIG['P'], K=CONFIG['K'])
counts = np.array([len(v) for v in sampler.id_to_rows.values()])
print(f"Train: {emb_train.shape[0]:,} embeddings, {len(sampler.identities)} identities, "
      f"images per identity min {counts.min()} / median {int(np.median(counts))} / max {counts.max()}")

e, y = sampler.sample(np.random.RandomState(0))                   # check one batch
sim = e @ e.T
gen_sim = sim[y[:, None] == y[None, :]].mean()
imp_sim = sim[y[:, None] != y[None, :]].mean()
print(f"Batch {tuple(e.shape)}; mean cosine genuine {gen_sim:.3f} vs impostor {imp_sim:.3f}")
assert gen_sim > imp_sim + 0.2, "sampler problem: genuine pairs are not more similar"


# %% [3.2] Validation pairs and ArcFace ceiling
emb_val = np.load(os.path.join(SPLIT_DIR, 'embeddings_val.npy'))
lbl_val = np.load(os.path.join(SPLIT_DIR, 'labels_val.npy'))

def make_eval_pairs(labels, n_each, seed):
    """n_each genuine + n_each impostor pairs (row indices) from one split."""
    rng = np.random.RandomState(seed)
    rows_by_id = defaultdict(list)
    for r, ident in enumerate(labels):
        rows_by_id[ident].append(r)
    ids = sorted(rows_by_id.keys())
    ids_multi = [i for i in ids if len(rows_by_id[i]) >= 2]
    pairs = []
    for _ in range(n_each):                                       # genuine
        ident = ids_multi[rng.randint(len(ids_multi))]
        a, b = rng.choice(rows_by_id[ident], size=2, replace=False)
        pairs.append((a, b))
    for _ in range(n_each):                                       # impostor
        i1, i2 = rng.choice(len(ids), size=2, replace=False)
        pairs.append((rng.choice(rows_by_id[ids[i1]]), rng.choice(rows_by_id[ids[i2]])))
    is_same = np.concatenate([np.ones(n_each, dtype=int), np.zeros(n_each, dtype=int)])
    return np.array(pairs), is_same

val_pairs_path = os.path.join(OUT, 'val_pairs.npz')
if os.path.exists(val_pairs_path):
    d = np.load(val_pairs_path); val_pairs, val_same = d['pairs'], d['is_same']
else:                                                             # deterministic (seed 123)
    val_pairs, val_same = make_eval_pairs(lbl_val, n_each=10000, seed=123)
    np.savez(val_pairs_path, pairs=val_pairs, is_same=val_same)
assert (lbl_val[val_pairs[val_same == 1, 0]] == lbl_val[val_pairs[val_same == 1, 1]]).all()
assert (lbl_val[val_pairs[val_same == 0, 0]] != lbl_val[val_pairs[val_same == 0, 1]]).all()

e1_val = torch.from_numpy(emb_val[val_pairs[:, 0]]).float().to(device)
e2_val = torch.from_numpy(emb_val[val_pairs[:, 1]]).float().to(device)
cos_val = (emb_val[val_pairs[:, 0]] * emb_val[val_pairs[:, 1]]).sum(axis=1)
print(f"Val pairs: {val_same.sum()} genuine + {(val_same == 0).sum()} impostor; "
      f"ArcFace (no hashing) val EER {compute_eer(cos_val, val_same)*100:.2f}%")


# %% [3.3] Train the final model
R_val = make_key_matrix(VAL_KEY, BITS, device)
RUN_DIR = f'{OUT}/runs/final_seed1'
train_unifacehash(CONFIG, sampler, (e1_val, e2_val, val_same), RUN_DIR, device)

model = HashHead(512, 512, BITS, activation='none').to(device)
model.load_state_dict(torch.load(f'{RUN_DIR}/best.pt', map_location=device))
model.eval()                     # BatchNorm must use its saved statistics
model_path = f'{RUN_DIR}/best.pt'



# %% [3.4] Ablation study — each entry overrides CONFIG
ABLATION = {
    # discriminative loss (no activation, no auxiliary losses)
    'margin_none':      dict(loss_type='margin', lambda_stab=0.0, lambda_quant=0.0),
    'contrastive_none': dict(lambda_stab=0.0, lambda_quant=0.0),
    # activation (margin loss, no auxiliary losses)
    'margin_relu':      dict(loss_type='margin', lambda_stab=0.0, lambda_quant=0.0, activation='relu'),
    'margin_leaky':     dict(loss_type='margin', lambda_stab=0.0, lambda_quant=0.0, activation='leaky_relu'),
    # auxiliary-loss weights (contrastive, no activation)
    's0.1_q0':   dict(lambda_stab=0.1, lambda_quant=0.0),
    's0.2_q0':   dict(lambda_stab=0.2, lambda_quant=0.0),
    's0_q0.1':   dict(lambda_stab=0.0, lambda_quant=0.1),
    's0_q0.3':   dict(lambda_stab=0.0, lambda_quant=0.3),
    's0.1_q0.1': dict(lambda_stab=0.1, lambda_quant=0.1),
    's0.1_q0.2': dict(lambda_stab=0.1, lambda_quant=0.2),
    's0.2_q0.3': dict(lambda_stab=0.2, lambda_quant=0.3),
    # variants of the final model
    'final_relu':        dict(activation='relu'),
    'final_no_rotation': dict(keyed=False),
}
abl_rows = []
for name, override in ABLATION.items():
    best = train_unifacehash({**CONFIG, **override}, sampler, (e1_val, e2_val, val_same),
                             f'{OUT}/ablation/{name}', device)
    abl_rows.append({'run': name, 'best_val_eer_pct': best * 100})
pd.DataFrame(abl_rows).to_csv(f'{OUT}/ablation_results.csv', index=False)


# %% [3.5] Architecture ablation variants of HashHead
# To train a variant, uncomment it (it replaces HashHead from PART 2) and run 3.4
# with the stated settings. The training loop and loss functions are unchanged.

# ── Variant A: batch normalization before the first layer ──
# Settings: margin loss, no activation, no auxiliary losses
# (loss_type='margin', lambda_stab=0.0, lambda_quant=0.0)
# class HashHead(nn.Module):
#     # BN-FC512-FC128 -> key rotation -> tanh -> sign
#     def __init__(self, in_dim=512, hidden_dim=512, bits=128, activation='none'):
#         super().__init__()
#         self.body = nn.Sequential(
#             nn.BatchNorm1d(in_dim),
#             nn.Linear(in_dim, hidden_dim),
#         )
#         self.out = nn.Linear(hidden_dim, bits)
#
#     def forward(self, e, R):
#         z = self.out(self.body(e))
#         v = torch.tanh(z @ R.T)                       # key mixes z here
#         b = v + (torch.sign(v) - v).detach()          # STE: forward=sign, backward=identity
#         return v, b

# ── Variant B: without batch normalization ──
# Settings: margin loss, no activation, no auxiliary losses
# (loss_type='margin', lambda_stab=0.0, lambda_quant=0.0)
# class HashHead(nn.Module):
#     # FC512-FC128 -> key rotation -> tanh -> sign
#     def __init__(self, in_dim=512, hidden_dim=512, bits=128, activation='none'):
#         super().__init__()
#         self.body = nn.Sequential(
#             nn.Linear(in_dim, hidden_dim),
#         )
#         self.out = nn.Linear(hidden_dim, bits)
#
#     def forward(self, e, R):
#         z = self.out(self.body(e))
#         v = torch.tanh(z @ R.T)                       # key mixes z here
#         b = v + (torch.sign(v) - v).detach()          # STE: forward=sign, backward=identity
#         return v, b

# ── Variant C: two hidden layers ──
# Settings: margin loss, ReLU, no auxiliary losses
# (loss_type='margin', lambda_stab=0.0, lambda_quant=0.0)
# class HashHead(nn.Module):
#     # FC512-BN-ReLU-FC512-BN-ReLU-FC128 -> key rotation -> tanh -> sign
#     def __init__(self, in_dim=512, hidden_dim=512, bits=128, activation='relu'):
#         super().__init__()
#         self.body = nn.Sequential(
#             nn.Linear(in_dim, hidden_dim),
#             nn.BatchNorm1d(hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.BatchNorm1d(hidden_dim),
#             nn.ReLU(),
#         )
#         self.out = nn.Linear(hidden_dim, bits)
#
#     def forward(self, e, R):
#         z = self.out(self.body(e))
#         v = torch.tanh(z @ R.T)                       # key mixes z here
#         b = v + (torch.sign(v) - v).detach()          # STE: forward=sign, backward=identity
#         return v, b

# ── Variant D: key applied to the input embedding ──
# Settings: final configuration (CONFIG). R is 512 x 512 here, so in
# train_unifacehash the key matrices are built with 512 instead of L:
#   R = make_key_matrix(rng.randint(1_000_000_000), 512, device)
#   R_val = make_key_matrix(cfg['val_key'], 512, device)
# class HashHead(nn.Module):
#     # key rotation of e -> FC512-BN-FC128 -> tanh -> sign
#     def __init__(self, in_dim=512, hidden_dim=512, bits=128, activation='none'):
#         super().__init__()
#         self.body = nn.Sequential(
#             nn.Linear(in_dim, hidden_dim),
#             nn.BatchNorm1d(hidden_dim),
#         )
#         self.out = nn.Linear(hidden_dim, bits)
#
#     def forward(self, e, R):
#         z = self.out(self.body(e @ R.T))              # key mixes the input embedding here
#         v = torch.tanh(z)
#         b = v + (torch.sign(v) - v).detach()          # STE: forward=sign, backward=identity
#         return v, b



# %% [4.1] Test pairs for the security analysis: 10k genuine + 10k impostor
embedding_test = np.load(os.path.join(SPLIT_DIR, 'embeddings_test.npy'))
label_test = np.load(os.path.join(SPLIT_DIR, 'labels_test.npy'))
n_pairs = 10000
rng_test = np.random.RandomState(42)
unique_ids = np.unique(label_test)
genuine_idx1, genuine_idx2 = [], []
while len(genuine_idx1) < n_pairs:                       # two different images of one person
    pid = rng_test.choice(unique_ids)
    idxs = np.where(label_test == pid)[0]
    if len(idxs) < 2:
        continue
    i, j = rng_test.choice(idxs, size=2, replace=False)
    genuine_idx1.append(i); genuine_idx2.append(j)
impostor_idx1, impostor_idx2 = [], []
while len(impostor_idx1) < n_pairs:                      # images of two different people
    pid1, pid2 = rng_test.choice(unique_ids, size=2, replace=False)
    impostor_idx1.append(rng_test.choice(np.where(label_test == pid1)[0]))
    impostor_idx2.append(rng_test.choice(np.where(label_test == pid2)[0]))
idx1 = np.array(genuine_idx1 + impostor_idx1)
idx2 = np.array(genuine_idx2 + impostor_idx2)
test_same = np.array([1] * n_pairs + [0] * n_pairs)
e1_test, e2_test = embedding_test[idx1], embedding_test[idx2]
print(f"Security test pairs: {test_same.sum()} genuine + {(test_same == 0).sum()} impostor")


# %% [4.2] Accuracy test pairs (10k genuine + 1M impostor), scoring and linkage helpers
E = torch.from_numpy(embedding_test).float()               # all test embeddings, CPU
gen_i, gen_j = np.array(genuine_idx1), np.array(genuine_idx2)
N_IMP = 1_000_000                                          # FAR 0.01% rests on 100 pairs
rng_imp = np.random.RandomState(7)
imp_i = rng_imp.randint(0, len(label_test), N_IMP)
imp_j = rng_imp.randint(0, len(label_test), N_IMP)
clash = label_test[imp_i] == label_test[imp_j]
while clash.any():
    imp_j[clash] = rng_imp.randint(0, len(label_test), clash.sum())
    clash = label_test[imp_i] == label_test[imp_j]
pair_i = np.concatenate([gen_i, imp_i])
pair_j = np.concatenate([gen_j, imp_j])
is_same = np.concatenate([np.ones(len(gen_i), dtype=int), np.zeros(N_IMP, dtype=int)])
print(f"Accuracy pairs: {is_same.sum():,} genuine + {(is_same == 0).sum():,} impostor")

@torch.no_grad()
def encode_in_chunks(fn, chunk=4096):
    """Apply fn to every test embedding once (chunks on the GPU), result on the CPU."""
    return torch.cat([fn(E[k:k+chunk].to(device)).cpu() for k in range(0, len(E), chunk)])

def pair_scores(c=None, chunk=100_000):
    """Score of every accuracy pair (higher = same person): ArcFace cosine if c is None,
    else minus the normalized Hamming distance of the codes c (bool or +-1)."""
    out = []
    for k in range(0, len(pair_i), chunk):
        a, b = pair_i[k:k+chunk], pair_j[k:k+chunk]
        out.append((E[a] * E[b]).sum(dim=1) if c is None else -(c[a] != c[b]).float().mean(dim=1))
    return torch.cat(out).numpy()

@torch.no_grad()
def cos_pair_scores(P, chunk=100_000):
    """Cosine similarity of each accuracy pair for real-valued templates (PolyProtect)."""
    P = F.normalize(P.float(), dim=1)
    return torch.cat([(P[pair_i[k:k+chunk]] * P[pair_j[k:k+chunk]]).sum(dim=1)
                      for k in range(0, len(pair_i), chunk)]).numpy()

TARGETS = [1e-2, 1e-3, 1e-4]
def far_frr_report(scores):
    """EER = (FAR+FRR)/2 at the crossing; FRR at the strictest threshold with FAR <= target."""
    far, tar, thr = roc_curve(is_same, scores)
    frr = 1 - tar
    k = np.nanargmin(np.abs(frr - far))
    row = {'EER %': (far[k] + frr[k]) / 2 * 100}
    for t in TARGETS:
        m = np.where(far <= t)[0][-1]
        row[f'FRR% @FAR={t*100:g}%'] = frr[m] * 100
    return row, pd.DataFrame({'threshold': thr, 'FAR': far, 'FRR': frr})

def eer_from_scores(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = np.argmin(np.abs(fpr - fnr))
    return (fpr[i] + fnr[i]) / 2

# delta_arc: ArcFace threshold at FAR 0.1% on the 1M impostor pairs
far_a, _, thr_a = roc_curve(is_same, pair_scores(None))
tau = thr_a[np.where(far_a <= 1e-3)[0][-1]]
print(f"delta_arc (ArcFace, FAR = 0.1%) = {tau:.4f}")

# ── Unlinkability (Gomez-Barrero et al., IEEE TIFS 2018): pairs and D_sys ──
N = 10_000
mated_diff = (gen_i[:N], gen_j[:N])                        # same person, different photos
mated_same = (gen_i[:N], gen_i[:N])                        # same person, same photo
nonmated   = (imp_i[:N], imp_j[:N])
nonmated_2 = (imp_i[N:2*N], imp_j[N:2*N])                  # noise floor only
BINS = np.linspace(0, 1, 51)

def d_sys(s_mated, s_nonmated):
    """System-level linkability D_sys in [0, 1] (prior ratio 1), as in the reference code."""
    pm, _ = np.histogram(s_mated, bins=BINS)
    pnm, _ = np.histogram(s_nonmated, bins=BINS)
    pm, pnm = pm / pm.sum(), pnm / pnm.sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        lr = pm / pnm
        d = np.where(pnm == 0, 1.0, 2 * lr / (1 + lr) - 1)
    d = np.clip(np.nan_to_num(d), 0, 1)
    return float((pm * d).sum())


# %% [4.3] LFW View 2: embeddings from lfw.bin and pairs
# lfw.bin (InsightFace) holds the 112x112 aligned images AND the 6,000 pair labels.
# Same ArcFace and preprocessing as 1.1.
lfw_files = [os.path.join(OUT, f) for f in ('lfw_embeddings.npy', 'lfw_same.npy')]
if not all(os.path.exists(f) for f in lfw_files):
    from PIL import Image
    from torchvision import transforms
    from insightface.app import FaceAnalysis
    from onnx2torch import convert
    app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider']); app.prepare(ctx_id=-1)
    arcface = convert(os.path.expanduser('~/.insightface/models/buffalo_l/w600k_r50.onnx')).to(device).eval()
    with open(LFW_BIN, 'rb') as f:
        bins, issame_list = pickle.load(f, encoding='bytes')
    imgs = [np.array(Image.open(io.BytesIO(b)).convert('RGB')) for b in bins]
    prep = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
    embs = []
    with torch.no_grad():
        for k in range(0, len(imgs), 64):
            x = torch.stack([prep(im) for im in imgs[k:k+64]]).to(device)
            embs.append(F.normalize(arcface(x), dim=1).cpu().numpy())
    np.save(lfw_files[0], np.concatenate(embs))
    np.save(lfw_files[1], np.array([int(s) for s in issame_list]))
lfw_emb = np.load(lfw_files[0]); lfw_same = np.load(lfw_files[1])
E_lfw = torch.from_numpy(lfw_emb).float()
e1_lfw = E_lfw[0::2].to(device)                            # pair i = images (2i, 2i+1)
e2_lfw = E_lfw[1::2].to(device)
cos_lfw = F.cosine_similarity(e1_lfw, e2_lfw).cpu().numpy()
assert cos_lfw[lfw_same == 1].mean() > cos_lfw[lfw_same == 0].mean() + 0.2, "LFW pair labels look wrong"
print(f"LFW: {len(lfw_same)} pairs ({lfw_same.sum()} genuine)")

def compute_metrics(scores, same):
    """LFW metrics: EER, TMR at FMR 0.1% / 0.01%, best-threshold accuracy."""
    fpr, tpr, _ = roc_curve(same, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    tmr = lambda t: tpr[np.where(fpr <= t)[0][-1]] if (fpr <= t).any() else 0.0
    return {'EER %': (fpr[i] + fnr[i]) / 2 * 100, 'TMR@FMR=0.001 %': tmr(1e-3) * 100,
            'TMR@FMR=0.0001 %': tmr(1e-4) * 100, 'Accuracy %': np.max(1 - (fpr + fnr) / 2) * 100}


# %% [5.1] Baselines: fixed-threshold, BioHashing, official MLP-Hash, official PolyProtect
# ── Fixed-threshold (no protection): bit = (e >= 0), 512 bits ──
def fixed_threshold(e):
    return torch.where(e >= 0, 1.0, -1.0)

# ── BioHashing (Jin et al. 2004): token-seeded Gaussian vectors, Gram-Schmidt (QR), sign ──
def make_biohash_matrix(token, in_dim=512, bits=128):
    g = torch.Generator().manual_seed(int(token))
    A = torch.randn(in_dim, bits, generator=g)
    Q, _ = torch.linalg.qr(A)                      # orthonormal columns
    return Q.to(device)

# ── MLP-Hash (Shahreza et al., EUSIPCO 2023), official code bob.paper.eusipco2023_mlphash ──
def official_create_MLPHash(feat_vec, mlph_len, user_seed):        # VERBATIM (MLPHashing.py)
    numpy.random.seed(user_seed)
    mlphash = feat_vec
    for i, _len in enumerate(mlph_len):
        rand_mat = numpy.random.rand(len(mlphash), _len)
        orth_mat, _ = numpy.linalg.qr(rand_mat, mode='reduced')
        mlphash = numpy.dot(mlphash, orth_mat)
        mlphash = numpy.where(mlphash < 0, 0, mlphash)              # their ReLU
    thresh = numpy.mean(mlphash)
    return numpy.where(mlphash > thresh, 1, 0)

def official_mlphash(seed, lengths, in_dim=512):
    """GPU port of the above (matrices built once per key). Returns encode(e) -> {0,1}."""
    rng = np.random.RandomState(seed)               # same draws as numpy.random.seed(seed)
    mats, d = [], in_dim
    for L in lengths:
        q, _ = np.linalg.qr(rng.rand(d, L), mode='reduced')
        mats.append(torch.from_numpy(q).double().to(device))
        d = q.shape[1]
    @torch.no_grad()
    def encode(e):
        g = e.to(device).double()
        for M in mats:
            g = torch.relu(g @ M)
        return (g > g.mean(dim=1, keepdim=True)).float()
    return encode

LENGTH_512 = [1024, 1024, 512]                      # official ArcFace configuration
mlph512 = official_mlphash(VAL_KEY, LENGTH_512)
sub = E[:200].double().numpy()
ref = np.stack([official_create_MLPHash(v, LENGTH_512, VAL_KEY) for v in sub])
n_diff = int((ref != mlph512(torch.from_numpy(sub)).cpu().numpy()).sum())
print(f"MLP-Hash: official vs GPU port differ in {n_diff} of {ref.size} bits")
assert n_diff == 0

# ── PolyProtect (Krivokuca Hahn & Marcel, TBIOM 2022), official bob.paper.polyprotect_2021 ──
C_RANGE, M = 50, 5                                  # official values
def generate_C(C_range, m):                         # VERBATIM (polyprotect_mobio.py)
    neg_range = numpy.arange(-1 * C_range, 0)
    pos_range = numpy.arange(1, C_range + 1)
    whole_range = numpy.concatenate([neg_range, pos_range])
    C = numpy.random.permutation(whole_range)[0 : m]
    return C

def generate_E(m):                                  # VERBATIM
    E = numpy.random.permutation(range(1, m + 1))[0 : m]
    return E

def official_polyprotect(overlap, V, C, E):         # VERBATIM (numpy.sum on a generator == sum)
    m = len(C)
    step_size = m - overlap
    decimal_remainder, integer = math.modf((len(V) - m) / step_size)
    padding = math.ceil((1 - decimal_remainder) * step_size) if decimal_remainder > 0 else 0
    V = numpy.pad(V, (0, padding), 'constant', constant_values = (0, 0))
    starting_indices = list(range(0, len(V) - m + 1, step_size))
    P = numpy.zeros(len(starting_indices))
    for storage_ind, ind in enumerate(starting_indices):
        crnt_word = V[ind : ind + m]
        P[storage_ind] = sum((C[i] * crnt_word[i] ** (E[i]) for i in range(0, m)))
    return P

def official_params(key):
    numpy.random.seed(key)
    return generate_C(C_RANGE, M), generate_E(M)

def pp_official(key, overlap, in_dim=512):
    """GPU port: p_j = sum_i c_i v_i^e_i over windows of 5 elements. Real-valued, cosine."""
    rng = np.random.RandomState(key)
    C = rng.permutation(np.concatenate([np.arange(-C_RANGE, 0), np.arange(1, C_RANGE + 1)]))[:M]
    Ex = rng.permutation(range(1, M + 1))[:M]
    step = M - overlap
    frac, _ = math.modf((in_dim - M) / step)
    pad = math.ceil((1 - frac) * step) if frac > 0 else 0
    C_t = torch.tensor(C, dtype=torch.float64, device=device)
    E_t = torch.tensor(Ex, dtype=torch.float64, device=device)
    @torch.no_grad()
    def encode(e):
        v = F.pad(e.to(device).double(), (0, pad))
        w = v.unfold(1, M, step)                     # (N, k, m) windows
        return (C_t * w.pow(E_t)).sum(dim=2)
    return encode

C0, E0 = official_params(VAL_KEY)
for ov in range(5):
    ref = np.stack([official_polyprotect(ov, v, C0, E0) for v in sub])
    port = pp_official(VAL_KEY, ov)(torch.from_numpy(sub)).cpu().numpy()
    assert ref.shape == port.shape and np.abs(ref - port).max() < 1e-9, "PolyProtect port mismatch"
print(f"PolyProtect: official == GPU port for overlaps 0-4 (key {VAL_KEY}: C = {C0}, E = {E0})")

OVERLAP, PP_DIM = 2, 170                            # authors' recommendation -> 170-d template
@torch.no_grad()
def encode_unit(fn, X, chunk=8192):
    """PolyProtect templates, L2-normalized (comparison is cosine), float16 on the CPU."""
    return torch.cat([F.normalize(fn(X[k:k+chunk]).float(), dim=1).half().cpu() for k in range(0, len(X), chunk)])


# %% [6.1] Validation analyses: baseline table and per-bit reliability
@torch.no_grad()
def eval_binary_codes(encode, noise_std=0.01, n_stab=5000):
    b1, b2 = encode(e1_val), encode(e2_val)
    ham = (b1 != b2).sum(dim=1).float().cpu().numpy()
    g = torch.Generator(device=device).manual_seed(999)
    es = e1_val[:n_stab]
    noisy = F.normalize(es + torch.randn(es.shape, generator=g, device=device) * noise_std, dim=1)
    bits = b1.shape[1]
    return {'EER %': compute_eer(-ham, val_same) * 100,
            'flip %': (encode(es) != encode(noisy)).float().mean().item() * 100, 'bits': bits,
            'genuine dist': ham[val_same == 1].mean() / bits, 'impostor dist': ham[val_same == 0].mean() / bits}

Q_bio = make_biohash_matrix(VAL_KEY, 512, BITS)
biohash = lambda e: torch.where(e @ Q_bio >= 0, 1.0, -1.0)
ours = lambda e: model(e, R_val)[1]
df = pd.DataFrame({'Fixed-threshold': eval_binary_codes(fixed_threshold),
                   'BioHashing': eval_binary_codes(biohash),
                   'Ours': eval_binary_codes(ours)}).T
print(df.round(3))
df.to_csv(f'{OUT}/baselines_128.csv')

@torch.no_grad()
def per_bit_rates(encode):
    diff = (encode(e1_val) != encode(e2_val)).float().cpu().numpy()
    return diff[val_same == 1].mean(axis=0), diff[val_same == 0].mean(axis=0)

gen_ours, imp_ours = per_bit_rates(ours)
gen_bio, imp_bio = per_bit_rates(biohash)
gen_mlp, imp_mlp = per_bit_rates(lambda e: mlph512(e))
theta_gen = np.arccos(np.clip(cos_val[val_same == 1], -1, 1)).mean() / np.pi   # SimHash limit
stats = []
for name, g, i in [('Ours (128)', gen_ours, imp_ours), ('BioHashing (128)', gen_bio, imp_bio),
                   ('MLP-Hash (512)', gen_mlp, imp_mlp)]:
    stats.append({'method': name, 'genuine mean': g.mean(), 'genuine worst': g.max(), 'genuine best': g.min(),
                  'impostor mean': i.mean(), 'impostor min': i.min(),
                  'impostor farthest from 0.5': i[np.argmax(np.abs(i - 0.5))],
                  'bits imp < 0.05': int((i < 0.05).sum()), 'n bits': len(g)})
df = pd.DataFrame(stats)
print(df.round(3).to_string(index=False))
print(f"Random-projection prediction theta/pi for genuine pairs: {theta_gen:.3f}")
df.to_csv(f'{OUT}/perbit_stats.csv', index=False)
pd.DataFrame({'gen_ours': gen_ours, 'imp_ours': imp_ours, 'gen_bio': gen_bio, 'imp_bio': imp_bio}) \
  .to_csv(f'{OUT}/per_bit_rates_128.csv', index_label='bit')


# %% [6.2] Recognition accuracy: VGGFace2 test + LFW, all methods
model.eval()
enc_bool = {                                         # binary schemes -> bool codes
    'Fixed-threshold (512)':   lambda e: e >= 0,
    'BioHashing (128)':        lambda e: (e @ Q_bio) >= 0,
    'Ours (128)':              lambda e: model(e, R_val)[1] > 0,
    'MLP-Hash official (512)': lambda e: mlph512(e) > 0,
}
vgg, lfw, curves = {}, {}, []
row, curve = far_frr_report(pair_scores(None))
vgg['ArcFace float (no protection)'] = row; curves.append(curve.assign(method='ArcFace'))
lfw['ArcFace float (no protection)'] = compute_metrics(cos_lfw, lfw_same)
with torch.no_grad():
    for name, fn in enc_bool.items():
        row, curve = far_frr_report(pair_scores(encode_in_chunks(fn)))
        vgg[name] = row; curves.append(curve.assign(method=name))
        lfw[name] = compute_metrics(-(fn(e1_lfw) != fn(e2_lfw)).float().sum(1).cpu().numpy(), lfw_same)
    for ov in range(5):
        P = encode_in_chunks(pp_official(VAL_KEY, ov))
        row, _ = far_frr_report(cos_pair_scores(P))
        vgg[f'PolyProtect official, overlap {ov}'] = {**row, 'length': P.shape[1]}
    pp2 = pp_official(VAL_KEY, OVERLAP)
    lfw['PolyProtect official (overlap 2)'] = compute_metrics(
        F.cosine_similarity(pp2(e1_lfw), pp2(e2_lfw)).cpu().numpy(), lfw_same)
df_vgg, df_lfw = pd.DataFrame(vgg).T, pd.DataFrame(lfw).T
print("VGGFace2 test:\n", df_vgg.round(2))
print("LFW:\n", df_lfw.round(2))
df_vgg.to_csv(f'{OUT}/far_frr_test.csv')
df_lfw.to_csv(f'{OUT}/lfw_results.csv')
pd.concat(curves).to_csv(f'{OUT}/far_frr_curves_test.csv', index=False)


# %% [6.3] Longer templates from the same network: stacked key blocks
# b = sign([R_1; ...; R_B] z); continuous z = upper bound.
@torch.no_grad()
def net_z(X, net=model, chunk=8192):
    return torch.cat([net.out(net.body(X[k:k+chunk].to(device))).cpu() for k in range(0, len(X), chunk)])

def codes(Zx, R):
    return (Zx.to(device) @ R.T > 0).cpu()

def stacked_R(key, n):
    return stacked_key_matrix(key, n, BITS, device)

Z = net_z(E); Z1_lfw, Z2_lfw = net_z(e1_lfw), net_z(e2_lfw)
gen = is_same == 1
rows = []
Zn = F.normalize(Z, dim=1)
s = torch.cat([(Zn[pair_i[k:k+100_000]] * Zn[pair_j[k:k+100_000]]).sum(1) for k in range(0, len(pair_i), 100_000)]).numpy()
acc, _ = far_frr_report(s)
lfw_r = compute_metrics(F.cosine_similarity(Z1_lfw, Z2_lfw).numpy(), lfw_same)
rows.append({'template': 'continuous z (ceiling, not protected)', 'bits': np.nan, **acc,
             **{f'LFW {k}': v for k, v in lfw_r.items()}})
for n in [1, 2, 3, 4]:
    R = stacked_R(VAL_KEY, n)
    sc = pair_scores(codes(Z, R))
    acc, _ = far_frr_report(sc)
    lfw_r = compute_metrics(-(codes(Z1_lfw, R) != codes(Z2_lfw, R)).float().mean(1).numpy(), lfw_same)
    row = {'template': f'{n} stacked rotation(s)', 'bits': BITS * n, **acc,
           **{f'LFW {k}': v for k, v in lfw_r.items()},
           'genuine bit disagreement': -sc[gen].mean(), 'impostor bit disagreement': -sc[~gen].mean()}
    pool_R = [stacked_R(int(k), n) for k in KEY_POOL]
    def sims(pairs, same_key, rng):
        i, j = pairs
        ka = rng.randint(100, size=len(i))
        kb = ka.copy() if same_key else (ka + rng.randint(1, 100, size=len(i))) % 100
        c1 = torch.empty(len(i), BITS * n, dtype=torch.bool); c2 = torch.empty_like(c1)
        for k in range(100):
            s1, s2 = np.where(ka == k)[0], np.where(kb == k)[0]
            if len(s1): c1[s1] = codes(Z[i[s1]], pool_R[k])
            if len(s2): c2[s2] = codes(Z[j[s2]], pool_R[k])
        return 1 - (c1 != c2).float().mean(1).numpy()
    for label, same, seed in [('different keys', False, 2101), ('same key', True, 2102)]:
        rng = np.random.RandomState(seed)
        row[f'D_sys {label}'] = d_sys(sims(mated_diff, same, rng), sims(nonmated, same, rng))
    rows.append(row); del pool_R
    print(f"{BITS*n:3d} bits: EER {row['EER %']:.2f}  FRR@0.1% {row['FRR% @FAR=0.1%']:.2f}  "
          f"FRR@0.01% {row['FRR% @FAR=0.01%']:.2f}  D_sys {row['D_sys different keys']:.3f}")
pd.DataFrame(rows).to_csv(f'{OUT}/stacked_rotations.csv', index=False)


# %% [6.4] BioHashing at 128, 256, 512 bits
rows = []
for bits in [128, 256, 512]:
    Q = make_biohash_matrix(VAL_KEY, 512, bits).to(device)
    with torch.no_grad():
        C = torch.cat([(E[k:k+8192].to(device) @ Q >= 0).cpu() for k in range(0, len(E), 8192)])
        c1, c2 = e1_lfw @ Q >= 0, e2_lfw @ Q >= 0
    acc, _ = far_frr_report(pair_scores(C))
    lfw_r = compute_metrics(-(c1 != c2).float().mean(1).cpu().numpy(), lfw_same)
    rows.append({'method': 'BioHashing', 'bits': bits, **acc, **{f'LFW {k}': v for k, v in lfw_r.items()}})
    print(f"BioHashing {bits}: EER {acc['EER %']:.2f}  FRR@0.1% {acc['FRR% @FAR=0.1%']:.2f}")
pd.DataFrame(rows).to_csv(f'{OUT}/biohash_lengths.csv', index=False)


# %% [6.5] Five training seeds of the final configuration
SEEDS = [1, 2, 3, 4, 5]
ms_rows = []
for seed in SEEDS:
    run = f'{OUT}/multiseed/seed{seed}'
    os.makedirs(run, exist_ok=True)
    if os.path.exists(f'{run}/result.json'):
        res = json.load(open(f'{run}/result.json')); ms_rows.append(res); print(f"seed {seed}: loaded"); continue
    best = train_unifacehash({**CONFIG, 'seed': seed}, sampler, (e1_val, e2_val, val_same), run, device)
    net = HashHead(512, 512, BITS, activation='none').to(device)
    net.load_state_dict(torch.load(f'{run}/best.pt', map_location=device)); net.eval()
    Zs, Z1s, Z2s = net_z(E, net), net_z(e1_lfw, net), net_z(e2_lfw, net)
    res = {'seed': seed, 'best val EER %': best * 100}
    for n in (1, 4):                                 # 128 and 512 bits
        R = stacked_R(VAL_KEY, n)
        acc, _ = far_frr_report(pair_scores(codes(Zs, R)))
        lfw_r = compute_metrics(-(codes(Z1s, R) != codes(Z2s, R)).float().mean(1).numpy(), lfw_same)
        res.update({f'{BITS*n} {k}': v for k, v in acc.items()})
        res.update({f'{BITS*n} LFW {k}': v for k, v in lfw_r.items()})
    json.dump(res, open(f'{run}/result.json', 'w')); ms_rows.append(res)
    print(f"seed {seed}: 128 bits EER {res['128 EER %']:.2f} | 512 bits EER {res['512 EER %']:.2f}")
df = pd.DataFrame(ms_rows)
df.to_csv(f'{OUT}/multiseed_per_seed.csv', index=False)
summary = df.drop(columns='seed').agg(['mean', 'std']).T            # sample std (ddof = 1)
summary['mean +- std'] = summary.apply(lambda r: f"{r['mean']:.2f} +- {r['std']:.2f}", axis=1)
print(summary.round(3).to_string())
summary.to_csv(f'{OUT}/multiseed_summary.csv')


# %% [6.6] Same recipe with a 512-d output and one 512 x 512 key block
OUT_DIM = 512
run = f'{OUT}/runs/d{OUT_DIM}_h512_none_50000_seed1'
best = train_unifacehash({**CONFIG, 'bits': OUT_DIM}, sampler, (e1_val, e2_val, val_same), run, device)
net = HashHead(512, 512, OUT_DIM, activation='none').to(device)
net.load_state_dict(torch.load(f'{run}/best.pt', map_location=device)); net.eval()
Zd, Zd1, Zd2 = net_z(E, net), net_z(e1_lfw, net), net_z(e2_lfw, net)
R_u = make_key_matrix(VAL_KEY, OUT_DIM, device)
rows = []
Zn = F.normalize(Zd, dim=1)
s = torch.cat([(Zn[pair_i[k:k+100_000]] * Zn[pair_j[k:k+100_000]]).sum(1) for k in range(0, len(pair_i), 100_000)]).numpy()
acc, _ = far_frr_report(s)
rows.append({'template': f'continuous z, d = {OUT_DIM} (ceiling)', **acc,
             **{f'LFW {k}': v for k, v in compute_metrics(F.cosine_similarity(Zd1, Zd2).numpy(), lfw_same).items()}})
sc = pair_scores(codes(Zd, R_u))
acc, _ = far_frr_report(sc)
row = {'template': f'{OUT_DIM} bits (one rotation)', **acc,
       **{f'LFW {k}': v for k, v in compute_metrics(-(codes(Zd1, R_u) != codes(Zd2, R_u)).float().mean(1).numpy(), lfw_same).items()},
       'genuine bit disagreement': -sc[is_same == 1].mean(), 'impostor bit disagreement': -sc[is_same == 0].mean()}
def sims(pairs, same_key, rng_k):
    i, j = pairs
    ka = rng_k.randint(100, size=len(i))
    kb = ka.copy() if same_key else (ka + rng_k.randint(1, 100, size=len(i))) % 100
    c1 = torch.empty(len(i), OUT_DIM, dtype=torch.bool); c2 = torch.empty_like(c1)
    for k in range(100):
        s1, s2 = np.where(ka == k)[0], np.where(kb == k)[0]
        if len(s1) == 0 and len(s2) == 0: continue
        Rk = make_key_matrix(int(KEY_POOL[k]), OUT_DIM, device)
        if len(s1): c1[s1] = codes(Zd[i[s1]], Rk)
        if len(s2): c2[s2] = codes(Zd[j[s2]], Rk)
    return 1 - (c1 != c2).float().mean(1).numpy()
for label, same, seed in [('different keys', False, 2101), ('same key', True, 2102)]:
    r = np.random.RandomState(seed)
    row[f'D_sys {label}'] = d_sys(sims(mated_diff, same, r), sims(nonmated, same, r))
rows.append(row)
pd.DataFrame(rows).assign(best_val_eer_pct=best * 100).to_csv(f'{OUT}/d{OUT_DIM}_test_eval.csv', index=False)
print(pd.DataFrame(rows).round(3).T.to_string())


# %% [7.1] Irreversibility setup: training embeddings and the attacker network
# Threat model: the attacker has the template database (salt + template), the
# projection network and public embeddings, but NOT the password -> every key is wrong.
embedding_train_t = torch.from_numpy(np.load(os.path.join(SPLIT_DIR, 'embeddings_train.npy'))).float()  # ~5 GB RAM
gm = test_same == 1
e1_t, e2_t = torch.from_numpy(e1_test).float(), torch.from_numpy(e2_test).float()

class Attacker(nn.Module):
    """Inverter template -> embedding: 3 layers, ReLU, wider than our network."""
    def __init__(self, bits=128, emb_dim=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(bits, 512), nn.BatchNorm1d(512), nn.ReLU(),
                                 nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(),
                                 nn.Linear(512, emb_dim))
    def forward(self, b):
        return F.normalize(self.net(b), dim=1)

def sar_of(cos1, cos2):
    """Type-I: reconstruction vs the same image; Type-II: vs another image of the person."""
    return {'Type-I SAR %': (cos1 >= tau).mean() * 100, 'Type-II SAR %': (cos2 >= tau).mean() * 100,
            'mean cos I': cos1.mean(), 'mean cos II': cos2.mean(), 'tau': tau}


# %% [7.2] Learning-based attack with one wrong key
# Inverter trained on all training embeddings hashed under WRONG_KEY (50 epochs,
# Adam 1e-3, batch 512), applied to the stored templates (key 777) of image 1 of
# each genuine test pair.
@torch.no_grad()
def encode_store(fn, X, dtype, chunk=8192):
    return torch.cat([fn(X[k:k+chunk].to(device)).to(dtype).cpu() for k in range(0, len(X), chunk)])

def learned_attack_one_key(fn_wrong, fn_user, nbits, store_dtype, to_input, epochs=50, seed=0):
    X_train = encode_store(fn_wrong, embedding_train_t, store_dtype)          # attacker's training codes
    T = encode_store(fn_user, e1_t, store_dtype)                             # stolen templates
    torch.manual_seed(seed)
    atk = Attacker(bits=nbits).to(device)
    opt = torch.optim.Adam(atk.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(X_train, embedding_train_t), batch_size=512, shuffle=True)
    for epoch in range(epochs):
        atk.train(); tot = 0
        for xb, eb in loader:
            loss = (1 - F.cosine_similarity(atk(to_input(xb).to(device)), eb.to(device))).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"    epoch {epoch+1}/{epochs}: cos_dist {tot/len(loader):.4f}")
    atk.eval()
    with torch.no_grad():
        rec = torch.cat([atk(to_input(T[k:k+4096]).to(device)).cpu() for k in range(0, len(T), 4096)])
    return F.cosine_similarity(rec, e1_t).numpy()[gm], F.cosine_similarity(rec[gm], e2_t[gm]).numpy()

pm1 = lambda b: b.float() * 2 - 1                    # {0,1} -> {-1,+1}
R_wrong = make_key_matrix(WRONG_KEY, BITS, device)
Q_wrong = make_biohash_matrix(WRONG_KEY, 512, BITS)
pp_real, pp_wrong = pp_official(VAL_KEY, OVERLAP), pp_official(WRONG_KEY, OVERLAP)
ATTACKS = [
    ('Ours (128)',              lambda e: model(e, R_wrong)[1] > 0, lambda e: model(e, R_val)[1] > 0, BITS,   torch.bool, pm1),
    ('BioHashing (128)',        lambda e: e @ Q_wrong >= 0,         lambda e: e @ Q_bio >= 0,         BITS,   torch.bool, pm1),
    ('MLP-Hash official (512)', official_mlphash(WRONG_KEY, LENGTH_512), mlph512,                     512,    torch.bool, pm1),
    ('PolyProtect (overlap 2)', lambda e: F.normalize(pp_wrong(e).float(), dim=1),
                                lambda e: F.normalize(pp_real(e).float(), dim=1),                     PP_DIM, torch.float16, lambda x: x.float()),
]
sar_rows = []
for name, fw, fu, nb, dt, ti in ATTACKS:
    print(name)
    c1, c2 = learned_attack_one_key(fw, fu, nb, dt, ti)
    sar_rows.append({'method': name, 'attack': 'learning-based, one wrong key', **sar_of(c1, c2)})
    print(f"  Type-I {sar_rows[-1]['Type-I SAR %']:.2f}%  Type-II {sar_rows[-1]['Type-II SAR %']:.2f}%")
pd.DataFrame(sar_rows).to_csv(f'{OUT}/sar_wrongkey_all.csv', index=False)


# %% [7.3] Optimization-based attack through a wrong key (FaceCloak protocol)
# 500 templates, 10 random starts from the training distribution, Adam lr 0.01,
N_T, N_G, N_S, LR_A = 500, 10, 1000, 0.01
e1_500 = torch.from_numpy(e1_test[:N_T]).float().to(device)   # first 500 = genuine pairs
e2_500 = torch.from_numpy(e2_test[:N_T]).float().to(device)
mu, sd = embedding_train_t.mean(0).to(device), embedding_train_t.std(0).to(device)
with torch.no_grad():
    t_ours = model(e1_500, R_val)[1]
    t_bio = torch.where(e1_500 @ Q_bio >= 0, 1.0, -1.0)

def optim_attack(loss_fn):
    best1 = torch.full((N_T,), -1.0, device=device); best2 = best1.clone()
    for g in range(N_G):
        x = F.normalize(torch.randn(N_T, 512, device=device) * sd + mu, dim=1).requires_grad_(True)
        opt = torch.optim.Adam([x], lr=LR_A)
        for step in range(N_S):
            loss = loss_fn(F.normalize(x, dim=1))
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            xf = F.normalize(x, dim=1)
            best1 = torch.maximum(best1, F.cosine_similarity(xf, e1_500))
            best2 = torch.maximum(best2, F.cosine_similarity(xf, e2_500))
    return best1.cpu().numpy(), best2.cpu().numpy()

def loss_ours(x):                                    # match the template through the WRONG key
    v, _ = model(x, R_wrong)
    return F.mse_loss(v, t_ours)

def loss_bio(x):
    proj = x @ Q_wrong
    return F.mse_loss(proj, t_bio * proj.abs().mean().detach())

opt_rows = []
for name, lf in [('Ours (128, wrong key)', loss_ours), ('BioHashing (128, wrong key)', loss_bio)]:
    t0 = time.time()
    c1, c2 = optim_attack(lf)
    opt_rows.append({'method': name, 'attack': 'optimization (Adam), wrong key', **sar_of(c1, c2),
                     'time (s)': time.time() - t0})
    print(opt_rows[-1])
model.zero_grad(set_to_none=True)                    # gradients reached the network; clear them
pd.DataFrame(opt_rows).to_csv(f'{OUT}/optim_sar_facecloak_protocol.csv', index=False)


# %% [7.4] Learning-based attack with ten guessed keys
# One inverter per guessed key (10 epochs, first 1M training embeddings); success if
# ANY of the ten reconstructions is accepted. Chance level 1 - 0.999^10 = 1.0%.
KG_DIR = f'{OUT}/keyguess'; os.makedirs(KG_DIR, exist_ok=True)
N_TR, EPOCHS = 1_000_000, 10
e1g = torch.from_numpy(e1_test[gm]).float()
e2g = torch.from_numpy(e2_test[gm]).float().to(device)
E_tr = embedding_train_t[:N_TR]

@torch.no_grad()
def enc_ours(e, key):
    R = R_val if key == VAL_KEY else make_key_matrix(key, BITS, device)
    return model(e.to(device), R)[1].float()
_bio_cache, _mlp_cache = {}, {}
@torch.no_grad()
def enc_bio(e, key):
    if key not in _bio_cache: _bio_cache[key] = make_biohash_matrix(key, 512, BITS)
    return torch.where(e.to(device) @ _bio_cache[key] >= 0, 1.0, -1.0)
@torch.no_grad()
def enc_mlp(e, key):
    if key not in _mlp_cache: _mlp_cache[key] = official_mlphash(key, LENGTH_512)
    return _mlp_cache[key](e).float() * 2 - 1
@torch.no_grad()
def encode_key(fn, X, key, chunk=8192):
    return torch.cat([fn(X[k:k+chunk], key).to(torch.int8).cpu() for k in range(0, len(X), chunk)])

kg_rows = []
for name, fn, nbits in [('Proposed (128)', enc_ours, BITS), ('BioHashing (128)', enc_bio, BITS),
                        ('MLP-Hash (512)', enc_mlp, 512)]:
    tag = name.split()[0].lower()
    target = encode_key(fn, e1g, VAL_KEY)
    best1 = torch.full((len(e1g),), -1.0); best2 = best1.clone()
    for g, key in enumerate(GUESS_KEYS):
        f = f'{KG_DIR}/{tag}_key{g}.npz'
        if os.path.exists(f):
            d = np.load(f); c1, c2 = torch.from_numpy(d['c1']), torch.from_numpy(d['c2'])
        else:
            cds = encode_key(fn, E_tr, key)
            torch.manual_seed(g)
            atk = Attacker(bits=nbits).to(device)
            opt = torch.optim.Adam(atk.parameters(), lr=1e-3)
            for epoch in range(EPOCHS):
                atk.train()
                for idx in torch.randperm(N_TR).split(512):
                    loss = (1 - F.cosine_similarity(atk(cds[idx].float().to(device)), E_tr[idx].to(device))).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            atk.eval()
            with torch.no_grad():
                r = torch.cat([atk(target[k:k+4096].float().to(device)) for k in range(0, len(target), 4096)])
                c1, c2 = F.cosine_similarity(r, e1g.to(device)).cpu(), F.cosine_similarity(r, e2g).cpu()
            np.savez(f, c1=c1.numpy(), c2=c2.numpy()); del cds
        best1, best2 = torch.maximum(best1, c1), torch.maximum(best2, c2)
    kg_rows.append({'method': name, 'attack': 'learning-based, 10 key guesses (any)',
                    **sar_of(best1.numpy(), best2.numpy()), 'chance level %': (1 - 0.999 ** 10) * 100})
    print(kg_rows[-1])
pd.DataFrame(kg_rows).to_csv(f'{OUT}/sar_keyguess_all.csv', index=False)


# %% [7.5] PolyProtect on ArcFace: degeneracy and key guessing
# |v| ~ 0.035, so v^2..v^5 vanish and p_j ~ c * v (exponent-1 term): the template is a
# scaled subsample of the embedding; the key only picks 1 of 5 offsets and a sign.
def pp_key(key):
    rng = np.random.RandomState(key)
    C = rng.permutation(np.concatenate([np.arange(-C_RANGE, 0), np.arange(1, C_RANGE + 1)]))[:M]
    return C, rng.permutation(range(1, M + 1))[:M]

def pp_windows(e, overlap, in_dim=512):
    step = M - overlap
    frac, _ = math.modf((in_dim - M) / step)
    pad = math.ceil((1 - frac) * step) if frac > 0 else 0
    return F.pad(e.to(device).double(), (0, pad)).unfold(1, M, step)      # (N, k, 5)

def subsample(e, offset, overlap=OVERLAP):
    return pp_windows(e, overlap)[:, :, offset].float()

def scatter_back(s, offset, overlap=OVERLAP, in_dim=512):
    """Zero-fill reconstruction: the subsample put back at its embedding positions."""
    step = M - overlap
    pos = torch.arange(s.shape[1], device=s.device) * step + offset
    keep = pos < in_dim
    out = torch.zeros(s.shape[0], in_dim, device=s.device)
    out[:, pos[keep]] = s[:, keep]
    return F.normalize(out, dim=1)

C0, E0 = pp_key(VAL_KEY); off0 = list(E0).index(1)
for ov in (2, 4):                                    # A. degeneracy
    P = pp_official(VAL_KEY, ov)(e1_t).float()
    c = F.cosine_similarity(P, subsample(e1_t, off0, ov) * float(C0[off0]))
    print(f"overlap {ov}: cos(P, exponent-1 term) mean {c.mean():.4f}  min {c.min():.4f}")

e1g_d = torch.from_numpy(e1_test[gm]).float().to(device)
P_stored = F.normalize(pp_official(VAL_KEY, OVERLAP)(e1g_d).float(), dim=1)
GUESSES = [(o, s) for o in range(M) for s in (1, -1)]                  # 5 offsets x 2 signs

def sar_any(recon_fn):
    b1 = torch.full((len(e1g_d),), -1.0, device=device); b2 = b1.clone()
    for o, s in GUESSES:
        r = recon_fn(s * P_stored, o)
        b1 = torch.maximum(b1, F.cosine_similarity(r, e1g_d)); b2 = torch.maximum(b2, F.cosine_similarity(r, e2g))
    return sar_of(b1.cpu().numpy(), b2.cpu().numpy())

pk_rows = [{'attack': 'zero-fill, 10 key guesses (no training)', **sar_any(lambda p, o: scatter_back(p, o))}]
inverters = {}
for o in range(M):                                   # B2. one inverter per offset, no key needed
    torch.manual_seed(o)
    atk = Attacker(bits=subsample(e1_t[:2], o).shape[1]).to(device)
    opt = torch.optim.Adam(atk.parameters(), lr=1e-3)
    for epoch in range(10):
        atk.train()
        for k in torch.randperm(N_TR).split(512):
            e = embedding_train_t[k].to(device)
            loss = (1 - F.cosine_similarity(atk(F.normalize(subsample(e, o), dim=1)), e)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    inverters[o] = atk.eval()
with torch.no_grad():
    pk_rows.append({'attack': 'learned inverter per offset, 10 key guesses', **sar_any(lambda p, o: inverters[o](p))})
print(pd.DataFrame(pk_rows).round(3).to_string())
pd.DataFrame(pk_rows).assign(method='PolyProtect official (overlap 2)').to_csv(f'{OUT}/polyprotect_keyguess_sar.csv', index=False)

# C. linkage with |cosine| (the attacker does not know the sign of c)
pos_pool = np.array([list(pp_key(int(k))[1]).index(1) for k in KEY_POOL])
def abs_sims(pairs, rng):
    i, j = pairs
    ka = rng.randint(100, size=len(i)); kb = (ka + rng.randint(1, 100, size=len(i))) % 100
    c1 = torch.empty(len(i), PP_DIM, dtype=torch.float16); c2 = torch.empty(len(j), PP_DIM, dtype=torch.float16)
    for k in range(100):
        s1, s2 = np.where(ka == k)[0], np.where(kb == k)[0]
        fn = pp_official(int(KEY_POOL[k]), OVERLAP)
        if len(s1): c1[s1] = encode_unit(fn, E[i[s1]])
        if len(s2): c2[s2] = encode_unit(fn, E[j[s2]])
    return (c1.float() * c2.float()).sum(dim=1).abs().numpy(), pos_pool[ka] == pos_pool[kb]
rng = np.random.RandomState(2101)
s_m, sp_m = abs_sims(mated_diff, rng); s_nm, _ = abs_sims(nonmated, rng)
print(f"D_sys with |cos|: {d_sys(s_m, s_nm):.4f}; mated pairs sharing the exponent-1 position "
      f"{sp_m.mean()*100:.1f}% (|cos| {s_m[sp_m].mean():.3f} vs {s_m[~sp_m].mean():.3f})")


# %% [7.6] PolyProtect on scaled embeddings gamma * e
PS_DIR = f'{OUT}/pp_scaled'; os.makedirs(PS_DIR, exist_ok=True)
SCALES = [1.0, 5.0, 10.0, math.sqrt(512), 50.0]
D2_MAX_EER = 8.0                                     # ten-guess attack only below this EER
STEP = M - OVERLAP
_frac, _ = math.modf((512 - M) / STEP)
PAD = math.ceil((1 - _frac) * STEP) if _frac > 0 else 0
C_VALS = torch.cat([torch.arange(-C_RANGE, 0), torch.arange(1, C_RANGE + 1)]).double().to(device)
e1g_s = torch.from_numpy(e1_test[gm]).float().to(device)

def pp_scaled(key, alpha):
    enc = pp_official(key, OVERLAP)
    return lambda e: F.normalize(enc(alpha * e.to(device)).float(), dim=1)

def win_scaled(e):
    return F.pad(e.to(device).double(), (0, PAD)).unfold(1, M, STEP)

def pp_random_keys(e, alpha):
    """A fresh random key per row (key-agnostic attacker)."""
    n = len(e)
    C = C_VALS[torch.rand(n, len(C_VALS), device=device).argsort(dim=1)[:, :M]]
    Ex = (torch.rand(n, M, device=device).argsort(dim=1) + 1).double()
    return F.normalize((C[:, None, :] * win_scaled(alpha * e).pow(Ex[:, None, :])).sum(dim=2).float(), dim=1)

@torch.no_grad()
def encode_rows(fn, X, chunk=8192):
    return torch.cat([fn(X[k:k+chunk]).cpu() for k in range(0, len(X), chunk)])

def train_pp_inverter(make_P, seed):
    torch.manual_seed(seed)
    atk = Attacker(bits=PP_DIM).to(device)
    opt = torch.optim.Adam(atk.parameters(), lr=1e-3)
    for epoch in range(EPOCHS):
        atk.train()
        for idx in torch.randperm(N_TR).split(512):
            e = E_tr[idx].to(device)
            loss = (1 - F.cosine_similarity(atk(make_P(e)), e)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return atk.eval()

@torch.no_grad()
def attack_cos(atk, P_target):
    r = torch.cat([atk(P_target[k:k+4096].to(device)) for k in range(0, len(P_target), 4096)])
    return F.cosine_similarity(r, e1g_s).cpu(), F.cosine_similarity(r, e2g).cpu()

def pp_keyed_sims(pairs, alpha, rng):
    i, j = pairs
    ka = rng.randint(100, size=len(i)); kb = (ka + rng.randint(1, 100, size=len(i))) % 100
    c1 = torch.empty(len(i), PP_DIM); c2 = torch.empty(len(j), PP_DIM)
    for k in range(100):
        s1, s2 = np.where(ka == k)[0], np.where(kb == k)[0]
        if len(s1) == 0 and len(s2) == 0: continue
        fn = pp_scaled(int(KEY_POOL[k]), alpha)
        with torch.no_grad():
            if len(s1): c1[s1] = fn(E[i[s1]]).cpu()
            if len(s2): c2[s2] = fn(E[j[s2]]).cpu()
    return (c1 * c2).sum(dim=1).numpy()

ps_rows = []
for alpha in SCALES:
    f = f'{PS_DIR}/alpha_{alpha:.2f}.json'
    if os.path.exists(f):
        ps_rows.append(json.load(open(f))); continue
    t0 = time.time()
    row = {'alpha': alpha, 'mean |alpha v|': (alpha * E.abs()).mean().item()}
    w = win_scaled(alpha * E[:20000])                                # A. degeneracy
    P0 = (torch.tensor(C0, device=device).double() * w.pow(torch.tensor(E0, device=device).double())).sum(2)
    for pos in range(M):
        term = C0[pos] * w[:, :, pos].pow(int(E0[pos]))
        row[f'cos(P, exponent {E0[pos]} term)'] = F.cosine_similarity(P0, term, dim=1).mean().item()
    del w, P0
    P_test = encode_rows(pp_scaled(VAL_KEY, alpha), E)              # B. accuracy
    acc, _ = far_frr_report(cos_pair_scores(P_test)); row.update(acc); del P_test
    fn = pp_scaled(VAL_KEY, alpha)
    with torch.no_grad():
        row.update({f'LFW {k}': v for k, v in compute_metrics(
            F.cosine_similarity(fn(e1_lfw), fn(e2_lfw)).cpu().numpy(), lfw_same).items()})
    r = np.random.RandomState(2101)                                  # C. unlinkability
    s_m, s_nm = pp_keyed_sims(mated_diff, alpha, r), pp_keyed_sims(nonmated, alpha, r)
    row['D_sys (cos+1)/2'] = d_sys((s_m + 1) / 2, (s_nm + 1) / 2)
    row['D_sys |cos|'] = d_sys(np.abs(s_m), np.abs(s_nm))
    P_target = encode_rows(pp_scaled(VAL_KEY, alpha), e1g_s)         # D1. key-agnostic inverter
    c1, c2 = attack_cos(train_pp_inverter(lambda e: pp_random_keys(e, alpha), seed=0), P_target)
    row['SAR key-agnostic I %'] = (c1 >= tau).float().mean().item() * 100
    row['SAR key-agnostic II %'] = (c2 >= tau).float().mean().item() * 100
    if row['EER %'] < D2_MAX_EER:                                    # D2. ten guessed keys
        b1 = torch.full((len(e1g_s),), -1.0); b2 = b1.clone()
        for g, key in enumerate(GUESS_KEYS):
            c1, c2 = attack_cos(train_pp_inverter(pp_scaled(key, alpha), seed=g), P_target)
            b1, b2 = torch.maximum(b1, c1), torch.maximum(b2, c2)
        row['SAR 10 guesses I %'] = (b1 >= tau).float().mean().item() * 100
        row['SAR 10 guesses II %'] = (b2 >= tau).float().mean().item() * 100
    row['minutes'] = (time.time() - t0) / 60
    json.dump(row, open(f, 'w')); ps_rows.append(row)
    print(f"alpha {alpha:.2f}: EER {row['EER %']:.2f}  D_sys {row['D_sys (cos+1)/2']:.3f}")
pd.DataFrame(ps_rows).to_csv(f'{OUT}/polyprotect_scaled.csv', index=False)


# %% [8.1] Unlinkability D_sys, all methods
# Two databases enrolled with DIFFERENT keys; linkage score = Hamming similarity
# (or (cos + 1) / 2 for PolyProtect). Same-key rows are controls.
rng_k = np.random.RandomState(21)
_ = rng_k.randint(1, 2**31 - 1, 100)                 # KEY_POOL was drawn from this stream first

def key_ids(n, same):
    a = rng_k.randint(100, size=n)
    b = a.copy() if same else (a + rng_k.randint(1, 100, size=n)) % 100
    return a, b

def ours_fn(key):
    R = make_key_matrix(key, BITS, device)
    return lambda e: model(e, R)[1] > 0

def bio_fn(key):
    Q = make_biohash_matrix(key, 512, BITS)
    return lambda e: (e @ Q) >= 0

@torch.no_grad()
def keyed_codes(make_fn, idx, kid):
    parts, order = [], []
    for k in np.unique(kid):
        sel = np.where(kid == k)[0]
        parts.append(make_fn(KEY_POOL[k])(E[idx[sel]].to(device)).cpu()); order.append(sel)
    out, order = torch.cat(parts), np.concatenate(order)
    res = torch.empty_like(out); res[order] = out
    return res

def pair_similarity(method, pairs, same_key):
    i, j = pairs
    if method == 'Fixed-threshold':
        c1, c2 = E[i] >= 0, E[j] >= 0
    else:
        mk = ours_fn if method == 'Ours' else bio_fn
        ka, kb = key_ids(len(i), same_key)
        c1, c2 = keyed_codes(mk, i, ka), keyed_codes(mk, j, kb)
    return 1 - (c1 != c2).float().mean(dim=1).numpy()

unl_rows = []
for method, keys in [('Fixed-threshold', 'no key')] + [(m, k) for m in ('BioHashing', 'Ours')
                                                        for k in ('different keys', 'same key (control)')]:
    same = keys != 'different keys'
    s_nm, s_nm2 = pair_similarity(method, nonmated, same), pair_similarity(method, nonmated_2, same)
    for mname, mated in [('different photos', mated_diff), ('same photo', mated_same)]:
        s_m = pair_similarity(method, mated, same)
        unl_rows.append({'method': method, 'keys': keys, 'mated pairs': mname, 'D_sys': d_sys(s_m, s_nm),
                         'noise floor': d_sys(s_nm2, s_nm), 'mean sim mated': s_m.mean(),
                         'mean sim non-mated': s_nm.mean()})

# MLP-Hash and PolyProtect
def pool_sims(make_fn, pairs, same_key, rng, dim, real_valued):
    i, j = pairs
    ka = rng.randint(100, size=len(i))
    kb = ka.copy() if same_key else (ka + rng.randint(1, 100, size=len(i))) % 100
    c1, c2 = torch.empty(len(i), dim), torch.empty(len(j), dim)
    for k in range(100):
        s1, s2 = np.where(ka == k)[0], np.where(kb == k)[0]
        if len(s1) == 0 and len(s2) == 0: continue
        fn = make_fn(int(KEY_POOL[k]))
        enc = (lambda X: encode_unit(fn, X).float()) if real_valued else \
              (lambda X: torch.cat([fn(X[t:t+8192]).float().cpu() for t in range(0, len(X), 8192)]))
        if len(s1): c1[s1] = enc(E[i[s1]])
        if len(s2): c2[s2] = enc(E[j[s2]])
    if real_valued:
        return ((c1 * c2).sum(dim=1).numpy() + 1) / 2
    return 1 - (c1 != c2).float().mean(dim=1).numpy()

for method, mk, dim, rv in [('MLP-Hash official (512)', lambda k: official_mlphash(k, LENGTH_512), 512, False),
                            ('PolyProtect official (overlap 2)', lambda k: pp_official(k, OVERLAP), PP_DIM, True)]:
    for keys, same, seed in [('different keys', False, 2101), ('same key (control)', True, 2102)]:
        rng = np.random.RandomState(seed)
        s_m, s_nm = pool_sims(mk, mated_diff, same, rng, dim, rv), pool_sims(mk, nonmated, same, rng, dim, rv)
        unl_rows.append({'method': method, 'keys': keys, 'mated pairs': 'different photos',
                         'D_sys': d_sys(s_m, s_nm), 'mean sim mated': s_m.mean(), 'mean sim non-mated': s_nm.mean()})
df_unl = pd.DataFrame(unl_rows)
print(df_unl.round(4).to_string(index=False))
df_unl.to_csv(f'{OUT}/unlinkability.csv', index=False)


# %% [9.1] Revocability: ten keys per method
# EER on the accuracy pairs (10k + 1M) under each key; cross-key similarity and
# Pearson r between templates of the SAME images under two keys (45 key pairs).
REV_KEYS = np.random.RandomState(777).randint(1, 2**31 - 1, 10)
gi_arr = np.array(genuine_idx1)

def revocability_binary(name, make_fn):
    eers, temps = [], []
    for key in REV_KEYS:
        C = encode_in_chunks(make_fn(int(key))).bool()
        row, _ = far_frr_report(pair_scores(C))
        eers.append(row['EER %']); temps.append(C[gi_arr].float())
    sims, corrs, ones = [], [], []
    for a in range(10):
        ones.append(temps[a].mean().item())
        for b in range(a + 1, 10):
            sims.append((temps[a] == temps[b]).float().mean().item())
            corrs.append(np.corrcoef(temps[a].numpy().ravel(), temps[b].numpy().ravel())[0, 1])
    p1 = np.mean(ones)
    return {'method': name, 'mean EER %': np.mean(eers), 'std EER %': np.std(eers),   # ddof = 0
            'per-key EER %': ';'.join(f'{x:.2f}' for x in eers), 'cross-key sim': np.mean(sims),
            'cross-key r': np.mean(corrs), 'sim expected if unrelated': p1**2 + (1 - p1)**2}

rev_rows = [revocability_binary('Ours (128)', ours_fn),
            revocability_binary('BioHashing (128)', bio_fn),
            revocability_binary('MLP-Hash official (512)', lambda k: official_mlphash(k, LENGTH_512))]

eers, temps = [], []                                 # PolyProtect: cosine, real-valued
for key in REV_KEYS:
    P = encode_unit(pp_official(int(key), OVERLAP), E)
    eers.append(eer_from_scores(cos_pair_scores(P), is_same) * 100); temps.append(P[gi_arr].float())
cs, co, cr = [], [], []
for a in range(10):
    for b in range(a + 1, 10):
        cs.append(F.cosine_similarity(temps[a], temps[b]).mean().item())
        co.append(F.cosine_similarity(temps[a], temps[b].roll(1, dims=0)).mean().item())
        cr.append(np.corrcoef(temps[a].numpy().ravel(), temps[b].numpy().ravel())[0, 1])
rev_rows.append({'method': 'PolyProtect official (overlap 2)', 'mean EER %': np.mean(eers), 'std EER %': np.std(eers),
                 'per-key EER %': ';'.join(f'{x:.2f}' for x in eers), 'cross-key cos (same image)': np.mean(cs),
                 'cross-key cos (different images)': np.mean(co), 'cross-key r': np.mean(cr)})
df_rev = pd.DataFrame(rev_rows)
print(df_rev.round(4).to_string(index=False))
df_rev.to_csv(f'{OUT}/revocability_all.csv', index=False)


# %% [10.1] Security of the 512-bit template, 4 stacked blocks
# A one wrong key, B ten guesses, C optimization (wrong key), D revocability.
N_BLOCKS = 4
NB = BITS * N_BLOCKS
SEC_DIR = f'{OUT}/sec_stacked/B{N_BLOCKS}'; os.makedirs(SEC_DIR, exist_ok=True)
for p in model.parameters():
    p.requires_grad_(False)                          # the attacker optimizes inputs only

@torch.no_grad()
def enc_st(e, R):
    return model(e.to(device), R)[1].float()

R_user = stacked_R(VAL_KEY, N_BLOCKS)
e1g_d = torch.from_numpy(e1_test[gm]).float().to(device)
T_stored = torch.cat([enc_st(e1g_d[k:k+4096], R_user) for k in range(0, len(e1g_d), 4096)])

def sar_t(c1, c2):
    return {'Type-I SAR %': (c1 >= tau).float().mean().item() * 100, 'Type-II SAR %': (c2 >= tau).float().mean().item() * 100,
            'mean cos I': c1.mean().item(), 'mean cos II': c2.mean().item()}

def train_inv_otf(enc_fn, X, epochs, seed, nbits):
    """Inverter trained on templates computed on the fly (enc_fn(e) -> +-1)."""
    torch.manual_seed(seed)
    atk = Attacker(bits=nbits).to(device)
    opt = torch.optim.Adam(atk.parameters(), lr=1e-3)
    for epoch in range(epochs):
        atk.train()
        for idx in torch.randperm(len(X)).split(512):
            e = X[idx].to(device)
            loss = (1 - F.cosine_similarity(atk(enc_fn(e)), e)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return atk.eval()

@torch.no_grad()
def invert(atk, T):
    r = torch.cat([atk(T[k:k+4096]) for k in range(0, len(T), 4096)])
    return F.cosine_similarity(r, e1g_d).cpu(), F.cosine_similarity(r, e2g).cpu()

def run_part(d, name, fn):
    f = f'{d}/{name}.json'
    if os.path.exists(f):
        return json.load(open(f))
    t0 = time.time(); res = fn(); res['minutes'] = (time.time() - t0) / 60
    json.dump(res, open(f, 'w')); print(f"{name}: {res}"); return res

def st_a():
    R_w = stacked_R(WRONG_KEY, N_BLOCKS)
    return {'attack': 'learning-based, one wrong key',
            **sar_t(*invert(train_inv_otf(lambda e: enc_st(e, R_w), embedding_train_t, 50, 0, NB), T_stored))}

def st_b():
    b1 = torch.full((len(e1g_d),), -1.0); b2 = b1.clone()
    for g, key in enumerate(GUESS_KEYS):
        f = f'{SEC_DIR}/B_guess{g}.npz'
        if os.path.exists(f):
            d = np.load(f); c1, c2 = torch.from_numpy(d['c1']), torch.from_numpy(d['c2'])
        else:
            R_g = stacked_R(key, N_BLOCKS)
            c1, c2 = invert(train_inv_otf(lambda e: enc_st(e, R_g), embedding_train_t[:1_000_000], 10, g, NB), T_stored)
            np.savez(f, c1=c1.numpy(), c2=c2.numpy())
        b1, b2 = torch.maximum(b1, c1), torch.maximum(b2, c2)
    return {'attack': 'learning-based, 10 guessed keys (any)', **sar_t(b1, b2)}

def st_c():
    n, R_w = 500, stacked_R(WRONG_KEY, N_BLOCKS)
    torch.manual_seed(0)
    b1 = torch.full((n,), -1.0, device=device); b2 = b1.clone()
    for g in range(10):
        x = F.normalize(torch.randn(n, 512, device=device) * sd + mu, dim=1).requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.01)
        for step in range(1000):
            v, _ = model(F.normalize(x, dim=1), R_w)
            loss = F.mse_loss(v, T_stored[:n]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            xf = F.normalize(x, dim=1)
            b1 = torch.maximum(b1, F.cosine_similarity(xf, e1g_d[:n])); b2 = torch.maximum(b2, F.cosine_similarity(xf, e2g[:n]))
    return {'attack': 'optimization-based, wrong key (500 templates, any of 10)', **sar_t(b1.cpu(), b2.cpu())}

def st_d():
    r = revocability_binary(f'Ours ({NB})', lambda k: (lambda e, R=stacked_R(k, N_BLOCKS): model(e, R)[1] > 0))
    return {'attack': 'revocability (10 keys)', **{k: float(v) if isinstance(v, (float, np.floating)) else v
                                                   for k, v in r.items() if k != 'method'}}

df = pd.DataFrame([run_part(SEC_DIR, 'A_wrongkey', st_a), run_part(SEC_DIR, 'B_tenguess', st_b),
                   run_part(SEC_DIR, 'C_optim', st_c), run_part(SEC_DIR, 'D_revocability', st_d)]).assign(bits=NB, tau=tau)
print(df.round(4).to_string())
df.to_csv(f'{OUT}/security_stacked_512.csv', index=False)
for p in model.parameters():
    p.requires_grad_(True)


# %% [10.2] BioHashing at 512 bits, every protocol
BIO_DIR = f'{OUT}/bio512'; os.makedirs(BIO_DIR, exist_ok=True)
_Q = {}
def Q_of(key):
    if key not in _Q:
        _Q[key] = make_biohash_matrix(int(key), 512, 512)
    return _Q[key]
@torch.no_grad()
def enc_b512(e, key):
    return torch.where(e.to(device) @ Q_of(key) >= 0, 1.0, -1.0)
T_bio = enc_b512(e1g_d, VAL_KEY)

def b_a():
    C = torch.cat([enc_b512(E[k:k+8192], VAL_KEY).cpu() > 0 for k in range(0, len(E), 8192)])
    acc, _ = far_frr_report(pair_scores(C))
    s_l = -(enc_b512(e1_lfw, VAL_KEY) != enc_b512(e2_lfw, VAL_KEY)).float().mean(1).cpu().numpy()
    return {'part': 'accuracy', **acc, **{f'LFW {k}': v for k, v in compute_metrics(s_l, lfw_same).items()}}

def b_b():
    out = {'part': 'unlinkability'}
    for label, same, seed in [('different keys', False, 2101), ('same key', True, 2102)]:
        rng = np.random.RandomState(seed)
        s = [pool_sims(lambda k: (lambda e, k=k: enc_b512(e, k) > 0), p, same, rng, 512, False)
             for p in (mated_diff, nonmated)]
        out[f'D_sys {label}'] = d_sys(*s)
    _Q.clear()
    return out

def b_c():
    return {'part': 'learning-based, one wrong token',
            **sar_t(*invert(train_inv_otf(lambda e: enc_b512(e, WRONG_KEY), embedding_train_t, 50, 0, 512), T_bio))}

def b_d():
    b1 = torch.full((len(e1g_d),), -1.0); b2 = b1.clone()
    for g, key in enumerate(GUESS_KEYS):
        f = f'{BIO_DIR}/D_guess{g}.npz'
        if os.path.exists(f):
            d = np.load(f); c1, c2 = torch.from_numpy(d['c1']), torch.from_numpy(d['c2'])
        else:
            c1, c2 = invert(train_inv_otf(lambda e, k=key: enc_b512(e, k), embedding_train_t[:1_000_000], 10, g, 512), T_bio)
            np.savez(f, c1=c1.numpy(), c2=c2.numpy())
        b1, b2 = torch.maximum(b1, c1), torch.maximum(b2, c2)
    return {'part': 'learning-based, 10 guessed tokens (any)', **sar_t(b1, b2)}

def b_e():
    n, Q = 500, Q_of(WRONG_KEY)
    torch.manual_seed(0)
    b1 = torch.full((n,), -1.0, device=device); b2 = b1.clone()
    for g in range(10):
        x = F.normalize(torch.randn(n, 512, device=device) * sd + mu, dim=1).requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.01)
        for step in range(1000):
            proj = F.normalize(x, dim=1) @ Q
            loss = F.mse_loss(proj, T_bio[:n] * proj.abs().mean().detach()); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            xf = F.normalize(x, dim=1)
            b1 = torch.maximum(b1, F.cosine_similarity(xf, e1g_d[:n])); b2 = torch.maximum(b2, F.cosine_similarity(xf, e2g[:n]))
    return {'part': 'optimization-based, wrong token (500 templates, any of 10)', **sar_t(b1.cpu(), b2.cpu())}

def b_f():
    r = revocability_binary('BioHashing (512)', lambda k: (lambda e, k=k: enc_b512(e, k) > 0))
    return {'part': 'revocability (10 keys)', **{k: float(v) if isinstance(v, (float, np.floating)) else v
                                                 for k, v in r.items() if k != 'method'}}

df = pd.DataFrame([run_part(BIO_DIR, n_, f_) for n_, f_ in
                   [('A_accuracy', b_a), ('B_unlinkability', b_b), ('C_wrongkey', b_c),
                    ('D_tenguess', b_d), ('E_optim', b_e), ('F_revocability', b_f)]]).assign(method='BioHashing', bits=512, tau=tau)
print(df.round(4).T.to_string())
df.to_csv(f'{OUT}/biohash512_all.csv', index=False)


# %% [11.1] Figures: DET curves, unlinkability histograms, per-bit reliability
PLOT_DIR = f'{OUT}/plots'; os.makedirs(PLOT_DIR, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42})
STYLE = {   # colour + line style, readable in greyscale
    'ArcFace (unprotected)':         dict(color='#1f1f1f', ls=(0, (1, 1)), lw=2),
    'Fixed-threshold (unprotected)': dict(color='#8a8a8a', ls=(0, (1, 3)), lw=2),
    'UniFaceHash (128 bits)':        dict(color='#2a78d6', ls='-', lw=2.5),
    'BioHashing (128 bits)':         dict(color='#eb6834', ls=(0, (6, 2)), lw=2),
    'MLP-Hash (512 bits)':           dict(color='#269a56', ls=(0, (5, 2, 1, 2)), lw=2),
    'PolyProtect (170-d)':           dict(color='#c9a800', ls=(0, (5, 2, 1, 2, 1, 2)), lw=2),
}
def save(fig, name):
    fig.savefig(f'{PLOT_DIR}/{name}.pdf', bbox_inches='tight')
    fig.savefig(f'{PLOT_DIR}/{name}.png', dpi=300, bbox_inches='tight')
    plt.show()

@torch.no_grad()
def codes_of(fn, chunk=8192):
    return torch.cat([fn(E[k:k+chunk].to(device)).bool().cpu() for k in range(0, len(E), chunk)])

# Fig. DET (10k genuine + 1M impostor test pairs)
model.eval()
pp2 = pp_official(VAL_KEY, OVERLAP)
scores = {
    'ArcFace (unprotected)':         pair_scores(None),
    'Fixed-threshold (unprotected)': pair_scores(codes_of(lambda e: e >= 0)),
    'UniFaceHash (128 bits)':        pair_scores(codes_of(lambda e: model(e, R_val)[1] > 0)),
    'BioHashing (128 bits)':         pair_scores(codes_of(lambda e: (e @ Q_bio) >= 0)),
    'MLP-Hash (512 bits)':           pair_scores(codes_of(lambda e: mlph512(e) > 0)),
    'PolyProtect (170-d)':           cos_pair_scores(torch.cat([pp2(E[k:k+8192]).cpu() for k in range(0, len(E), 8192)])),
}
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for name, s in scores.items():
    far, tar, _ = roc_curve(is_same, s)
    frr = 1 - tar
    far_u, first = np.unique(far[::-1], return_index=True)          # resample on a log FAR grid
    grid = np.logspace(-4, 0, 400)
    frr_g = np.interp(grid, far_u, frr[::-1][first])
    ok = frr_g > 0
    ax.plot(grid[ok] * 100, frr_g[ok] * 100, label=name, **STYLE[name])
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1e-2, 100); ax.set_ylim(1, 100)
ax.set_xlabel('FAR (%)'); ax.set_ylabel('FRR (%)')
ax.grid(which='major', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, loc='upper right')
fig.tight_layout(); save(fig, 'det_all')

# Fig. unlinkability (different keys)
unl = {}
unl['Fixed-threshold (unprotected)'] = (pair_similarity('Fixed-threshold', mated_diff, False),
                                        pair_similarity('Fixed-threshold', nonmated, False))
unl['UniFaceHash (128 bits)'] = (pair_similarity('Ours', mated_diff, False), pair_similarity('Ours', nonmated, False))
unl['BioHashing (128 bits)'] = (pair_similarity('BioHashing', mated_diff, False), pair_similarity('BioHashing', nonmated, False))
rng = np.random.RandomState(2101)
unl['MLP-Hash (512 bits)'] = (pool_sims(lambda k: official_mlphash(k, LENGTH_512), mated_diff, False, rng, 512, False),
                              pool_sims(lambda k: official_mlphash(k, LENGTH_512), nonmated, False, rng, 512, False))
rng = np.random.RandomState(2101)
unl['PolyProtect (170-d)'] = (pool_sims(lambda k: pp_official(k, OVERLAP), mated_diff, False, rng, PP_DIM, True),
                              pool_sims(lambda k: pp_official(k, OVERLAP), nonmated, False, rng, PP_DIM, True))
BIN_EDGES = {   # aligned to the 1/n_bits grid of Hamming similarity (no artificial spikes)
    'Fixed-threshold (unprotected)': (np.arange(0, 514, 8) - 0.5) / 512,
    'UniFaceHash (128 bits)': (np.arange(0, 130, 2) - 0.5) / 128,
    'BioHashing (128 bits)': (np.arange(0, 130, 2) - 0.5) / 128,
    'MLP-Hash (512 bits)': (np.arange(0, 514, 8) - 0.5) / 512,
    'PolyProtect (170-d)': np.linspace(0, 1, 101),
}
fig, axes = plt.subplots(3, 2, figsize=(3.5, 4.6))
for ax, (name, (s_m, s_nm)) in zip(axes.flat, unl.items()):
    print(f"  {name:31s} D_sys {d_sys(s_m, s_nm):.4f}")
    ax.hist(s_nm, bins=BIN_EDGES[name], density=True, color='#9a9a9a', alpha=0.55, label='Non-mated')
    ax.hist(s_m, bins=BIN_EDGES[name], density=True, histtype='step', lw=1.3, color=STYLE[name]['color'], label='Mated')
    ax.set_title(name, loc='left', fontsize=7.5)
    lo = min(np.percentile(s_m, 0.1), np.percentile(s_nm, 0.1)); hi = max(np.percentile(s_m, 99.9), np.percentile(s_nm, 99.9))
    ax.set_xlim(max(0, lo - 0.02), min(1, hi + 0.02))
    ax.set_xlabel('Linkage score'); ax.set_yticks([])
    ax.spines[['top', 'right', 'left']].set_visible(False)
axes.flat[0].legend(frameon=False, loc='upper right')
axes.flat[-1].axis('off')
axes.flat[-1].text(0.0, 0.5, "Keyed methods: the two\ntemplates of each pair\nuse different keys.\n\nLinkage score: Hamming\n"
                   "similarity, or (cosine + 1) / 2\nfor PolyProtect.", va='center', fontsize=7, color='#444444')
fig.tight_layout(); save(fig, 'unlinkability_all')

# Fig. per-bit reliability (validation pairs; binary schemes only)
series = [('UniFaceHash (128 bits)', gen_ours, imp_ours), ('BioHashing (128 bits)', gen_bio, imp_bio),
          ('MLP-Hash (512 bits)', gen_mlp, imp_mlp)]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for ax, idx, ref, ref_label, xlabel in [
        (axes[0], 1, theta_gen, r'Random-projection limit $\theta/\pi$', 'Genuine disagreement rate per bit (lower is better)'),
        (axes[1], 2, 0.5, 'Ideal (0.5)', 'Impostor disagreement rate per bit (ideal 0.5)')]:
    vals = np.concatenate([s[idx] for s in series])
    bins = np.linspace(vals.min() - 0.005, vals.max() + 0.005, 60)
    for s in series:
        ax.hist(s[idx], bins=bins, weights=np.full(len(s[idx]), 100 / len(s[idx])), histtype='step',
                color=STYLE[s[0]]['color'], ls=STYLE[s[0]]['ls'], lw=1.4, label=s[0])
    ax.axvline(ref, color='#444444', ls=':', lw=1, label=ref_label)
    ax.set_xlabel(xlabel); ax.set_ylabel('Bits (%)')
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].legend(frameon=False, loc='upper right'); axes[1].legend(frameon=False, loc='upper left')
fig.tight_layout(); save(fig, 'per_bit_reliability')
print(f"Figures saved in {PLOT_DIR}")
