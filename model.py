import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------
CSV_PATH = "hts_ramp_dataset.csv"  # expects this file in the working dir: /workspaces/fermi-ML-model-
df = pd.read_csv(CSV_PATH)

FEATURES = ["T0_K", "I_A", "voltage_V", "T_surface_K"]
TARGET = "Istar_A"

missing_cols = [c for c in FEATURES + [TARGET, "ramp_id"] if c not in df.columns]
if missing_cols:
    raise ValueError(f"CSV is missing expected columns: {missing_cols}")

# ----------------------------------------------------------------------
# 2. Ramp-aware train/val/test split (no ramp appears in more than one split)
# ----------------------------------------------------------------------
SEED = 42
TEST_FRAC = 0.20

ramp_ids = df["ramp_id"].unique()
rng = np.random.default_rng(SEED)
rng.shuffle(ramp_ids)

n_test = max(1, int(len(ramp_ids) * TEST_FRAC))
test_ramps = set(ramp_ids[:n_test])
train_ramps = set(ramp_ids[n_test:])

train_mask = df["ramp_id"].isin(train_ramps)
test_mask = df["ramp_id"].isin(test_ramps)

train_ramp_idx = df.loc[train_mask, "ramp_id"].to_numpy()
test_ramp_idx = df.loc[test_mask, "ramp_id"].to_numpy()

print(f"Total ramps: {len(ramp_ids)}  ->  train ramps: {len(train_ramps)}, test ramps: {len(test_ramps)}")
print(f"Total rows : {len(df)}  ->  train rows: {train_mask.sum()}, test rows: {test_mask.sum()}")

XAtr = df.loc[train_mask, FEATURES].to_numpy(dtype=np.float64)
XAte = df.loc[test_mask, FEATURES].to_numpy(dtype=np.float64)

# Model/surrogate work in log-space for the target (surrogate.predict does np.exp(pred))
yAtr = np.log(df.loc[train_mask, TARGET].to_numpy(dtype=np.float64))
yAte = np.log(df.loc[test_mask, TARGET].to_numpy(dtype=np.float64))

# ----------------------------------------------------------------------
# 3. Model + training utilities (as provided)
# ----------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, n_in, hidden=(64, 64, 64)):
        super().__init__()
        layers = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.SiLU()]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(X, y, hidden=(64, 64, 64), epochs=400, lr=1e-3,
              batch_size=256, val_frac=0.1, seed=42, verbose=True):
    torch.manual_seed(seed)
    mu = X.mean(axis=0)
    sig = X.std(axis=0) + 1e-12
    Xn = ((X - mu) / sig).astype(np.float32)
    yn = y.astype(np.float32)

    n = len(Xn)
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(val_frac * n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    Xtr = torch.from_numpy(Xn[tr_idx]).to(device)
    ytr = torch.from_numpy(yn[tr_idx]).to(device)
    Xva = torch.from_numpy(Xn[val_idx]).to(device)
    yva = torch.from_numpy(yn[val_idx]).to(device)

    model = MLP(Xn.shape[1], hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.SmoothL1Loss()

    best_val, best_state = float('inf'), None
    t0 = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        idx = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(idx), batch_size):
            sel = idx[i:i + batch_size]
            loss = loss_fn(model(Xtr[sel]), ytr[sel])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch:3d}  val loss = {val_loss:.5f}")

    model.load_state_dict(best_state)
    return model, mu, sig, time.perf_counter() - t0


class MLPLogSurrogate:
    def __init__(self, model, mu, sig):
        self.model, self.mu, self.sig = model, mu, sig

    def predict(self, X):
        Xn = ((np.asarray(X) - self.mu) / self.sig).astype(np.float32)
        with torch.no_grad():
            pred = self.model(torch.from_numpy(Xn).to(device)).cpu().numpy()
        return np.exp(pred)


# ----------------------------------------------------------------------
# 4. Train
# ----------------------------------------------------------------------
required_names = ["XAtr", "yAtr", "XAte", "yAte"]
missing = [name for name in required_names if name not in globals()]
if missing:
    raise NameError(
        f"Missing required variables: {', '.join(missing)}. Define them before running the training section."
    )

print("Training Surrogate A (MLP)...")

model_A, mu_A, sig_A, t_train_A_mlp = train_mlp(
    XAtr,
    yAtr,
    hidden=(128, 128, 64, 64),
    epochs=600,
    lr=1e-3,
    batch_size=512
)

surr_A_mlp = MLPLogSurrogate(model_A, mu_A, sig_A)

pred = surr_A_mlp.predict(XAte)
true = np.exp(yAte)

err = pred - true
rel = err / true

print(f"\nSurrogate A (MLP, T0+eta -> I*):")
print(f"  train time  : {t_train_A_mlp:.1f} s")
print(f"  MAE         : {np.abs(err).mean():.2f} A")
print(f"  median |rel|: {np.median(np.abs(rel)) * 100:.2f}%")
print(f"  95th |rel|  : {np.percentile(np.abs(rel), 95) * 100:.2f}%")
print(f"  worst |rel| : {np.abs(rel).max() * 100:.2f}%")

# Save model + normalization stats + split indices for reuse
torch.save({
    "state_dict": model_A.state_dict(),
    "mu": mu_A,
    "sig": sig_A,
    "features": FEATURES,
    "target": TARGET,
    "train_ramp_idx": train_ramp_idx,
    "test_ramp_idx": test_ramp_idx,
}, "surrogate_A_mlp.pt")
print("\nSaved model to surrogate_A_mlp.pt")