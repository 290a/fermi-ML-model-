import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CSV_PATH = "hts_ramp_dataset.csv"
CHECKPOINT_PATH = "surrogate_A_mlp.pt"

FEATURES = ["T0_K", "I_A", "voltage_V", "T_surface_K"]
TARGET = "Istar_A"


class MLP(nn.Module):
    def __init__(self, n_in, hidden=(128, 128, 64, 64)):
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


# ----------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)

# ----------------------------------------------------------------------
# 2. Fixed ramp-level split (kept deterministic so val/test are stable
#    across rounds -- only the *training subset each round* is random)
# ----------------------------------------------------------------------
SPLIT_SEED = 42
TEST_FRAC = 0.20
VAL_FRAC = 0.10  # carved out of the train ramps, held fixed across all rounds

ramp_ids = df["ramp_id"].unique()
rng_split = np.random.default_rng(SPLIT_SEED)
rng_split.shuffle(ramp_ids)

n_test = max(1, int(len(ramp_ids) * TEST_FRAC))
test_ramps = set(ramp_ids[:n_test])
remaining = ramp_ids[n_test:]

n_val = max(1, int(len(remaining) * VAL_FRAC))
val_ramps = set(remaining[:n_val])
train_ramps = set(remaining[n_val:])  # this is the pool we'll randomly sample FROM each round

train_mask = df["ramp_id"].isin(train_ramps)
val_mask = df["ramp_id"].isin(val_ramps)
test_mask = df["ramp_id"].isin(test_ramps)

print(f"Total ramps: {len(ramp_ids)}  ->  train pool: {len(train_ramps)}, "
      f"val: {len(val_ramps)}, test: {len(test_ramps)}")

Xtr_pool = df.loc[train_mask, FEATURES].to_numpy(dtype=np.float64)
ytr_pool = np.log(df.loc[train_mask, TARGET].to_numpy(dtype=np.float64))

Xva = df.loc[val_mask, FEATURES].to_numpy(dtype=np.float64)
yva = np.log(df.loc[val_mask, TARGET].to_numpy(dtype=np.float64))

Xte = df.loc[test_mask, FEATURES].to_numpy(dtype=np.float64)
yte = np.log(df.loc[test_mask, TARGET].to_numpy(dtype=np.float64))

# ----------------------------------------------------------------------
# 3. Normalization -- computed ONCE from the full train pool, reused
#    every round and saved in the checkpoint so it never shifts under you
# ----------------------------------------------------------------------
mu = Xtr_pool.mean(axis=0)
sig = Xtr_pool.std(axis=0) + 1e-12

def normalize(X):
    return ((X - mu) / sig).astype(np.float32)

Xva_n = torch.from_numpy(normalize(Xva)).to(device)
yva_t = torch.from_numpy(yva.astype(np.float32)).to(device)
Xte_n = torch.from_numpy(normalize(Xte)).to(device)
yte_t = torch.from_numpy(yte.astype(np.float32)).to(device)

# ----------------------------------------------------------------------
# 4. Model + optimizer -- resume from checkpoint if present, else fresh
# ----------------------------------------------------------------------
model = MLP(len(FEATURES), hidden=(128, 128, 64, 64)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
loss_fn = nn.SmoothL1Loss()

start_round = 0
best_val = float('inf')
best_state = None

if os.path.exists(CHECKPOINT_PATH):
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if "optimizer_state" in ckpt:
        opt.load_state_dict(ckpt["optimizer_state"])
    best_val = ckpt.get("best_val", float('inf'))
    start_round = ckpt.get("round", 0)
    # sanity check: make sure this checkpoint used the same normalization
    assert np.allclose(mu, ckpt["mu"]) and np.allclose(sig, ckpt["sig"]), \
        "Checkpoint normalization stats don't match this data/split -- delete the checkpoint to start fresh."
    print(f"Resumed from checkpoint at round {start_round}, best_val={best_val:.5f}")
else:
    print("No checkpoint found -- starting fresh.")

best_state = {k: v.clone() for k, v in model.state_dict().items()}

# ----------------------------------------------------------------------
# 5. Round-based training: each round samples a random subset of the
#    training pool, trains on it for a few local epochs, then checks
#    val loss. Stop once val loss plateaus (no improvement for `patience`
#    rounds in a row).
# ----------------------------------------------------------------------
SUBSET_FRAC = 0.25       # fraction of the train pool sampled each round
LOCAL_EPOCHS = 5         # epochs of training on that subset per round
BATCH_SIZE = 256
PATIENCE = 15            # rounds without val improvement before decaying LR / stopping
MAX_ROUNDS = 500
LR_DECAY_FACTOR = 0.5    # multiply LR by this when patience is hit
MIN_LR = 1e-5            # stop for real once LR would drop below this
lr_decays_done = 0

n_pool = len(Xtr_pool)
patience_ctr = 0
t0 = time.perf_counter()

for round_idx in range(start_round, start_round + MAX_ROUNDS):
    # --- random subset for this round (no fixed seed -> genuinely varies) ---
    subset_size = int(n_pool * SUBSET_FRAC)
    subset_idx = np.random.choice(n_pool, size=subset_size, replace=False)

    Xsub = torch.from_numpy(normalize(Xtr_pool[subset_idx])).to(device)
    ysub = torch.from_numpy(ytr_pool[subset_idx].astype(np.float32)).to(device)

    model.train()
    for local_epoch in range(LOCAL_EPOCHS):
        idx = torch.randperm(len(Xsub), device=device)
        for i in range(0, len(idx), BATCH_SIZE):
            sel = idx[i:i + BATCH_SIZE]
            loss = loss_fn(model(Xsub[sel]), ysub[sel])
            opt.zero_grad()
            loss.backward()
            opt.step()

    # --- evaluate on the FIXED validation set (not the random subset) ---
    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(Xva_n), yva_t).item()

    improved = val_loss < best_val - 1e-6
    if improved:
        best_val = val_loss
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        patience_ctr = 0
    else:
        patience_ctr += 1

    if round_idx % 5 == 0 or improved:
        flag = " *" if improved else ""
        print(f"  round {round_idx:4d}  subset_n={subset_size:6d}  "
              f"val loss = {val_loss:.5f}{flag}  (no improve x{patience_ctr})")

    # --- save checkpoint every round so you can stop/resume anytime ---
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": opt.state_dict(),
        "best_state": best_state,
        "best_val": best_val,
        "round": round_idx + 1,
        "mu": mu,
        "sig": sig,
        "features": FEATURES,
        "target": TARGET,
        "train_ramp_idx": list(train_ramps),
        "val_ramp_idx": list(val_ramps),
        "test_ramp_idx": list(test_ramps),
    }, CHECKPOINT_PATH)

    if patience_ctr >= PATIENCE:
        current_lr = opt.param_groups[0]["lr"]
        new_lr = current_lr * LR_DECAY_FACTOR
        if new_lr < MIN_LR:
            print(f"\nVal loss plateaued and LR is already at the floor ({current_lr:.2e}) -- stopping at round {round_idx}.")
            break
        for g in opt.param_groups:
            g["lr"] = new_lr
        lr_decays_done += 1
        patience_ctr = 0
        print(f"  -- plateaued for {PATIENCE} rounds: decaying LR {current_lr:.2e} -> {new_lr:.2e} "
              f"(decay #{lr_decays_done}) and continuing --")

train_time = time.perf_counter() - t0

# ----------------------------------------------------------------------
# 6. Restore best weights and evaluate on the held-out TEST ramps
# ----------------------------------------------------------------------
model.load_state_dict(best_state)

with torch.no_grad():
    pred_log = model(Xte_n).cpu().numpy()
pred = np.exp(pred_log)
true = np.exp(yte)

err = pred - true
rel = err / true

print(f"\nFinal evaluation on held-out test ramps:")
print(f"  total training time this session : {train_time:.1f} s")
print(f"  best val loss                     : {best_val:.5f}")
print(f"  MAE                               : {np.abs(err).mean():.2f} A")
print(f"  median |rel|                      : {np.median(np.abs(rel)) * 100:.2f}%")
print(f"  95th |rel|                        : {np.percentile(np.abs(rel), 95) * 100:.2f}%")
print(f"  worst |rel|                       : {np.abs(rel).max() * 100:.2f}%")

# save the best-weights version as the final checkpoint too
torch.save({
    "model_state": best_state,
    "optimizer_state": opt.state_dict(),
    "best_state": best_state,
    "best_val": best_val,
    "round": round_idx + 1,
    "mu": mu,
    "sig": sig,
    "features": FEATURES,
    "target": TARGET,
    "train_ramp_idx": list(train_ramps),
    "val_ramp_idx": list(val_ramps),
    "test_ramp_idx": list(test_ramps),
}, CHECKPOINT_PATH)
print(f"\nSaved checkpoint to {CHECKPOINT_PATH}")