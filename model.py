import time

import numpy as np
import torch
import torch.nn as nn

# ------------------------------------------------------------------
# Dummy dataset generator (remove when real data is available)
# ------------------------------------------------------------------

N = 10000
rng = np.random.default_rng(42)

# Features: [Current (A), Voltage (V), Temperature (K)]
current = rng.uniform(100, 1000, N)
voltage = rng.uniform(0.0, 0.05, N)
temperature = rng.uniform(4.0, 40.0, N)

X = np.column_stack((current, voltage, temperature))

# Fake target (quench current)
quench_current = (
    1200
    - 6 * temperature
    - 400 * voltage
    + 0.2 * current
    + rng.normal(0, 10, N)
)

# Prevent any negative values before taking log
quench_current = np.clip(quench_current, 1.0, None)

y = np.log(quench_current)

# Train/test split
split = int(0.8 * N)

XAtr = X[:split]
yAtr = y[:split]

XAte = X[split:]
yAte = y[split:]


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    mu  = X.mean(axis=0)
    sig = X.std(axis=0) + 1e-12
    Xn  = ((X - mu) / sig).astype(np.float32)
    yn  = y.astype(np.float32)

    n = len(Xn)
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(val_frac * n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    Xtr = torch.from_numpy(Xn[tr_idx]).to(device)
    ytr = torch.from_numpy(yn[tr_idx]).to(device)
    Xva = torch.from_numpy(Xn[val_idx]).to(device)
    yva = torch.from_numpy(yn[val_idx]).to(device)

    model = MLP(Xn.shape[1], hidden).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.SmoothL1Loss()

    best_val, best_state = float('inf'), None
    t0 = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        idx = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(idx), batch_size):
            sel = idx[i:i+batch_size]
            loss = loss_fn(model(Xtr[sel]), ytr[sel])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose and (epoch % 50 == 0 or epoch == epochs-1):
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
print(f"  median |rel|: {np.median(np.abs(rel))*100:.2f}%")
print(f"  95th |rel|  : {np.percentile(np.abs(rel), 95)*100:.2f}%")
print(f"  worst |rel| : {np.abs(rel).max()*100:.2f}%")