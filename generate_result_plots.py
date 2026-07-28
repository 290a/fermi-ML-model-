import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CSV_PATH = "hts_dataset.csv"
CHECKPOINT_PATH = "surrogate_A_mlp.pt"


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
# 1. Load model + data, reproduce the test set
# ----------------------------------------------------------------------
ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
FEATURES = ckpt["features"]
TARGET = ckpt["target"]
mu, sig = ckpt["mu"], ckpt["sig"]
test_ramps = set(ckpt["test_ramp_idx"])

model = MLP(len(FEATURES), hidden=(128, 128, 64, 64)).to(device)
model.load_state_dict(ckpt.get("best_state", ckpt["model_state"]))
model.eval()

df = pd.read_csv(CSV_PATH)
test_df = df[df["ramp_id"].isin(test_ramps)].copy()

Xte = test_df[FEATURES].to_numpy(dtype=np.float64)
Xte_n = torch.from_numpy(((Xte - mu) / sig).astype(np.float32)).to(device)

with torch.no_grad():
    pred_log = model(Xte_n).cpu().numpy()

test_df["pred_Istar_A"] = np.exp(pred_log)
test_df["true_Istar_A"] = test_df[TARGET]
test_df["residual_A"] = test_df["pred_Istar_A"] - test_df["true_Istar_A"]
test_df["rel_err_pct"] = np.abs(test_df["residual_A"]) / test_df["true_Istar_A"] * 100

# ----------------------------------------------------------------------
# 2. Category bins -- DEFAULT: quartiles of true Istar_A
#    (change `group_col`/`group_labels` below to bin by something else,
#    e.g. test_df["runaway"] or pd.cut(test_df["T0_K"], ...))
# ----------------------------------------------------------------------
test_df["Istar_bin"] = pd.qcut(test_df["true_Istar_A"], 4,
                                labels=["Low I*", "Mid-low I*", "Mid-high I*", "High I*"])
group_col = "Istar_bin"
group_order = ["Low I*", "Mid-low I*", "Mid-high I*", "High I*"]

# ==========================================================================
# PLOT 1 -- Parity plot (predicted vs. true), analogous to the raw scatter
# ==========================================================================
fig, ax = plt.subplots(figsize=(7, 7))
for grp in group_order:
    sub = test_df[test_df[group_col] == grp]
    ax.scatter(sub["true_Istar_A"], sub["pred_Istar_A"], s=8, alpha=0.5, label=grp)

lims = [test_df["true_Istar_A"].min(), test_df["true_Istar_A"].max()]
ax.plot(lims, lims, "k--", linewidth=1, label="y = x")
ax.set_xlabel("True $I^*$ [A]")
ax.set_ylabel("Predicted $I^*$ [A]")
ax.set_title("Surrogate Model: Predicted vs. True Critical Current")
ax.legend()
fig.tight_layout()
fig.savefig("parity_plot.png", dpi=150)
plt.close(fig)

# ==========================================================================
# PLOT 2 -- Residuals vs. true I*, faceted by bin (like the RTD residual grid)
# ==========================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=False)
fig.suptitle("Surrogate Model Residuals vs. True $I^*$ (by bin)", fontsize=14)

for ax, grp in zip(axes.flat, group_order):
    sub = test_df[test_df[group_col] == grp]
    ax.scatter(sub["true_Istar_A"], sub["residual_A"], s=8, alpha=0.5)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title(f"{grp}  (n={len(sub)})")
    ax.set_xlabel("True $I^*$ [A]")
    ax.set_ylabel("Residual (pred - true) [A]")

fig.tight_layout()
fig.savefig("residuals_by_bin.png", dpi=150)
plt.close(fig)

# ==========================================================================
# PLOT 3 -- Grouped bar chart: mean error per bin (like the cooldown-rate bars)
# ==========================================================================
bar_stats = test_df.groupby(group_col, observed=True).agg(
    mean_abs_err_A=("residual_A", lambda x: np.abs(x).mean()),
    mean_rel_err_pct=("rel_err_pct", "mean"),
).reindex(group_order)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(bar_stats.index.astype(str), bar_stats["mean_abs_err_A"],
            color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
axes[0].set_ylabel("Mean |error| [A]")
axes[0].set_title("Mean Absolute Error by $I^*$ Bin")
axes[0].tick_params(axis="x", rotation=15)

axes[1].bar(bar_stats.index.astype(str), bar_stats["mean_rel_err_pct"],
            color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
axes[1].set_ylabel("Mean relative error [%]")
axes[1].set_title("Mean Relative Error by $I^*$ Bin")
axes[1].tick_params(axis="x", rotation=15)

fig.tight_layout()
fig.savefig("error_by_bin_bars.png", dpi=150)
plt.close(fig)

# ==========================================================================
# PLOT 4 -- Precision plot: mean +/- std of relative error per bin
#           (like the RTD mean+/-std error-bar plot)
# ==========================================================================
precision_stats = test_df.groupby(group_col, observed=True)["rel_err_pct"].agg(["mean", "std"]).reindex(group_order)

fig, ax = plt.subplots(figsize=(8, 6))
x_pos = np.arange(len(group_order))
ax.errorbar(x_pos, precision_stats["mean"], yerr=precision_stats["std"],
            fmt="o", capsize=5, markersize=8)
ax.set_xticks(x_pos)
ax.set_xticklabels(group_order)
ax.set_ylabel("Relative error [%]")
ax.set_title("Mean $\\pm$ Std of Relative Error by $I^*$ Bin")
fig.tight_layout()
fig.savefig("precision_plot.png", dpi=150)
plt.close(fig)

print("Saved: parity_plot.png, residuals_by_bin.png, error_by_bin_bars.png, precision_plot.png")
print("\nBin summary:")
print(bar_stats.round(3))
print()
print(precision_stats.round(3))
