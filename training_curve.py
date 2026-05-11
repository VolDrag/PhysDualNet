import csv
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ── config ────────────────────────────────────────────────────────────
LOG_FILE   = "training_log_dual_stream.csv"   # change if needed
OUTPUT_PNG = "fig4_training_curve.png"
# ──────────────────────────────────────────────────────────────────────

log_path = Path(LOG_FILE)
if not log_path.exists():
    # fallback: try generic name
    log_path = Path("training_log.csv")
if not log_path.exists():
    raise FileNotFoundError(
        f"Could not find {LOG_FILE} or training_log.csv in the current folder.\n"
        f"Run from the same directory as your training log."
    )

# ── read CSV ──────────────────────────────────────────────────────────
epochs, train_loss, val_loss = [], [], []
abs_rel, delta1, delta3 = [], [], []

with open(log_path, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        try:
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            val_loss.append(float(row["val_loss"]))
            if "abs_rel" in row:
                abs_rel.append(float(row["abs_rel"]))
            if "delta1" in row:
                delta1.append(float(row["delta1"]))
            if "delta3" in row:
                delta3.append(float(row["delta3"]))
        except (ValueError, KeyError):
            continue   # skip malformed rows

if len(epochs) == 0:
    raise RuntimeError("No valid rows found in the CSV. Check the file format.")

has_metrics = len(abs_rel) == len(epochs)

# ── plot ──────────────────────────────────────────────────────────────
nrows = 2 if has_metrics else 1
fig, axes = plt.subplots(nrows, 1, figsize=(10, 5 * nrows))
if nrows == 1:
    axes = [axes]

# --- Loss curve ---
ax = axes[0]
ax.plot(epochs, train_loss, color="#378ADD", linewidth=2, label="Train Loss")
ax.plot(epochs, val_loss,   color="#D85A30", linewidth=2,
        linestyle="--", label="Val Loss")

# mark epoch 11 unfreeze if present
if 11 in epochs:
    idx = epochs.index(11)
    ax.axvline(x=11, color="#1D9E75", linewidth=1.5, linestyle=":")
    ax.plot(11, val_loss[idx], "o", color="#1D9E75",
            markersize=9, zorder=5, label="Backbone unfrozen (epoch 11)")
    ax.annotate("Backbone\nunfrozen",
                xy=(11, val_loss[idx]),
                xytext=(15, val_loss[idx] + (max(val_loss) - min(val_loss)) * 0.12),
                fontsize=8, color="#1D9E75",
                arrowprops=dict(arrowstyle="->", color="#1D9E75", lw=1.2))

ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Loss (SILog scale)", fontsize=12)
ax.set_title("PhysDualNet — Training & Validation Loss", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(left=1)

# annotate best val loss
best_val = min(val_loss)
best_ep  = epochs[val_loss.index(best_val)]
ax.annotate(f"Best val: {best_val:.4f}\n(epoch {best_ep})",
            xy=(best_ep, best_val),
            xytext=(best_ep + max(1, len(epochs) // 10),
                    best_val + (max(val_loss) - min(val_loss)) * 0.08),
            fontsize=8, color="#D85A30",
            arrowprops=dict(arrowstyle="->", color="#D85A30", lw=1.0))

# --- Metrics curve (if available) ---
if has_metrics:
    ax2 = axes[1]
    ax2.plot(epochs, abs_rel, color="#9370DB", linewidth=2, label="AbsRel ↓")
    ax2_r = ax2.twinx()
    ax2_r.plot(epochs, delta1, color="#1D9E75", linewidth=2,
               linestyle="-.", label="δ₁ ↑")
    ax2_r.plot(epochs, delta3, color="#BA7517", linewidth=2,
               linestyle=":", label="δ₃ ↑")

    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("AbsRel (lower is better)", fontsize=11, color="#9370DB")
    ax2_r.set_ylabel("Threshold Accuracy (higher is better)", fontsize=11)
    ax2.set_title("PhysDualNet — Depth Metrics over Training", fontsize=13, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#9370DB")
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(left=1)

    # combined legend
    lines_left,  labels_left  = ax2.get_legend_handles_labels()
    lines_right, labels_right = ax2_r.get_legend_handles_labels()
    ax2.legend(lines_left + lines_right,
               labels_left + labels_right,
               fontsize=10, loc="upper right")

    # annotate final values
    ax2.annotate(f"Final AbsRel: {abs_rel[-1]:.3f}",
                 xy=(epochs[-1], abs_rel[-1]),
                 xytext=(epochs[-1] - len(epochs) // 5, abs_rel[-1] * 1.05),
                 fontsize=8, color="#9370DB")
    ax2_r.annotate(f"Final δ₃: {delta3[-1]*100:.1f}%",
                   xy=(epochs[-1], delta3[-1]),
                   xytext=(epochs[-1] - len(epochs) // 5, delta3[-1] * 0.97),
                   fontsize=8, color="#BA7517")

plt.tight_layout(pad=2.0)
plt.savefig(OUTPUT_PNG, dpi=200, bbox_inches="tight")
print(f"[OK] Saved → {OUTPUT_PNG}")
plt.show()

# ── print summary table ───────────────────────────────────────────────
print("\n── Training Summary ──────────────────────────────")
print(f"  Total epochs   : {len(epochs)}")
print(f"  Best val loss  : {min(val_loss):.6f}  (epoch {epochs[val_loss.index(min(val_loss))]})")
print(f"  Final train    : {train_loss[-1]:.6f}")
print(f"  Final val      : {val_loss[-1]:.6f}")
if has_metrics:
    print(f"  Final AbsRel   : {abs_rel[-1]:.4f}")
    print(f"  Final δ₁       : {delta1[-1]*100:.2f}%")
    print(f"  Final δ₃       : {delta3[-1]*100:.2f}%")
print("──────────────────────────────────────────────────")
