"""Generate comparison montages for DCGAN reproduction report."""
import matplotlib.pyplot as plt
import os

out_dir = "images"
os.makedirs(out_dir, exist_ok=True)

# ============================================================
# Figure 1: Failed run (D/G ratio 2:1, D acc=100%, G diverges)
# ============================================================
src_failed = r"C:\Users\Administrator\Desktop"
epochs_failed = [0, 100, 300, 600, 1150]

fig, axs = plt.subplots(1, len(epochs_failed), figsize=(13, 3))
fig.suptitle(
    "Failed Run: D/G update ratio 2:1  |  D loss=0.0001  |  D acc=100%  |  G loss=4.6~6.1",
    fontsize=10, fontweight="bold")
for i, ep in enumerate(epochs_failed):
    img = plt.imread(os.path.join(src_failed, f"mnist_{ep}.png"))
    axs[i].imshow(img)
    axs[i].set_title(f"Epoch {ep}")
    axs[i].axis("off")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "failed_run_progression.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: images/failed_run_progression.png")

# =============================================================
# Figure 2: Successful run (D/G ratio 1:1, healthy convergence)
# =============================================================
src_success = "Keras-GAN/images"
epochs_success = [0, 100, 300, 600, 900, 1150]

fig, axs = plt.subplots(1, len(epochs_success), figsize=(15, 3))
fig.suptitle(
    "Successful Run: D/G update ratio 1:1  |  D loss=0.5~0.8  |  D acc=51~78%  |  G loss=0.8~1.3",
    fontsize=10, fontweight="bold")
for i, ep in enumerate(epochs_success):
    img = plt.imread(os.path.join(src_success, f"mnist_{ep}.png"))
    axs[i].imshow(img)
    axs[i].set_title(f"Epoch {ep}")
    axs[i].axis("off")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "successful_run_progression.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved: images/successful_run_progression.png")

print("\nDone. Both montages saved to Keras-GAN/images/")
