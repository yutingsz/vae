import math

import matplotlib.pyplot as plt
import torch
import numpy as np

from model import VAE


def plot_reconstructions(
    model: VAE,
    x: torch.Tensor,
    device: torch.device,
    n: int = 8,
    save_path: str | None = None,
) -> None:
    """Plot original images alongside their VAE reconstructions."""
    model.eval()
    with torch.no_grad():
        x_sample = x[:n].to(device)
        x_recon, _, _ = model(x_sample)

    originals = x_sample.cpu().view(n, 28, 28).numpy()
    reconstructions = x_recon.cpu().view(n, 28, 28).numpy()

    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4))
    for i in range(n):
        axes[0, i].imshow(originals[i], cmap="gray")
        axes[0, i].axis("off")
        axes[1, i].imshow(reconstructions[i], cmap="gray")
        axes[1, i].axis("off")

    axes[0, 0].set_title("Original", loc="left", fontsize=9)
    axes[1, 0].set_title("Reconstruction", loc="left", fontsize=9)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_samples(
    model: VAE,
    device: torch.device,
    num_samples: int = 16,
    save_path: str | None = None,
) -> None:
    """Generate and plot random samples from the prior p(z) = N(0, I)."""
    model.eval()
    with torch.no_grad():
        samples = model.sample(num_samples, device).cpu().view(num_samples, 28, 28).numpy()

    cols = int(math.sqrt(num_samples))
    rows = math.ceil(num_samples / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))
    axes = np.array(axes).flatten()

    for i, ax in enumerate(axes):
        if i < num_samples:
            ax.imshow(samples[i], cmap="gray")
        ax.axis("off")

    plt.suptitle("Generated Samples (z ~ N(0, I))", fontsize=11)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_latent_space(
    model: VAE,
    loader,
    device: torch.device,
    save_path: str | None = None,
    max_batches: int = 50,
) -> None:
    """
    Visualize the 2-D latent space by projecting encoded means.
    Only useful when latent_dim == 2.
    """
    model.eval()
    all_mu: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if i >= max_batches:
                break
            x = x.view(x.size(0), -1).to(device)
            mu, _ = model.encoder(x)
            all_mu.append(mu.cpu())
            all_labels.append(y)

    mu_all = torch.cat(all_mu).numpy()
    labels_all = torch.cat(all_labels).numpy()

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(mu_all[:, 0], mu_all[:, 1], c=labels_all, cmap="tab10", s=2, alpha=0.6)
    plt.colorbar(scatter, ax=ax, label="Digit class")
    ax.set_xlabel("z₁")
    ax.set_ylabel("z₂")
    ax.set_title("Latent Space (encoded means μ)")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_loss_curves(
    history: dict[str, list[float]],
    save_path: str | None = None,
) -> None:
    """Plot training and validation loss curves (total, reconstruction, KL)."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    titles = ["Total ELBO Loss", "Reconstruction Loss", "KL Divergence"]
    train_keys = ["train_loss", "train_recon", "train_kl"]
    val_keys = ["val_loss", "val_recon", "val_kl"]

    for ax, title, tk, vk in zip(axes, titles, train_keys, val_keys):
        ax.plot(epochs, history[tk], label="Train")
        ax.plot(epochs, history[vk], label="Val", linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
