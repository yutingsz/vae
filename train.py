import argparse
import os

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import VAE, elbo_loss
from utils import plot_reconstructions, plot_samples, plot_loss_curves


def train_one_epoch(
    model: VAE,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    beta: float,
) -> tuple[float, float, float]:
    model.train()
    total_loss = total_recon = total_kl = 0.0

    for x, _ in loader:
        x = x.view(x.size(0), -1).to(device)
        x_recon, mu, log_var = model(x)
        loss, recon_loss, kl_loss = elbo_loss(x, x_recon, mu, log_var, beta)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_kl += kl_loss.item()

    n = len(loader)
    return total_loss / n, total_recon / n, total_kl / n


@torch.no_grad()
def evaluate(
    model: VAE,
    loader: DataLoader,
    device: torch.device,
    beta: float,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = total_recon = total_kl = 0.0

    for x, _ in loader:
        x = x.view(x.size(0), -1).to(device)
        x_recon, mu, log_var = model(x)
        loss, recon_loss, kl_loss = elbo_loss(x, x_recon, mu, log_var, beta)
        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_kl += kl_loss.item()

    n = len(loader)
    return total_loss / n, total_recon / n, total_kl / n


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(args.data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(args.data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = VAE(
        input_dim=784,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    history: dict[str, list[float]] = {
        "train_loss": [], "train_recon": [], "train_kl": [],
        "val_loss": [], "val_recon": [], "val_kl": [],
    }

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_recon, train_kl = train_one_epoch(
            model, train_loader, optimizer, device, args.beta
        )
        val_loss, val_recon, val_kl = evaluate(model, test_loader, device, args.beta)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_recon"].append(train_recon)
        history["train_kl"].append(train_kl)
        history["val_loss"].append(val_loss)
        history["val_recon"].append(val_recon)
        history["val_kl"].append(val_kl)

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} (Recon: {train_recon:.4f}, KL: {train_kl:.4f}) | "
            f"Val Loss: {val_loss:.4f} (Recon: {val_recon:.4f}, KL: {val_kl:.4f})"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pt"))

        if epoch % args.save_interval == 0 or epoch == args.epochs:
            test_batch, _ = next(iter(test_loader))
            test_batch = test_batch.view(test_batch.size(0), -1).to(device)
            plot_reconstructions(
                model, test_batch, device,
                save_path=os.path.join(args.output_dir, f"recon_epoch_{epoch:03d}.png"),
            )
            plot_samples(
                model, device, num_samples=16,
                save_path=os.path.join(args.output_dir, f"samples_epoch_{epoch:03d}.png"),
            )

    plot_loss_curves(history, save_path=os.path.join(args.output_dir, "loss_curves.png"))
    torch.save(model.state_dict(), os.path.join(args.output_dir, "final_model.pt"))
    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Variational Autoencoder on MNIST")
    parser.add_argument("--data-dir", type=str, default="./data", help="Path to store MNIST dataset")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Directory for saved models and plots")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--hidden-dim", type=int, default=512, help="Hidden layer dimension")
    parser.add_argument("--latent-dim", type=int, default=20, help="Latent space dimension")
    parser.add_argument("--beta", type=float, default=1.0, help="Beta weight on KL term (beta-VAE)")
    parser.add_argument("--save-interval", type=int, default=10, help="Epoch interval to save visualizations")
    args = parser.parse_args()
    main(args)
