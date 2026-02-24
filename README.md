# Variational Autoencoder (VAE)

A PyTorch implementation of the Variational Autoencoder trained on the MNIST dataset.

> This README is based on the article [Demystifying Neural Networks: Variational AutoEncoders](https://medium.com/@weidagang/demystifying-neural-networks-variational-autoencoders-6a44e75d0271) by Dagang Wei.

---

## Introduction

In the realm of deep learning, autoencoders are well known for their ability to compress and
reconstruct data. Their goal is to learn efficient representations of input data, usually serving
purposes like dimensionality reduction or feature extraction. Enter the **Variational Autoencoder
(VAE)** — a close relative of the traditional autoencoder, but infused with a touch of
probabilistic magic. This special twist makes VAEs incredibly powerful generative models.

---

## What is a Variational Autoencoder (VAE)?

A VAE is a type of generative neural network. At its heart it retains the same structural
components as a traditional autoencoder: an **encoder** and a **decoder**.

- **Encoder** — takes an input (e.g. an image) and compresses it into a compact latent
  representation. Unlike a traditional autoencoder that outputs a *single point* in latent space,
  a VAE outputs a **distribution** (usually Gaussian) over the latent space, parameterized by a
  mean vector **μ** and a log-variance vector **log σ²**.
- **Decoder** — samples a point from this distribution and attempts to reconstruct the original
  input as accurately as possible.

---

## VAE vs. Autoencoder

| Aspect | Autoencoder (AE) | Variational Autoencoder (VAE) |
|---|---|---|
| **Loss** | Reconstruction loss only | Reconstruction loss + KL divergence |
| **Latent space** | Potentially discrete, with gaps | Continuous and smooth |
| **Generative power** | Limited | Strong — can generate new samples |
| **Interpolation** | May cause abrupt transitions | Smooth, meaningful transitions |

The key advantage of VAEs lies in their generative capabilities. Because a VAE learns to model
the **underlying probability distribution** of the input data, it can generate entirely new
samples that resemble the training data.

---

## How Does a VAE Work?

### 1. The Distribution Trick

Instead of encoding an input to a single point, the encoder outputs the parameters of a
probability distribution — the mean **μ** and log-variance **log σ²**. During training, a
latent vector **z** is *sampled* from this distribution and passed to the decoder.

```
Input x  →  Encoder  →  μ(x), log σ²(x)
                              ↓
                     z ~ N(μ, σ²I)
                              ↓
                         Decoder  →  Reconstruction x̂
```

### 2. The Reparameterization Trick

Directly backpropagating gradients through a random sampling step is mathematically undefined.
The **reparameterization trick** solves this elegantly.

**The broken approach:**
```
z = random_sample(μ, σ)    ← gradient w.r.t. μ, σ is undefined
```

**The fix — reparameterize z as a deterministic function plus independent noise:**
```
z = μ + σ ⊙ ε,   where ε ~ N(0, I)
```

Now **μ** and **σ** are deterministic outputs of the encoder, and **ε** is an external source
of randomness we can set aside during differentiation. Gradients flow freely through **μ** and
**σ** while the stochastic behavior of **z** is fully preserved.

**Benefits:**
- Preserves stochasticity — **z** retains the correct Gaussian statistics.
- Enables backpropagation — all operations on the path from loss to encoder parameters are
  now differentiable.

### 3. The Loss Function (ELBO)

The VAE loss function has two components:

```
Loss = Reconstruction Loss  +  KL Divergence
```

**Reconstruction Loss** — ensures the decoder accurately recovers the input. For binary pixel
values we use binary cross-entropy:

```
L_recon = BCE(x, x̂)
```

**KL Divergence** — measures how much the encoder's learned distribution `q(z|x) = N(μ, σ²I)`
diverges from the standard Gaussian prior `p(z) = N(0, I)`. This regularises the latent space
into a structured, continuous region. It has a closed-form solution:

```
KL[ q(z|x) || p(z) ] = -½ Σ_j ( 1 + log σ_j² - μ_j² - σ_j² )
```

Together they form the **Evidence Lower BOund (ELBO)**:

```
ELBO = E[ log p(x|z) ]  -  KL[ q(z|x) || p(z) ]
```

Maximising the ELBO (minimising the negative ELBO) simultaneously teaches the decoder to
reconstruct faithfully and forces the latent space to stay well-organised.

---

## Architecture

```
Input x (784-dim for MNIST)
  │
  ▼
┌──────────────────────────┐
│         Encoder           │
│  Linear(784→512) + ReLU  │
│  Linear(512→512) + ReLU  │
│      ↙            ↘      │
│  Linear→μ    Linear→log σ²│
└──────────────────────────┘
         │              │
         └──────┬───────┘
                │  Reparameterization
                │  z = μ + ε·σ,  ε ~ N(0, I)
                ▼
┌──────────────────────────┐
│         Decoder           │
│  Linear(20→512) + ReLU   │
│  Linear(512→512) + ReLU  │
│  Linear(512→784) + Sigmoid│
└──────────────────────────┘
                │
                ▼
         Reconstruction x̂
```

---

## Project Structure

```
vae/
├── model.py          # VAE, Encoder, Decoder, elbo_loss
├── train.py          # Training loop, evaluation, CLI entry point
├── utils.py          # Visualization helpers
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train with default settings

```bash
python train.py
```

This trains on MNIST for 30 epochs with a 20-dimensional latent space and saves outputs to
`./outputs/`.

### 3. Common options

| Flag | Default | Description |
|------|---------|-------------|
| `--epochs` | 30 | Number of training epochs |
| `--batch-size` | 128 | Mini-batch size |
| `--lr` | 1e-3 | Adam learning rate |
| `--latent-dim` | 20 | Latent space dimensionality |
| `--hidden-dim` | 512 | Hidden layer width |
| `--beta` | 1.0 | KL weight (beta-VAE) |
| `--output-dir` | ./outputs | Where to save checkpoints and plots |

### 4. Example: 2-D latent space for visualization

```bash
python train.py --latent-dim 2 --epochs 30 --output-dir outputs_2d
```

With `latent_dim=2` you can call `plot_latent_space` from `utils.py` to visualize how each
digit class clusters in the latent space — a clear sign of a well-structured, continuous
representation.

---

## Outputs

After training you will find in `--output-dir`:

| File | Contents |
|------|----------|
| `best_model.pt` | Checkpoint with the lowest validation loss |
| `final_model.pt` | Checkpoint at the last epoch |
| `recon_epoch_XXX.png` | Side-by-side original vs. reconstruction |
| `samples_epoch_XXX.png` | Random samples decoded from `z ~ N(0, I)` |
| `loss_curves.png` | Total, reconstruction, and KL loss over epochs |

---

## Conclusion

Variational autoencoders provide a fascinating blend of autoencoders and probabilistic modeling.
Their ability to learn **organised, continuous latent spaces** and their **generative power**
makes them a remarkably versatile tool in the deep learning landscape — enabling applications
like image generation, interpolation, and unsupervised representation learning.

---

## References

- Dagang Wei. *Demystifying Neural Networks: Variational AutoEncoders*. Medium, 2024.
  <https://medium.com/@weidagang/demystifying-neural-networks-variational-autoencoders-6a44e75d0271>
- Kingma, D. P., & Welling, M. (2013). *Auto-Encoding Variational Bayes*. [arXiv:1312.6114](https://arxiv.org/abs/1312.6114)
- Higgins, I., et al. (2017). *beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework*. ICLR 2017.
