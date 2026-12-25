"""Figures and metrics for report §3.

IMPLEMENTED (Milestone 0): save_grid, plot_losses, plot_sample_progress.
Milestone 3: FID, CLIP score, discriminator pair accuracy, seed summary + significance.

Why these metrics: Project 1 reported only discriminator accuracy, which says nothing about whether
images look real or match the caption. FID measures realism/diversity against real images; CLIP
score measures text-image agreement. Both are standard for text-to-image GANs.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without a display (training runs from the terminal)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision.utils import make_grid, save_image  # noqa: E402

from src import config  # noqa: E402
from src.data import to_image_range  # noqa: E402


# ============================================================ Milestone 0: figures
def save_grid(images: torch.Tensor, path: Path, nrow: int = 8) -> Path:
    """Save a (B, 3, H, W) batch in [-1, 1] as one PNG grid."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(to_image_range(images.detach().cpu()), path, nrow=nrow, padding=2)
    return path


def plot_losses(log_csv: Path, out: Path | None = None) -> Path:
    """Plot per-epoch D/G loss and D(x) vs D(G(z)) from a run's log.csv (report figure)."""
    df = pd.read_csv(log_csv)
    out = Path(out or config.FIGURES / f"{Path(log_csv).parent.name}_losses.png")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(df["epoch"], df["d_loss"], label="Discriminator")
    ax[0].plot(df["epoch"], df["g_loss"], label="Generator")
    ax[0].set(xlabel="Epoch", ylabel="Loss", title="Training loss")
    ax[0].legend()
    ax[1].plot(df["epoch"], df["d_real"], label="D(x)  real")
    ax[1].plot(df["epoch"], df["d_fake"], label="D(G(z))  fake")
    ax[1].axhline(0.5, color="gray", lw=0.8, ls="--")
    ax[1].set(xlabel="Epoch", ylabel="Mean D output (sigmoid)", ylim=(0, 1), title="Discriminator output")
    ax[1].legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_sample_progress(sample_dir: Path, epochs: list[int], out: Path | None = None) -> Path:
    """Put the saved fixed-noise grids of several epochs side by side (report Fig.: samples over training)."""
    sample_dir = Path(sample_dir)
    out = Path(out or config.FIGURES / f"{sample_dir.name}_progress.png")
    fig, axes = plt.subplots(1, len(epochs), figsize=(4 * len(epochs), 4.3))
    for ax, e in zip(axes if len(epochs) > 1 else [axes], epochs):
        ax.imshow(plt.imread(sample_dir / f"epoch_{e:03d}.png"))
        ax.set_title(f"Epoch {e}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ============================================================ Milestone 3: metrics
@torch.no_grad()
def generate_for_eval(G, text_emb: torch.Tensor | None, n: int = config.NUM_EVAL_SAMPLES,
                      seed: int = config.RANDOM_SEED, device=config.DEVICE) -> torch.Tensor:
    """Use a fixed CPU noise stream and cycle over identical test captions for every model."""
    if n <= 0 or (text_emb is not None and len(text_emb) == 0):
        raise ValueError("Need positive sample count and nonempty captions")
    G.eval()
    z = torch.randn(n, G.latent_dim, 1, 1, generator=torch.Generator().manual_seed(seed))
    batches = []
    for i in range(0, n, config.EVAL_BATCH_SIZE):
        noise = z[i:i + config.EVAL_BATCH_SIZE].to(device)
        if text_emb is None:
            images = G(noise)
        else:
            rows = torch.arange(i, i + len(noise)) % len(text_emb)
            images = G(noise, text_emb[rows].float().to(device))
        batches.append(images.cpu())
    return torch.cat(batches)


@torch.no_grad()
def compute_fid(real: torch.Tensor, fake: torch.Tensor, device=config.DEVICE) -> float:
    """FID on 2048 Inception features. MPS cannot accumulate float64 covariance matrices."""
    from torchmetrics.image.fid import FrechetInceptionDistance

    if torch.device(device).type == "mps":
        device = "cpu"
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    for images, is_real in ((real, True), (fake, False)):
        for batch in images.split(min(64, config.EVAL_BATCH_SIZE)):
            fid.update(to_image_range(batch.to(device)), real=is_real)
    return fid.compute().item()


@torch.no_grad()
def clip_score(images: torch.Tensor, text_emb: torch.Tensor, clip_model=None, device=config.DEVICE) -> float:
    """Mean unscaled cosine on aligned image/caption pairs using CLIP ViT-B/32."""
    if len(images) != len(text_emb) or not len(images):
        raise ValueError("Need one text embedding per image")
    if clip_model is None:
        from src.text_encoder import load_clip
        clip_model, _ = load_clip(device)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]
    scores = []
    for i in range(0, len(images), config.EVAL_BATCH_SIZE):
        batch = to_image_range(images[i:i + config.EVAL_BATCH_SIZE].cpu())
        x = F.interpolate(batch, size=224, mode="bicubic", align_corners=False, antialias=True)
        features = clip_model.encode_image(((x.clamp(0, 1) - mean) / std).to(device))
        t = text_emb[i:i + len(x)].float().cpu()
        scores.append(F.cosine_similarity(features.float().cpu(), t))
    return torch.cat(scores).mean().item()


@torch.no_grad()
def discriminator_pair_accuracy(D, loader, G, device=config.DEVICE) -> dict:
    """Score each example once, including the last partial batch."""
    G.eval()
    D.eval()
    rng = torch.Generator().manual_seed(config.RANDOM_SEED)
    hits = dict(acc_real=0, acc_wrong=0, acc_fake=0)
    total = 0
    for batch in loader:
        x, t, wrong = (v.to(device) for v in batch[:3])
        z = torch.randn(len(x), G.latent_dim, 1, 1, generator=rng).to(device)
        hits["acc_real"] += (D(x, t) > 0).sum().item()
        hits["acc_wrong"] += (D(x, wrong) <= 0).sum().item()
        hits["acc_fake"] += (D(G(z, t), t) <= 0).sum().item()
        total += len(x)
    if not total:
        raise ValueError("No test pairs")
    return {name: value / total for name, value in hits.items()}


def summarize_seeds(results: pd.DataFrame, metric: str, baseline: str = "E1_cond") -> pd.DataFrame:
    """One observation per training seed. Signed Cohen's d uses the pooled sample SD."""
    from scipy.stats import ttest_ind

    runs = results.dropna(subset=["seed", metric])
    if runs.duplicated(["experiment", "seed"]).any():
        raise ValueError("Duplicate training seed for an experiment")
    groups = runs.groupby("experiment")[metric]
    summary = groups.agg(n="count", mean="mean", std="std")
    summary["p_value"] = summary["cohens_d"] = float("nan")
    base = runs.loc[runs.experiment == baseline, metric]
    for name, vals in groups:
        if name == baseline or min(len(base), len(vals)) < 2:
            continue
        pooled = ((len(vals)-1)*vals.var() + (len(base)-1)*base.var()) / (len(vals)+len(base)-2)
        if pooled > 0:
            summary.loc[name, "p_value"] = ttest_ind(vals, base, equal_var=False).pvalue
            summary.loc[name, "cohens_d"] = (vals.mean() - base.mean()) / pooled**0.5
    return summary.reset_index()
