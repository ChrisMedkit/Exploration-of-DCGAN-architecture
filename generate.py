"""Generate flower grids and fixed-noise caption interpolations from a local checkpoint."""

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from src import config, evaluate, model, text_encoder, utils


def best_checkpoint() -> Path:
    """Prefer the highest CLIP cosine among completed, locally available conditional runs."""
    results = config.ROOT / "reports" / "results.csv"
    if results.exists():
        df = pd.read_csv(results).sort_values(["clip_score", "fid"], ascending=[False, True])
        for row in df.itertuples():
            path = config.MODELS / row.run / "last.pt"
            if (config.EXPERIMENTS[row.experiment]["conditional"] and path.exists()
                    and row.epoch == config.NUM_EPOCHS):
                ck = utils.load_checkpoint(path)
                if (ck["experiment"], ck["seed"], ck["epoch"]) == (row.experiment, row.seed, row.epoch):
                    return path
    raise FileNotFoundError("No scored conditional model found. Train E1_cond and run "
                            "evaluate_all.py, or specify --checkpoint models/<run>/last.pt")


def load_generator(checkpoint: Path, device=config.DEVICE):
    """Restore the matching DCGAN architecture in inference mode."""
    ck = utils.load_checkpoint(checkpoint)
    conditional = config.EXPERIMENTS[ck["experiment"]]["conditional"]
    G = model.CondGenerator() if conditional else model.Generator()
    G.load_state_dict(ck["G"])
    return G.to(device).eval()


def _noise(G, n, seed, device):
    rng = torch.Generator().manual_seed(seed)
    return torch.randn(n, G.latent_dim, 1, 1, generator=rng).to(device)


@torch.no_grad()
def generate(prompt: str, G, clip_model, n: int = 16, seed: int = 0, device=config.DEVICE) -> torch.Tensor:
    """Sample n different latent vectors for a single caption, returning images in [-1, 1]."""
    if not prompt.strip() or n < 1:
        raise ValueError("Enter a caption and a positive image count")
    if isinstance(G, model.Generator) and not isinstance(G, model.CondGenerator):
        raise ValueError("E0 ignores captions. Choose a conditional checkpoint.")
    t = text_encoder.encode_text([prompt], clip_model, device).to(device).expand(n, -1)
    return G(_noise(G, n, seed, device), t).cpu()


@torch.no_grad()
def interpolate(prompt_a: str, prompt_b: str, G, clip_model, steps: int = 8, seed: int = 0,
                device=config.DEVICE) -> torch.Tensor:
    """Move between normalized caption embeddings at fixed noise, including both endpoints."""
    if steps < 2:
        raise ValueError("Need at least two interpolation steps")
    a, b = text_encoder.encode_text([prompt_a, prompt_b], clip_model, device)
    alpha = torch.linspace(0, 1, steps)[:, None]
    t = F.normalize((1 - alpha) * a + alpha * b, dim=-1).to(device)
    z = _noise(G, 1, seed, device).expand(steps, -1, -1, -1)
    return G(z, t).cpu()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=config.FIGURES / "generated.png")
    a = p.parse_args()
    G = load_generator(a.checkpoint or best_checkpoint())
    clip_model, _ = text_encoder.load_clip()
    images = generate(a.prompt, G, clip_model, a.n, a.seed)
    print(evaluate.save_grid(images, a.out, nrow=4))


if __name__ == "__main__":
    main()
