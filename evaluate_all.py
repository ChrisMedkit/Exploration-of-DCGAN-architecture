"""Evaluate completed 100-epoch runs, excluding short checks and duplicate seeds."""

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import config, data, evaluate, model, text_encoder, utils

REPORTS = config.ROOT / "reports"


def run_matrix():
    """Resolve the original E0 seed-42 _full run as well as standard run names."""
    for experiment in config.EXPERIMENTS:
        for seed in config.SEEDS:
            name = f"{experiment}_s{seed}"
            full = config.MODELS / (name + "_full") / "last.pt"
            path = full if full.exists() else config.MODELS / name / "last.pt"
            epoch = 0
            if path.exists():
                ck = utils.load_checkpoint(path)
                if (ck["experiment"], ck["seed"]) != (experiment, seed):
                    raise ValueError(f"Checkpoint does not match run name: {path}")
                epoch = ck["epoch"]
                del ck
            yield experiment, seed, path, epoch


def save_summary(df):
    """Report sample SD only for replicated experiments. Compare E3 FID to E2 for H3."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    summaries = []
    for ax, metric, label in zip(axes, ("fid", "clip_score"), ("FID (lower is better)", "CLIP cosine (higher is better)")):
        table = evaluate.summarize_seeds(df, metric)
        summaries.append(table.assign(metric=metric, baseline="E1_cond"))
        bars = ax.bar(table.experiment, table["mean"], color="#287c82")
        repeated = table.dropna(subset=["std"])
        if len(repeated):
            ax.errorbar(repeated.experiment, repeated["mean"], yerr=repeated["std"],
                        fmt="none", color="black", capsize=4)
        ax.bar_label(bars, fmt="%.2f" if metric == "fid" else "%.4f", padding=4)
        ax.margins(y=0.18)
        ax.set_title(label)
        ax.tick_params(axis="x", labelrotation=20)
    for metric, baseline, target in [("fid", "E2_gan_cls", "E3_gan_int_cls"),
                                     ("clip_score", "E0_dcgan", "E1_cond")]:
        table = evaluate.summarize_seeds(df, metric, baseline)
        summaries.append(table[table.experiment == target].assign(metric=metric, baseline=baseline))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(REPORTS / "summary.csv", index=False)
    fig.suptitle("Training seeds per model: " + ", ".join(
        f"{r.experiment.split('_')[0]} = {r.n}" for r in summaries[0].itertuples()))
    fig.tight_layout()
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / "fid_clip_by_experiment.png", dpi=150)
    plt.close(fig)
    return summary


def main():
    runs = [r for r in run_matrix() if r[3] == config.NUM_EPOCHS]
    if not runs:
        raise SystemExit("No completed runs to evaluate")
    print(f"Scoring {len(runs)} completed runs")
    cache = data.load_image_cache()
    rows = data.class_split(cache["labels"])["test"]
    real = data.to_model_range(cache["images"][rows])
    t = text_encoder.load_text_cache(cache["ids"])[rows, 0].float()
    labels = cache["labels"][rows]
    rng = torch.Generator().manual_seed(config.RANDOM_SEED)
    shuffled = t[torch.randperm(len(t), generator=rng)]
    # The reference shuffle is unconstrained. D negatives must be from another class.
    wrong = torch.stack([torch.multinomial((labels != label).float(), 1, generator=rng)
                         for label in labels]).flatten()
    pairs = DataLoader(TensorDataset(real, t, t[wrong]), batch_size=config.EVAL_BATCH_SIZE)
    clip, _ = text_encoder.load_clip()
    references = {key: evaluate.clip_score(real, captions, clip)
                  for key, captions in [("real_match", t), ("real_shuffled", shuffled)]}
    print(references)
    REPORTS.mkdir(exist_ok=True)
    pd.DataFrame([references]).to_csv(REPORTS / "references.csv", index=False)
    results = []
    for experiment, seed, path, epoch in runs:
        conditional = config.EXPERIMENTS[experiment]["conditional"]
        print("Scoring", path.parent.name, flush=True)
        ck = utils.load_checkpoint(path)
        G, D = model.build_models(conditional)
        G.load_state_dict(ck["G"])
        D.load_state_dict(ck["D"])
        del ck
        fake = evaluate.generate_for_eval(G, t if conditional else None)
        captions = (t if conditional else shuffled)[torch.arange(len(fake)) % len(t)]
        row = dict(experiment=experiment, seed=seed, run=path.parent.name, epoch=epoch,
                   n_fake=len(fake), n_real=len(real),
                   clip_score=evaluate.clip_score(fake, captions, clip))
        if conditional:
            row.update(evaluate.discriminator_pair_accuracy(D, pairs, G))
        row["fid"] = evaluate.compute_fid(real, fake)
        print(row, flush=True)
        results.append(row)
    df = pd.DataFrame(results)
    df.to_csv(REPORTS / "results.csv", index=False)
    print(save_summary(df).to_string(index=False))


if __name__ == "__main__":
    main()
