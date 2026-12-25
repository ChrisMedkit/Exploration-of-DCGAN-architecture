"""Preview unfinished runs. Use --run to train them sequentially and evaluate the full matrix."""

import argparse

import evaluate_all
from src import config, evaluate, trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="train pending runs and recompute results")
    args = parser.parse_args()
    for experiment, seed, path, epoch in evaluate_all.run_matrix():
        name = path.parent.name
        if epoch > config.NUM_EPOCHS:
            raise ValueError(f"{name} exceeds the planned epoch count")
        if epoch == config.NUM_EPOCHS:
            print(f"Skip {name} (complete)")
            continue
        print(f"{name} starts at epoch {epoch + 1} of {config.NUM_EPOCHS}", flush=True)
        if args.run:
            log = trainer.train(experiment, seed, run_name=name)
            evaluate.plot_losses(log)
    if args.run:
        evaluate_all.main()
    else:
        print("Preview only. Pass --run to train and evaluate.")


if __name__ == "__main__":
    main()
