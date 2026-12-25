"""Evaluation helper tests."""

import pandas as pd
import torch

from src import evaluate


def test_save_grid_writes_png(tmp_path):
    p = evaluate.save_grid(torch.rand(16, 3, 64, 64) * 2 - 1, tmp_path / "g.png", nrow=4)
    assert p.exists() and p.stat().st_size > 0


def test_plot_losses_from_log(tmp_path):
    log = tmp_path / "run" / "log.csv"
    log.parent.mkdir()
    pd.DataFrame(dict(epoch=[1, 2], d_loss=[0.7, 0.6], g_loss=[1.0, 1.2],
                      d_real=[0.6, 0.6], d_fake=[0.4, 0.3])).to_csv(log, index=False)
    assert evaluate.plot_losses(log, tmp_path / "loss.png").exists()


# ------------------------------------------------------------ Milestone 3 (fail until Plan step 10)


def test_fid_is_near_zero_for_identical_sets():
    x = torch.rand(64, 3, 64, 64) * 2 - 1
    assert evaluate.compute_fid(x, x, device="cpu") < 1.0


def test_generation_repeats_text_across_uneven_batches(monkeypatch):
    class Echo(torch.nn.Module):
        latent_dim = 1

        def forward(self, z, t=None):
            return z if t is None else z + t[:, :, None, None]

    monkeypatch.setattr(evaluate.config, "EVAL_BATCH_SIZE", 3)
    g = Echo()
    t = torch.tensor([[1.], [2.]])
    plain = evaluate.generate_for_eval(g, None, n=7, device="cpu")
    cond = evaluate.generate_for_eval(g, t, n=7, device="cpu")
    assert not g.training
    assert torch.allclose((cond - plain).flatten(), torch.tensor([1., 2., 1., 2., 1., 2., 1.]))


def test_clip_cosine_normalizes_and_matches_pairs():
    class Encoder:
        def encode_image(self, x):
            assert x.shape == (2, 3, 224, 224)
            return torch.eye(2) * 2

    images = torch.rand(2, 3, 64, 64)
    text = torch.eye(2) * 3
    assert evaluate.clip_score(images, text, Encoder(), "cpu") == 1
    assert evaluate.clip_score(images, text.flip(0), Encoder(), "cpu") == 0


def test_pair_accuracy_weights_examples_and_rejects_wrong_pairs():
    class Generator(torch.nn.Module):
        latent_dim = 1

        def forward(self, z, t):
            return -t

    class Discriminator(torch.nn.Module):
        def forward(self, x, t):
            return (x*t).flatten()

    x = torch.ones(3, 1)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
        x, x, torch.tensor([[-1.], [-1.], [1.]])), batch_size=2)
    acc = evaluate.discriminator_pair_accuracy(Discriminator(), loader, Generator(), "cpu")
    assert acc == dict(acc_real=1, acc_wrong=2/3, acc_fake=1)


def test_seed_summary_uses_welch_and_skips_unreplicated_results():
    from scipy.stats import ttest_ind

    df = pd.DataFrame(dict(experiment=["E1_cond"]*3 + ["E2"]*3 + ["E3"],
                           seed=[42, 43, 44]*2 + [42], fid=[1, 2, 3, 2, 4, 6, 5]))
    table = evaluate.summarize_seeds(df, "fid").set_index("experiment")
    assert table.loc["E2", "p_value"] == ttest_ind([2, 4, 6], [1, 2, 3], equal_var=False).pvalue
    assert table.loc["E2", "cohens_d"] == 2 / (2.5**0.5)
    assert pd.isna(table.loc["E3", "p_value"]) and pd.isna(table.loc["E1_cond", "p_value"])


def test_sweep_preview_never_trains_or_evaluates(tmp_path, monkeypatch, capsys):
    import sys
    import sweep

    monkeypatch.setattr(sweep.config, "MODELS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["sweep.py"])
    monkeypatch.setattr(sweep.trainer, "train", None)
    monkeypatch.setattr(sweep.evaluate_all, "main", None)
    sweep.main()
    assert capsys.readouterr().out.count("starts at epoch") == 12
