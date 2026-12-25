"""Exercise prompt inference without downloading CLIP weights."""

import pytest
import torch

import generate
from src import model, utils


def test_generate_reuses_seed_and_interpolates_at_fixed_noise(monkeypatch):
    class Trace(torch.nn.Module):
        latent_dim = 2

        def forward(self, z, t):
            self.z, self.t = z, t
            return z + t[:, :, None, None]

    def encode(prompts, clip, device):
        return torch.tensor([[1., 0.] if p == "red" else [0., 1.] for p in prompts])

    monkeypatch.setattr(generate.text_encoder, "encode_text", encode)
    g = Trace()
    first = generate.generate("red", g, None, 3, device="cpu")
    assert torch.equal(first, generate.generate("red", g, None, 3, device="cpu"))
    assert not torch.equal(first, generate.generate("red", g, None, 3, seed=1, device="cpu"))
    generate.interpolate("red", "yellow", g, None, steps=3, device="cpu")
    assert torch.equal(g.z[0], g.z[2])
    assert torch.equal(g.t[[0, 2]], torch.eye(2))
    assert torch.allclose(g.t.norm(dim=1), torch.ones(3))
    with pytest.raises(ValueError):
        generate.generate(" ", g, None, device="cpu")


def test_load_conditional_checkpoint_and_generate(tmp_path, monkeypatch):
    ck = tmp_path / "last.pt"
    utils.save_checkpoint(ck, experiment="E1_cond", G=model.CondGenerator().state_dict())
    g = generate.load_generator(ck, "cpu")
    assert not g.training
    monkeypatch.setattr(generate.text_encoder, "encode_text", lambda *args: torch.ones(1, 512))
    images = generate.generate("pink petals", g, None, 2, device="cpu")
    assert images.shape == (2, 3, 64, 64) and images.abs().max() <= 1
