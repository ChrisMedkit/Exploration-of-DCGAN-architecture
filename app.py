"""Run the flower generator locally with python app.py [--checkpoint PATH]."""

import argparse
from pathlib import Path

import gradio as gr
from torchvision.utils import make_grid

import generate
from src import data, model, text_encoder


def build_demo(checkpoint: Path):
    G = generate.load_generator(checkpoint)
    if not isinstance(G, model.CondGenerator):
        raise ValueError("The text demo requires E1, E2 or E3")
    clip_model, _ = text_encoder.load_clip()

    def run(prompt, n, seed):
        if not prompt or not prompt.strip():
            raise gr.Error("Describe a flower before generating.")
        images = generate.generate(prompt, G, clip_model, int(n), int(seed))
        return make_grid(data.to_image_range(images), nrow=4).permute(1, 2, 0).numpy()

    return gr.Interface(
        run,
        inputs=[gr.Textbox(label="Describe a flower", lines=2),
                gr.Slider(1, 16, value=8, step=1, label="Images"),
                gr.Number(value=0, precision=0, label="Noise seed")],
        outputs=gr.Image(label="Generated flowers · 64×64 each", format="png"),
        title="Oxford-102 flower generator",
        description=f"Model **{checkpoint.parent.name}** trained only on flowers. "
                    "Try changing petal color while keeping the seed fixed.",
        examples=[["A flower with large pink petals and a yellow center", 8, 0],
                  ["A flower with thin white petals around a brown center", 8, 0]],
        flagging_mode="never",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    build_demo(args.checkpoint or generate.best_checkpoint()).launch(share=False)


if __name__ == "__main__":
    main()
