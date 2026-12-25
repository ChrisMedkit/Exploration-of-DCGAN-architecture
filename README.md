# Text-to-image DCGAN on Oxford-102 Flowers

![64 generated flower images from the unconditional DCGAN at epoch 100](reports/figures/e0_epoch100.png)

**E0 · seed 42 · epoch 100.** Each 64×64 flower above starts from a different random noise vector. This baseline never sees a caption. The next experiments ask how much control a description gives over petal color and shape.

## Quick start

Use Python 3.11 or newer and Git. From the repository root on macOS or Linux, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest -q
python train.py --epochs 5
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. PyTorch uses MPS, CUDA or CPU automatically. The FID test downloads Inception weights on first use. The first training run downloads Oxford-102 Flowers (~330 MB) and caches the images locally. Open `reports/figures/samples/E0_dcgan_s42/epoch_005.png` to check the output.

For captioned experiments, follow the [data instructions](data/README.md) to install Reed's captions and class split. The first conditional run caches frozen CLIP ViT-B/32 embeddings. Train one model with

```bash
python train.py --experiment E1_cond --seed 42
```

Training defaults to 100 epochs. Repeating a command resumes from `models/<run>/last.pt`. Logs go to `runs/<run>/log.csv`. In conditional grids each row uses one held-out caption. Compare down a column to hold noise constant.

## Results so far

![Four descriptions at eight fixed noise vectors](reports/figures/caption_grid.png)

E1 changes color across the yellow, pink, red and white descriptions above. The [full E1 grid](reports/figures/e1_epoch100.png) also shows limited variety for the orange prompt.

| Model · seed 42 · 100 epochs | FID ↓ | CLIP cosine ↑ |
| --- | ---: | ---: |
| E0 · unconditional | 112.80 | 0.2518 |
| E1 · CLIP-conditioned | 161.55 | 0.2602 |

Each run generated 5,000 images. E0 saw all classes during training, including the 20 classes held out from E1. One seed per model cannot establish significance. See the [interim report](report/REPORT.md) and [measurements](reports/results.csv).

## Generate flowers

Checkpoints stay local. After training E1, run the demo or generate a PNG directly.

```bash
python app.py --checkpoint models/E1_cond_s42/last.pt
python generate.py "long yellow petals around a dark center" --n 8 --seed 42 --checkpoint models/E1_cond_s42/last.pt
```

The CLI writes `reports/figures/generated.png`. With no checkpoint argument, `python app.py` selects the locally available, fully trained conditional model with the highest measured CLIP cosine in `reports/results.csv`. Open the local Gradio URL printed in the terminal.

## Next Steps

| Milestone | Progress and next action |
| --- | --- |
| M1 | E1 completed 100 epochs. The fixed-noise grid shows caption sensitivity. |
| M2 | E2 (GAN-CLS) and E3 (GAN-INT) passed five-epoch checks. Full runs remain. |
| M3 | Complete the 12-run matrix across seeds 42, 43 and 44. Report Welch tests and effect sizes. |
| M4 | The Gradio demo works. Refresh the [results notebook](notebooks/02_results.ipynb) and finalize the report after the sweep. |
| Stretch | After E3, isolate one original Project 1 idea, such as DINOv3 discriminator features. |

Run `python sweep.py` for a **preview only**. To start the multi-hour batch explicitly, use `python sweep.py --run` (on macOS, `caffeinate -i python sweep.py --run`). It skips completed models, resumes standard run names and evaluates all 12 once training finishes. Use `python evaluate_all.py` separately to score only completed runs. The five-epoch checks are excluded.

See the [project plan](OUTLINE.md) and [architecture diagrams](DIAGRAM.md) for the MSCS 435/635 rebuild. The [MIT license](LICENSE) covers original project code. Course materials, datasets and pretrained weights retain their own terms.
