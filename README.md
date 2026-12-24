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

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. PyTorch uses MPS, CUDA or CPU automatically. The first training run downloads Oxford-102 Flowers (~330 MB) and caches the images locally. Open `reports/figures/samples/E0_dcgan_s42/epoch_005.png` to check the output.

For captioned experiments, follow the [data instructions](data/README.md) to install Reed's captions and class split. The first conditional run caches frozen CLIP ViT-B/32 embeddings. Train one model with

```bash
python train.py --experiment E1_cond --seed 42
```

Training defaults to 100 epochs. Repeating a command resumes from `models/<run>/last.pt`. Logs go to `runs/<run>/log.csv`. In conditional grids each row uses one held-out caption. Compare down a column to hold noise constant.

## Next Steps

| Milestone | Experiment and question |
| --- | --- |
| M1 | Train E1 with CLIP conditioning for 100 epochs. Does changing only the caption alter color or shape? |
| M2 | Teach E2 (GAN-CLS) to reject mismatched captions. Add interpolated captions to the E3 (GAN-INT) generator update. |
| M3 | Compare E0–E3 on FID and CLIP score for seeds 42, 43 and 44. Report Welch tests and effect sizes. |
| M4 | Launch a local Gradio demo and complete the [course report](report/REPORT_OUTLINE.md). |
| Stretch | After E3, isolate one original Project 1 idea, such as DINOv3 discriminator features. |

See the [project plan](OUTLINE.md) and [architecture diagrams](DIAGRAM.md) for the MSCS 435/635 rebuild. The [MIT license](LICENSE) covers original project code. Course materials, datasets and pretrained weights retain their own terms.
