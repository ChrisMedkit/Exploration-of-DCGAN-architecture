# How much control does a flower caption give a DCGAN?

MSCS 435/635 · Advanced Machine Learning · Project 1 rebuild

**Interim report.** E0 and E1 completed 100 epochs with seed 42. E2 and E3 completed five-epoch training checks. The remaining ten full runs are pending.

## 1. Introduction

A useful text-to-image tool should let someone change petal color while keeping the rest of a flower recognizable. It should also offer several distinct candidates for the same description. A generator that always produces the same orange flower could satisfy the first goal while failing the second.

The [first project](../assignment/project1_report_v1.pdf) combined several architectural changes, a frozen feature extractor and heterogeneous YFCC100M images. It produced textures, and the lack of a baseline made it difficult to isolate the cause. This rebuild starts with a 64×64 DCGAN [1, 2], adds text conditioning [3, 4], then tests two changes to the training objective. On the first training seed, conditioning improved the mean image–caption cosine by 0.0084 but increased FID by 48.75. Some prompts elicited little variation across noise vectors.

## 2. Problem definition and algorithm

### 2.1 Task definition

The inputs are an English caption and a 100-dimensional standard Gaussian noise vector. Frozen CLIP ViT-B/32 [5] converts the caption into a unit vector of length 512, truncating long text to the encoder's context window. The conditional generator returns three 64×64 channels in [−1, 1]. Comparing descriptions at fixed noise tests whether text changes the output. Varying noise at fixed text tests diversity. E0 uses noise alone.

### 2.2 Algorithm definition

Both networks have separate learned 512-to-128 text projections. For a description of an oddly shaped yellow flower, the generator concatenates 128 projected features with 100 noise values. A transposed convolution maps these 228 inputs to 512 channels at 4×4. Four upsampling stages reach 64×64 RGB. The discriminator combines its 512 image channels at 4×4 with 128 broadcast caption channels. A 1×1 convolution mixes them before the final 4×4 convolution produces one logit. The [architecture diagrams](../DIAGRAM.md) show the intermediate shapes.

Let B denote binary cross-entropy with logits. For each conditional minibatch, the [training loop](../src/trainer.py) performs the following updates.

```text
Sample a real image x, its caption t, a caption w from another class and noise z
fake = G(z, t)
real_loss = B(D(x, t), 1)
fake_loss = B(D(detach(fake), t), 0)
E1 discriminator loss = (real_loss + fake_loss) / 2
E2 and E3 discriminator loss = real_loss + (B(D(x, w), 0) + fake_loss) / 2
Update D
generator loss = B(D(fake, t), 1)
For E3 only
    u = normalize(0.5 t + 0.5 roll(t, 1))
    add B(D(G(z, u), u), 1) to generator loss
Update G
```

No real image is assigned to a mixture. E3 applies the extra term only to the generator update. E0 uses the E1 loss without text. Training uses Adam with learning rate 0.0002, β₁ = 0.5 and β₂ = 0.999, batch size 128, random horizontal flips and alternating single discriminator and generator updates.

**Worked example.** On held-out image `image_03095`, the trained E1 discriminator returned 0.413 for the correct yellow description, 0.774 for an orange description from another class and 0.328 for the corresponding generated image with the correct description. At threshold 0.5 it got both real pairs wrong and rejected the synthetic pair correctly. E1 gets no explicit training penalty for accepting the orange mismatch. E2 adds that penalty.

## 3. Experimental evaluation

### 3.1 Methodology

Oxford-102 Flowers [6] has 8,189 photographs and the Reed dataset [7] supplies ten descriptions per image. The conditional models train on 7,034 images from 82 classes. The remaining 1,155 images from 20 classes form the reference set. Each photo is resized along the shorter side and center-cropped. Petal colors, shapes and backgrounds vary within classes, so the task requires more than predicting a class label.

**E0 trains on all 8,189 images**, including the reference classes. Its FID provides context but cannot isolate the causal effect of adding text. E1–E3 share a split. Each completed run generates 5,000 images with a common noise stream. Conditional models cycle through the first caption of each reference image. E0 receives no text and is scored against shuffled captions.

FID compares the distributions of 2,048-dimensional Inception features [8]. Lower values indicate closer feature distributions. For alignment, the evaluation averages raw CLIP cosine between each generated image and its assigned caption. This differs in scaling from CLIPScore [9]. On real images, matched captions averaged **0.2748** and shuffled captions **0.2447**. These are empirical reference levels.

The planned unit of replication is a training seed (42, 43 or 44). The [summary](../reports/summary.csv) records means, sample standard deviations, two-sided Welch tests and signed Cohen's d relative to the named baseline. The sign follows the raw metric difference. A negative FID difference favors the tested model. One seed per model cannot estimate between-run variance. Even three seeds will give limited power.

### 3.2 Results

| Full run | FID ↓ | CLIP cosine ↑ | Accept real match | Reject real mismatch | Reject fake match |
| --- | ---: | ---: | ---: | ---: | ---: |
| E0, seed 42 | 112.80 | 0.2518 | — | — | — |
| E1, seed 42 | 161.55 | 0.2602 | 65.1% | 32.7% | 91.4% |

[Run-level measurements](../reports/results.csv) · [Reference measurements](../reports/references.csv) · [Reproduction notebook](../notebooks/02_results.ipynb)

![E0 training losses and discriminator outputs](../reports/figures/E0_dcgan_s42_full_losses.png)

**Figure A.** At epoch 100 E0 gave real images a mean score of 0.812 and generated images 0.187. For [E1](../reports/figures/E1_cond_s42_losses.png) the corresponding values were 0.854 and 0.143. E1's mean fake score stayed between 0.117 and 0.242 over training.

![E0 samples at epochs 1, 10, 25, 50 and 100](../reports/figures/E0_dcgan_s42_full_progress.png)

**Figure B.** The same noise vectors across training show how the unconditional generator develops flower shapes.

![FID and CLIP cosine for the two full runs](../reports/figures/fid_clip_by_experiment.png)

**Figure C.** Each bar represents one full run. Error bars and significance estimates require additional seeds.

![Four held-out descriptions across eight noise vectors](../reports/figures/caption_grid.png)

**Figure D.** E1 rows describe yellow, pale pink, red with white edges and white flowers. Each column fixes the noise. Hue tracks the descriptions better than fine details such as white edges. The [eight-row grid](../reports/figures/e1_epoch100.png) also shows very similar outputs for the orange caption in row two.

![Fixed-noise red to yellow caption interpolation](../reports/figures/interpolation.png)

**Figure E.** With seed 42, moving between red and yellow descriptions also changes the apparent petal shape. This is an E1 inference experiment. It does not test the effect of training with GAN-INT.

![Eight generated images above their nearest training crops](../reports/figures/nearest.png)

**Figure F.** For eight generated samples, the closest training crops had pixel RMSE between 0.176 and 0.266 on [0, 1]. None was an exact pixel copy. Eight examples and pixel distance alone cannot rule out memorization.

### 3.3 Discussion

**H1 predicted better alignment without worse FID.** Only the alignment part held for seed 42. The conditional model produced several convincing color changes, but FID was higher. E0's access to the reference classes, the different number of training batches and limited variation for some prompts complicate interpretation. CLIP supplies both the conditioning features and the alignment metric, so an independent judge is desirable.

**H2 predicts that E2 improves alignment over E1.** In the short E2 training check, mismatch rejection rose from 51.8% to 93.0% over five epochs. This measures training pairs. The hypothesis requires held-out CLIP scores from completed E2 runs.

**H3 predicts that E3 reduces FID relative to E2.** E3 completed five epochs with finite losses. Its generator loss includes two terms, which makes direct comparisons to the E2 generator loss misleading. Neither short run enters the FID comparison.

## 4. Related work

Goodfellow et al. [1] introduced adversarial training. DCGAN [2] provides the convolutional architecture used here. Conditional GANs [3] supply both networks with side information. Reed et al. [4] demonstrate matching-aware text synthesis on flowers and birds. This rebuild uses their mismatched negatives and embedding interpolation with a frozen CLIP encoder [5] in place of their character-based text model. Their flower examples provide a qualitative reference. A numerical ranking would require a common evaluation pipeline. StackGAN [10] uses a second stage for finer detail, while the single-stage model here keeps training feasible on an Apple M2 Pro.

## 5. Future work

Complete the remaining ten runs, then repeat the analysis. Add an unconditional control trained only on the same 82 classes to test the split effect. Quantify diversity within each prompt and check alignment with an independent encoder or blinded human judgments. Test higher resolution with a second stage. After E3, isolate the earlier DINOv3 discriminator idea in a separate experiment.

## 6. Conclusion

The rebuild produces recognizable 64×64 flowers and gives the user visible control over color. The first conditional run traded better image–caption agreement for worse FID and occasionally repeated the same flower. Weak rejection of incorrect real pairs gives a specific reason to test matching-aware training. Full E2 and E3 results are needed before choosing between the training objectives.

## Bibliography

1. Goodfellow et al. (2014). [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661). NeurIPS.
2. Radford, Metz and Chintala (2016). [Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434). ICLR.
3. Mirza and Osindero (2014). [Conditional Generative Adversarial Nets](https://arxiv.org/abs/1411.1784). arXiv.
4. Reed et al. (2016). [Generative Adversarial Text to Image Synthesis](https://proceedings.mlr.press/v48/reed16.html). ICML.
5. Radford et al. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). ICML.
6. Nilsback and Zisserman (2008). [Automated Flower Classification over a Large Number of Classes](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/). ICVGIP.
7. Reed et al. (2016). [Learning Deep Representations of Fine-Grained Visual Descriptions](https://arxiv.org/abs/1605.05395). CVPR.
8. Heusel et al. (2017). [GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium](https://arxiv.org/abs/1706.08500). NeurIPS.
9. Hessel et al. (2021). [CLIPScore](https://aclanthology.org/2021.emnlp-main.595/). EMNLP.
10. Zhang et al. (2017). [StackGAN](https://arxiv.org/abs/1612.03242). ICCV.
