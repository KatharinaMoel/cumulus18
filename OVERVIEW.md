# cumulus18 – Retrospective

What the task was, how we approached it, what worked, what did not, and what other teams did.
Written after the TU Berlin Machine Learning Hackathon on 12 December 2026.

## The 5-minute tour

The slides from our pitch, updated after the final ranking ([PDF](docs/pitch_cumulus18.pdf)). Scroll through them for the overview. The sections below have the details.

**The question.** Which of 7 cloud types does a sky photo show, and can we trust our own numbers? Final score on unseen data: 90.08 %, rank 8 of 14.

![01-cover](docs/slides/01-cover.png)

**Why it matters.** High thin clouds warm the climate, low thick clouds cool it. A ground camera can tell them apart automatically.

![02-why](docs/slides/02-why.png)

**The data.** 1,381 labelled fisheye photos in 7 classes, from 491 down to 60 photos per class. Macro-F1 counts every class the same, and the test uses other days.

![03-data](docs/slides/03-data.png)

**Pipeline 1, CPU only.** Two frozen pretrained networks (ResNet18, DINOv2) describe each photo, turned 4 times and seen quarter by quarter. 95 physics measurements are added, and a simple, strongly regularised classifier decides.

![04-approach](docs/slides/04-approach.png)

**What we tried.** Each step was measured with the same grouped cross-validation: 83.4 → 91.0 %. The validation leaderboard went 93.8 → 95.9 %.

![05-experiments](docs/slides/05-experiments.png)

**Pipeline 2, laptop GPU.** A teammate fine-tuned DINOv2 and ConvNeXt and let three models vote: 97.55 % on the validation leaderboard.

![06-gpu-pipeline](docs/slides/06-gpu-pipeline.png)

**Can we trust our check?** Our pseudo-days grouped by cloud type rather than by day, and the 175-photo leaderboard has about ±3 points of chance.

![07-honest-check](docs/slides/07-honest-check.png)

**Why the model decides.** Most mistakes are between look-alike clouds (stratocumulus vs. stratus or cumulus). Our meteorologist found 9 wrong labels among 40 checked errors.

![08-explain](docs/slides/08-explain.png)

**The story on one board.** Embedding map, confusion matrix, score per step, F1 per class and class counts, built in Dashtera.

![09-dashboard](docs/slides/09-dashboard.png)

**Our path in one table.** Each problem, what we did about it and what it gave.

![10-our-path](docs/slides/10-our-path.png)

**The final result.** On unseen data every team dropped. Our own check (≈92 %) was much closer to the final score (≈90 %) than the leaderboard (96–98 %). Officially: 90.08 %, rank 8 of 14.

![11-final-result](docs/slides/11-final-result.png)

**Ideas from other teams.** Bigger frozen backbones with 8 views, ablations that break the model on purpose, raindrops as a failure mode, and filtering sun glare.

![12-other-teams](docs/slides/12-other-teams.png)

**What's next.** Thin cirrus, real dates for fair testing, better labels and a split of the mixed class.

![13-whats-next](docs/slides/13-whats-next.png)

---

## The task

- **Data:** circular 180° fisheye photos from a ground-based sky camera (Lichttechnik group, TU Berlin).
  1,381 labelled training images, 175 validation and 177 test images without labels.
- **Goal:** assign one of 7 cloud classes: clear sky · cumulonimbus/nimbostratus · cumulus ·
  stratocumulus/altostratus · stratus · cirrostratus/cirrus · altocumulus/cirrocumulus.
- **Metric:** macro-F1. The classes are very unequal (491 vs. 60 training images), but each one counts the same.
- **Format:** about 5 hours of hacking, a live validation leaderboard (only the best of the last 10 uploads counted), and pitches by the top 5.
  The final ranking was computed afterwards on **unseen data**.

## Our approach

GPUs were offered to all teams, but we did not set one up in time. We therefore built a **CPU-only pipeline** on a laptop: frozen pretrained networks produce the features, and a small classifier decides.
Every step was measured with the same grouped cross-validation (CV).

| Step | Own CV (macro-F1, mean of 3 seeds) | Validation leaderboard |
|---|---|---|
| ResNet18 embeddings + logistic regression | 83.4 % | – |
| + DINOv2 ViT-S/14 as a second backbone | 88.0 % | – |
| + physical sky features + 4-fold rotation averaging | 89.9 % | – |
| + stronger regularisation (`alpha=32`) | 90.5 % | 93.8 % |
| + DINOv2 on each quadrant (twice the resolution) | 91.0 % | 95.5 % |
| + ResNet18 quadrants | within noise | 95.7 % |
| + soft vote of logistic regression and SVM | ≈ 91.6–91.8 % (+0.5, within noise) | **95.9 %** (0.9588) |

Sources: `outputs/*_compare.csv`, `outputs/experiments.csv`, `docs/pitch_cumulus18.pdf`.

### A second pipeline on a laptop GPU

A teammate built a second pipeline in parallel, using PyTorch, timm and scikit-learn on an NVIDIA RTX 4060 laptop GPU (8 GB).
It uses the RGBA alpha channel to find the valid sky circle, keeps the full hemisphere, and augments with rotations and reflections.
The final submission averages the class probabilities of three models:

| Model (weight) | Setup | Internal macro-F1 (5-fold OOF) |
|---|---|---|
| Fine-tuned DINOv2-Base, ViT-B/14 (50 %) | 224 px · 4 warm-up epochs with frozen backbone, then the last 4 transformer blocks fine-tuned for up to 18 epochs · CLS + masked patch features · differential learning rates, mixed precision · 8-way dihedral TTA | 94.48 % |
| Fine-tuned ConvNeXt-Small (25 %) | 288 px · rotation/reflection augmentation · 8-way TTA | 92.94 % |
| Frozen high-resolution fusion (25 %) | ConvNeXt-Small embeddings at 384 px + DINOv2-Base masked patch std features at 378 px · 4 rotations · linear classifier | 93.38 % (similarity-grouped CV: 92.23 %) |

Path on the validation leaderboard: ResNet18 baseline 89.25 % → frozen DINOv2 with rotations 92.70 % → fine-tuned DINOv2 95.02 %
→ three-way ensemble **97.55 %** (4th place on the validation leaderboard at that time). The ensemble's internal 5-fold OOF macro-F1 was 94.56 %.
Its predictions are in `outputs/ens_3way_50_25_25_arith.csv`. The training code and checkpoints live in the teammate's own environment, not in this repo.
The teammate also tried several resolutions, class weighting, SVM, logistic regression, cosine-weighted KNN and 221 hand-crafted physical and texture features.

### What helped

- **A second, different backbone** (self-supervised DINOv2 next to the ImageNet CNN): the biggest single gain, about +4.6 points.
- **Rotation averaging:** fisheye sky images have no preferred direction. Averaging 4 rotations reduced noise (+1.6 points, smaller spread).
- **Looking closer:** quadrant embeddings at double resolution helped with fine textures (cumulus, cirrus, altocumulus).
- **Strong regularisation and class weights** for the rare classes.
- **Physical features** helped mainly where they should: counting cloud patches raised cumulus from 77 to 81 % and altocumulus from 82 to 86 %.

### What did not help (measured, no gain beyond noise)

- Self-training with pseudo-labels on the unlabelled images
- Tiles (centre + mean + max) instead of quadrants · SVM alone · `alpha` between 8 and 128
- DINOv2 ViT-B/14 instead of ViT-S/14 (0.919 vs. 0.918)
- Per-class threshold tuning
- Correcting the 9 labels our meteorologist marked as wrong (0.9176 vs. 0.9183)
- A sun-glare feature: glare did not raise the error rate in our data (8.7 % vs. 9.0 %)

## Hurdles

- **No dates in the data.** Photos of one day look alike, and the official split separates days. We built "pseudo-days"
  with KMeans on embeddings. Later we found that these groups largely followed the cloud type (81 % of images shared
  their group's main type, against 36 % by chance). So our CV was not a perfect copy of the real test either.
- **A tiny leaderboard.** With 175 images, one image moves macro-F1 noticeably. We estimated the spread at about ±2.5–3 points.
- **A mixed class.** "Stratocumulus / altostratus" joins a low and a mid-level cloud type. Most confusions sit around it:
  Sc → St, Sc → Cu, Sc → Ac.
- **Label noise.** Of the 40 most confident errors our meteorologist reviewed, 22 were model errors, 9 were wrong labels and 9 were borderline cases.
  Confident learning estimated about 2 % suspicious labels.
- **Compute.** We stayed on CPU and did not use the offered GPUs. Running too many data-loader workers froze the laptop once.

## Validation leaderboard vs. final result

| | Macro-F1 |
|---|---|
| Our grouped CV, best CPU model | ≈ 0.92 |
| Validation leaderboard | 95.9 % (CPU) · 97.55 % (GPU blend) |
| **Final leaderboard, unseen data** | **90.08 %**, rank 8 of 14 |

- The **final score was close to our own CV and far below the validation leaderboard.** Every team dropped, and many
  final scores ended up close together. The winning team had 93.08 %. Ranks 4 to 13 lay between 89.5 % and 91.8 %.
  We finished at **rank 8 of 14 teams with 90.08 %**, 0.13 points ahead of rank 9 and 0.71 points behind rank 5.
- **Our best final score came from an earlier submission (around 17:14).** Based on the timeline below, that was most likely
  the CPU soft-vote model (validation 0.9588, CV ≈ 0.92). This attribution is not confirmed by an official list.
  The later submissions looked better on the validation leaderboard, but they did not score better on the final data.

  | Time (CET, 12 Dec) | Event | Source |
  |---|---|---|
  | before 16:58 | CPU model, both quadrant blocks, logistic regression: validation **95.71 %** | score reported in the team chat |
  | 17:15 | soft-vote submission file written (`…+resnet18_quads_vote.csv`) | file time |
  | before 17:15:15 | CPU soft vote: validation **95.88 %**, new best | score reported in the team chat |
  | 17:16 | commit `5d5d18e` "Standard: beide Quadranten + Soft-Voting (Leaderboard 0,9588)" | git |
  | from ≈ 17:34 | teammate's GPU pipeline appears, its 3-way blend file is written at 17:41 | chat, file time |
  | 18:11 | GPU blend: validation **97.55 %** | score reported in the team chat |

  The only new best score between 16:58 and 17:15 was the CPU soft vote. The GPU pipeline only appeared about
  15 minutes later. Not excluded: a submission in that window that did not beat the validation best and so was never reported.
- **Our reading of why:** we picked submissions by their score on 175 images. That fits the selection to the
  validation split, which is overfitting to the leaderboard. On top of that, the final data came from other days.
  Gains that our CV showed as noise (< 1.5 points) were not real gains.

## What other teams did

These notes come from the final pitches. Teams are anonymised.

- **Frozen features and a fine-tuned blend (the winning team, 93.08 %).** It used frozen DINOv2-base (224 px) and ConvNeXt-base (288 px) features with a
  class-balanced logistic regression. It trained on 8 rotated/flipped views and averaged 8 predictions, which gave 92.5 % CV.
  The team then blended its model (65 %) with an end-to-end fine-tuned DINOv2-small (35 %, 5 folds × 12 epochs) and chose the weights
  on out-of-fold predictions. Validation went from 96.0 % to 96.2 %. Their lessons: larger models, 448 px images on an H100 and
  pseudo-labelling did not beat the simpler model, and two different approaches combined beat either alone. This is close to our
  own path. The main differences were larger backbones and the full dihedral group of 8 views instead of our 4 rotations.
- **Explainability with ablations (rank 5, 90.79 %).** One team had an EfficientNetV2-M in its final blend. It showed where the model looks and
  tested what the model relies on:
  - Original images: 92.4 % macro-F1. Without colour: 87.7 %. With blurred texture: 74.8 %. With shuffled layout: 66.7 %.
    So **layout and texture matter more than colour**.
  - Revealing the model's top 10 % of sky regions restored 69 % of its confidence.
  - A weak spot: raindrops on the lens look like storms. Real raindrops on a stratus photo raised the predicted
    storm probability from 7 % to 37.6 %.
- **Pre-filtering the images.** One team filtered the photos before training to reduce the effect of sun glare.
- **Label errors.** Several teams noticed wrongly labelled images. The professor's view: label noise is normal in
  geodata. It is worth noting, but it does not change the machine-learning task much.

## Lessons learned

1. **Trust a grouped CV over a small leaderboard.** If a gain shows up only on the leaderboard and stays within CV noise, it is a warning sign, not progress.
2. **Choose the final submission by CV, not by the leaderboard.** Do so before the last hour.
3. **Plan GPU time early.** The strongest teams combined frozen features with fine-tuned networks. Ensembles of *different*
   architectures helped more than bigger single models.
4. **Use the symmetry.** All-sky images allow rotations and flips: use 8 dihedral views, not just 4 rotations.
5. **Test robustness explicitly.** Raindrops, glare and the fisheye edge are real failure modes. Ablations, like those of the
   explainability team, show them better than an accuracy number.
6. **Domain experts pay off for explanation more than for the score.** Our meteorologist's review explained the errors.
   Retraining with the corrected labels did not change the score.
7. **Running parallel AI agents works, but it needs one integration point.** One session alone committed and merged. A second model independently checked the code and the numbers.

Open ideas are tracked as GitHub issues #1–#9: overfitting and independent test data, label errors, mirroring,
cirrus vs. clear sky, fisheye edge, raindrops, backbones and ensembles, the mixed Sc/As class, data and licence questions.
