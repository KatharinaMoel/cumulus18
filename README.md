# cumulus18 – Cloud-type classification from all-sky camera images

Our team's entry to the **TU Berlin Machine Learning Hackathon (12 Dec 2026)**. We classify 180° fisheye
photos from a ground-based sky camera into **7 cloud types**. The metric is **macro-F1**, so every class
counts the same, however rare it is. The whole pipeline is CPU-only: frozen pretrained vision models,
hand-crafted sky physics features and a simple linear classifier.

> Deutsche Fassung mit allen Details: [`README.de.md`](README.de.md) ·
> Retrospective (task, approach, lessons, other teams): **[`OVERVIEW.md`](OVERVIEW.md)**

[![Cover slide: Which cloud is that? And can we trust our own numbers?](docs/slides/01-cover.png)](OVERVIEW.md#the-5-minute-tour)

**New here? Take the [5-minute tour in 13 slides](OVERVIEW.md#the-5-minute-tour).**

## Result

| Measure | Macro-F1 |
|---|---|
| Our grouped 5-fold cross-validation (best model, mean of 3 seeds) | ≈ 0.92 |
| Public validation leaderboard (175 images) | 0.9588 (CPU pipeline) · 97.55 % (teammate's GPU pipeline, see [`OVERVIEW.md`](OVERVIEW.md#a-second-pipeline-on-a-laptop-gpu)) |
| **Final leaderboard (unseen test data)** | **90.08 %**, rank 8 of 14 teams (winner: 93.08 %) |

The final score matched our own cross-validation much better than the small public leaderboard.
Why that matters: see [`OVERVIEW.md`](OVERVIEW.md#validation-leaderboard-vs-final-result).

## Approach in four steps

1. **Frozen embeddings:** ResNet18 (ImageNet) and DINOv2 ViT-S/14 (self-supervised) turn each image into
   feature vectors. Each image is seen in 4 rotations, and the embeddings are averaged, because the sky has no "up".
   The networks also see each image quadrant separately, at twice the resolution, to catch fine texture such as cirrus and altocumulus.
2. **Physical sky features:** 95 values without a neural network: blue/red ratio, cloud cover, number
   and size of cloud patches, texture, for zenith, middle and horizon.
3. **Classifier:** standardised features → soft vote of class-balanced logistic regression
   (`alpha=32`) and an RBF SVM.
4. **Honest validation:** `StratifiedGroupKFold` over KMeans "pseudo-days", because images from the same day look alike
   and the data carries no dates.

## Tech stack

- **Language & data:** Python 3.15, NumPy, pandas, Pillow
- **Deep learning (feature extraction only):** PyTorch, torchvision (ResNet18), DINOv2 via `torch.hub`
- **Classical ML:** scikit-learn: logistic regression, SVM, soft voting, `StratifiedGroupKFold`, KMeans
- **Analysis & visualisation:** matplotlib, UMAP (`umap-learn`), LightningChart Python / Dashtera dashboard,
  an HTML error gallery for expert review
- **Workflow:** several parallel AI coding agents (Claude Code), each on its own branch or worktree, with an independent second-model review of code and numbers
- **Domain input:** a meteorologist reviewed the model's most confident errors (label noise, look-alike clouds)

## Quickstart

```bash
uv venv .venv && source .venv/bin/activate
uv pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

The dataset is **not** part of this repo. `skyclass_starter.ipynb` downloads it into `data/`.

```bash
python -m src.features   # embeddings per backbone → outputs/X_*.npy
python -m src.physical   # physical sky features
python -m src.tiles                         # DINOv2 quadrant embeddings
TILE_BACKBONE=resnet18 python -m src.tiles  # ResNet18 quadrant embeddings
python -m src.train      # grouped 5-fold CV, logs to outputs/experiments.csv
python -m src.predict    # fit on all training data → outputs/submission_<backbone>_vote.csv
```

Variants are selected via environment variables, e.g. `BACKBONE=resnet18 CLF=logreg ALPHA=2 python -m src.train`
(`CLF=vote` is the default soft vote, `CLF=logreg` logistic regression only).

## Repository layout

```
src/        pipeline: features, physical features, tiles/quadrants, CV, training, prediction,
            experiments (self-training, relabelling, late-fusion ensemble), dashboard data
outputs/    metrics, comparison tables (*_compare.csv), embeddings (.npy), submissions
docs/       literature review (RESEARCH.md), meteorologist findings, pitch PDF and slides, dashboard image
```

## License

Code under the MIT License, see [`LICENSE`](LICENSE). The hackathon dataset is not part of this repo and not covered by it.
