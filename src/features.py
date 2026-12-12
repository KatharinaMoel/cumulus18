"""Embeddings mit vortrainiertem CNN berechnen und als .npy cachen.

python -m src.features                            # train, val, test mit config.BACKBONE
BACKBONE=dinov2_vits14 python -m src.features     # anderer Backbone
BACKBONE=dinov2_vits14_rot4 python -m src.features  # Rotations-TTA: Mittel über 4 Drehungen

Zusatz "_rotN" am Tag: Embedding = Mittelwert über N gleichmäßige Drehungen um die Bildmitte
(Fisheye-Kreis zentriert). Vielfache von 90° sind verlustfrei (Pixel-Transposition), andere
Winkel werden bilinear gedreht, der Rand bleibt schwarz wie die Fisheye-Maske.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm

from . import config, data


def build_backbone(name: str):
    if name == "resnet18":
        w = models.ResNet18_Weights.DEFAULT
        m = models.resnet18(weights=w)
        m.fc = torch.nn.Identity()
    elif name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT
        m = models.efficientnet_b0(weights=w)
        m.classifier = torch.nn.Identity()
    elif name == "convnext_small":
        w = models.ConvNeXt_Small_Weights.DEFAULT
        m = models.convnext_small(weights=w)
        m.classifier[2] = torch.nn.Identity()  # LayerNorm + Flatten bleiben, 768 Werte
    elif name.endswith("_pstat") and name.startswith("dinov2_"):
        # Patch-Statistik (Idee aus dem Team18-Ansatz): Mittel + Std der Patch-Tokens im Himmelskreis
        m = PatchStat(torch.hub.load("facebookresearch/dinov2", name.removesuffix("_pstat")))
    elif name.startswith("dinov2_"):
        # Lädt Code + Gewichte von facebookresearch/dinov2 (GitHub), danach aus ~/.cache/torch/hub.
        # Ausgabe: CLS-Token, 384 Dim. bei vits14. 224 px = 16x16 Patches à 14 px.
        m = torch.hub.load("facebookresearch/dinov2", name)
    else:
        raise ValueError(name)
    return m.eval()


class PatchStat(torch.nn.Module):
    """Mittel und Standardabweichung der normierten Patch-Tokens, nur Patches im Fisheye-Kreis."""

    def __init__(self, vit):
        super().__init__()
        self.vit = vit

    def forward(self, x):
        t = self.vit.forward_features(x)["x_norm_patchtokens"]  # (B, N, D)
        g = int(t.shape[1] ** 0.5)
        c = (torch.arange(g) + 0.5) / g - 0.5
        inside = ((c[:, None] ** 2 + c[None, :] ** 2) <= 0.25).flatten()  # Kreis mit Radius 1/2 Bildbreite
        t = t[:, inside]
        return torch.cat([t.mean(1), t.std(1)], dim=1)


TF = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def parse_tag(tag: str) -> tuple[str, int]:
    """"dinov2_vits14_rot4" -> ("dinov2_vits14", 4); ohne Zusatz -> (tag, 1)."""
    base, sep, n = tag.rpartition("_rot")
    return (base, int(n)) if sep and n.isdigit() else (tag, 1)


_TRANSPOSE = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_270}


def rotate(img: Image.Image, angle: float) -> Image.Image:
    a = angle % 360
    if a == 0:
        return img
    if a in _TRANSPOSE:
        return img.transpose(_TRANSPOSE[a])
    return img.rotate(a, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))


class ImgDS(Dataset):
    def __init__(self, paths, angle: float = 0.0):
        self.paths = list(paths)
        self.angle = angle

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return TF(rotate(data.load_image(self.paths[i]), self.angle))


@torch.no_grad()
def embed(paths, model, n_rot: int = 1, batch=64) -> np.ndarray:
    """Embeddings, bei n_rot > 1 gemittelt über n_rot gleichmäßige Drehungen."""
    out = 0
    for k in range(n_rot):
        dl = DataLoader(ImgDS(paths, 360 * k / n_rot), batch_size=batch, num_workers=8)
        out = out + np.concatenate([model(x).numpy() for x in tqdm(dl, desc=f"rot {k + 1}/{n_rot}")])
    return out / n_rot


def main():
    """Jeden Teil von config.BACKBONE ("a+b") einzeln einbetten; train/predict hängen sie zusammen."""
    torch.set_num_threads(16)
    tr = data.load_split("train")
    print(f"Train: {len(tr)} Bilder, Klassen:\n{tr['label'].value_counts()}")
    tr.drop(columns="path").to_csv(config.OUT_DIR / "train_meta.csv", index=False)
    splits = {"val": data.load_split("validation"), "test": data.load_split("test")}
    for split, df in splits.items():
        df.drop(columns="path").to_csv(config.OUT_DIR / f"{split}_meta.csv", index=False)
    for tag in config.BACKBONE.split("+"):
        if tag == "phys":  # keine Netz-Embeddings, kommen aus src/physical.py
            print("== phys: übersprungen, erzeugen mit python -m src.physical")
            continue
        print(f"== {tag}")
        base, n_rot = parse_tag(tag)
        model = build_backbone(base)
        np.save(config.OUT_DIR / f"X_train_{tag}.npy", embed(tr["path"], model, n_rot))
        for split, df in splits.items():
            np.save(config.OUT_DIR / f"X_{split}_{tag}.npy", embed(df["path"], model, n_rot))
            print(f"{split}: {len(df)} Bilder")


if __name__ == "__main__":
    main()
