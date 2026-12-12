"""Embeddings mit vortrainiertem CNN berechnen und als .npy cachen.

python -m src.features                            # train, val, test mit config.BACKBONE
BACKBONE=dinov2_vits14 python -m src.features     # anderer Backbone
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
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
    elif name.startswith("dinov2_"):
        # Lädt Code + Gewichte von facebookresearch/dinov2 (GitHub), danach aus ~/.cache/torch/hub.
        # Ausgabe: CLS-Token, 384 Dim. bei vits14. 224 px = 16x16 Patches à 14 px.
        m = torch.hub.load("facebookresearch/dinov2", name)
    else:
        raise ValueError(name)
    return m.eval()


TF = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class ImgDS(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return TF(data.load_image(self.paths[i]))


@torch.no_grad()
def embed(paths, model, batch=64) -> np.ndarray:
    dl = DataLoader(ImgDS(paths), batch_size=batch, num_workers=8)
    return np.concatenate([model(x).numpy() for x in tqdm(dl)])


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
        print(f"== {tag}")
        model = build_backbone(tag)
        np.save(config.OUT_DIR / f"X_train_{tag}.npy", embed(tr["path"], model))
        for split, df in splits.items():
            np.save(config.OUT_DIR / f"X_{split}_{tag}.npy", embed(df["path"], model))
            print(f"{split}: {len(df)} Bilder")


if __name__ == "__main__":
    main()
