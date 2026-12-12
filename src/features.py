"""Embeddings mit vortrainiertem CNN berechnen und als .npy cachen.

python -m src.features            # train, val, test
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

from . import config, data


def build_backbone():
    if config.BACKBONE == "resnet18":
        w = models.ResNet18_Weights.DEFAULT
        m = models.resnet18(weights=w)
        m.fc = torch.nn.Identity()
    elif config.BACKBONE == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT
        m = models.efficientnet_b0(weights=w)
        m.classifier = torch.nn.Identity()
    else:
        raise ValueError(config.BACKBONE)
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
    torch.set_num_threads(16)
    model = build_backbone()
    tag = config.BACKBONE
    tr = data.load_split("train")
    print(f"Train: {len(tr)} Bilder, Klassen:\n{tr['label'].value_counts()}")
    np.save(config.OUT_DIR / f"X_train_{tag}.npy", embed(tr["path"], model))
    tr.drop(columns="path").to_csv(config.OUT_DIR / "train_meta.csv", index=False)
    for split, name in [("val", "validation"), ("test", "test")]:
        df = data.load_split(name)
        np.save(config.OUT_DIR / f"X_{split}_{tag}.npy", embed(df["path"], model))
        df.drop(columns="path").to_csv(config.OUT_DIR / f"{split}_meta.csv", index=False)
        print(f"{split}: {len(df)} Bilder")


if __name__ == "__main__":
    main()
