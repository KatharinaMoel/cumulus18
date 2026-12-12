"""Manifest laden; optionale Fisheye-Kreismaske."""
import numpy as np
import pandas as pd
from PIL import Image

from . import config


def load_split(split: str) -> pd.DataFrame:
    """split in {"train", "validation", "test"} -> DataFrame path, id, (label)."""
    m = pd.read_csv(config.MANIFEST)
    df = m[m["split"] == split].copy()
    df["path"] = [config.DATA_DIR / p for p in df["path"]]
    df = df.rename(columns={"image_id": "id"})
    if split == "train":
        df["label"] = df["label"].astype(int)
        return df[["path", "id", "label"]].reset_index(drop=True)
    return df[["path", "id"]].reset_index(drop=True)


def load_image(path) -> Image.Image:
    """RGBA -> RGB auf schwarzem Grund (Alpha = Fisheye-Maske)."""
    img = Image.open(path)
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (0, 0, 0))
        bg.paste(img, mask=img.split()[3])
        img = bg
    img = img.convert("RGB")
    return circular_mask(img) if config.USE_EXTRA_MASK else img


def circular_mask(img: Image.Image, shrink: float = 0.95) -> Image.Image:
    """Alles außerhalb des Fisheye-Kreises schwärzen (Ränder, Gebäude)."""
    a = np.asarray(img.convert("RGB")).copy()
    h, w = a.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    r = shrink * min(h, w) / 2
    a[(yy - h / 2) ** 2 + (xx - w / 2) ** 2 > r ** 2] = 0
    return Image.fromarray(a)
