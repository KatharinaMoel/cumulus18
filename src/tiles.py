"""Kachel-Embeddings: ein Embedding pro Bildausschnitt statt nur fürs ganze Bild.

python -m src.tiles                       # DINOv2 ViT-S/14, train/val/test
TILE_BACKBONE=resnet18 python -m src.tiles

Ausschnitte pro Bild (769 px Fisheye):
  - Mitte: zentrales Quadrat mit halber Kantenlänge (Zenit), auf 224 px skaliert
  - 4 Viertel: Bild um k·90° drehen, dann das linke obere Viertel nehmen. So liegt jedes Viertel
    gleich ausgerichtet (Horizont links oben). Der Mittelwert über die Viertel ändert sich bei
    90°-Drehungen des Bildes nicht.
Die Viertel haben doppelte Auflösung gegenüber dem ganzen Bild auf 224 px, das Netz sieht feinere
Textur (Cheng & Yu 2015: Kacheln schlagen das ganze Bild; ALGA-DenseNet: mehrere Skalen).

Gespeichert:
  outputs/T_{split}_{base}.npy        Rohdaten (N, 5, D): Mitte, Viertel 0–3
  outputs/X_{split}_{base}_tiles.npy  [Mitte, Mittel(Viertel), Max(Viertel)] -> 3·D Werte
  outputs/X_{split}_{base}_quads.npy  nur Mittel(Viertel) -> D Werte
Danach nutzbar über BACKBONE, z. B. "resnet18_rot4+dinov2_vits14_rot4+phys+dinov2_vits14_tiles".
"""
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from . import config, data
from .features import TF, build_backbone, rotate

N_TILES = 5


def tiles(img):
    """Liste von 5 PIL-Ausschnitten: Mitte, dann 4 gleich ausgerichtete Viertel."""
    w, h = img.size
    out = [img.crop((w // 4, h // 4, w - w // 4, h - h // 4))]
    for k in range(4):
        out.append(rotate(img, 90 * k).crop((0, 0, w // 2, h // 2)))
    return out


class TileDS(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return torch.stack([TF(t) for t in tiles(data.load_image(self.paths[i]))])


WORKERS = int(os.environ.get("TILE_WORKERS", 2))   # wenig RAM: Lauf am 12.12. hängte mit 8 Workern den PC auf
THREADS = int(os.environ.get("TILE_THREADS", 8))
CHUNK = 128  # Bilder pro Zwischenstand; nach Abbruch geht es beim letzten fertigen Stück weiter


@torch.no_grad()
def embed_tiles(paths, model, batch=8, cache: str | None = None) -> np.ndarray:
    paths = list(paths)
    out = []
    for start in range(0, len(paths), CHUNK):
        f = config.OUT_DIR / "tiles_cache" / f"{cache}_{start:05d}.npy" if cache else None
        if f is not None and f.exists():
            out.append(np.load(f))
            continue
        part = []
        dl = DataLoader(TileDS(paths[start:start + CHUNK]), batch_size=batch, num_workers=WORKERS)
        for x in tqdm(dl, desc=f"tiles {start}/{len(paths)}"):
            b = x.shape[0]
            part.append(model(x.flatten(0, 1)).numpy().reshape(b, N_TILES, -1))
        part = np.concatenate(part)
        if f is not None:
            f.parent.mkdir(exist_ok=True)
            np.save(f, part)
        out.append(part)
    return np.concatenate(out)


def aggregate(T: np.ndarray) -> dict[str, np.ndarray]:
    q = T[:, 1:]
    return {"tiles": np.hstack([T[:, 0], q.mean(1), q.max(1)]), "quads": q.mean(1)}


def main():
    torch.set_num_threads(THREADS)
    base = os.environ.get("TILE_BACKBONE", "dinov2_vits14")
    model = build_backbone(base)
    for split, name in [("train", "train"), ("val", "validation"), ("test", "test")]:
        df = data.load_split(name)
        T = embed_tiles(df["path"], model, cache=f"{split}_{base}")
        np.save(config.OUT_DIR / f"T_{split}_{base}.npy", T)
        for kind, X in aggregate(T).items():
            np.save(config.OUT_DIR / f"X_{split}_{base}_{kind}.npy", X)
        print(f"{split}: {T.shape}")


if __name__ == "__main__":
    main()
