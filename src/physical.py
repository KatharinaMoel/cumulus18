"""Physikalisch motivierte Bildmerkmale (ohne neuronales Netz).

python -m src.physical            # schreibt outputs/X_{train,val,test}_phys.npy
BACKBONE=resnet18+dinov2_vits14+phys python -m src.train

Idee (Literatur: Heinle et al. 2010, AMT; Cheng & Yu 2015, AMT - siehe docs/RESEARCH.md):
- Klarer Himmel streut blau, Wolken sind weiß/grau -> Blau-Rot-Verhältnis trennt Wolke/Himmel.
- Cumulus = einzelne Haufen mit Lücken, Stratocumulus = zusammenhängende Decke
  -> Bedeckungsgrad und Anzahl/Größe zusammenhängender Wolkenflächen.
- Cirrus = dünn, faserig -> feine Textur, schwacher Kontrast, Aufhellung statt Blau.
- Stratus = gleichmäßig grau -> geringe Helligkeitsvarianz; Cb/Ns -> sehr dunkel.
Alle Größen nur innerhalb des Fisheye-Kreises (Alpha-Kanal).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage

from . import config, data

SIZE = 256                                  # Rechnen auf verkleinertem Bild reicht für Statistiken
NBR_THRESHOLDS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)  # Wolke, wenn (B-R)/(B+R) darunter liegt


def _load(path):
    img = Image.open(path).convert("RGBA").resize((SIZE, SIZE), Image.BILINEAR)
    a = np.asarray(img).astype(np.float32)
    return a[..., :3], a[..., 3] > 127


def _stats(v):
    if v.size == 0:
        return [0.0] * 6
    q = np.quantile(v, [0.1, 0.5, 0.9])
    return [float(v.mean()), float(v.std()), *map(float, q), float(((v - v.mean()) ** 3).mean() / (v.std() ** 3 + 1e-6))]


def features(path) -> np.ndarray:
    rgb, mask = _load(path)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = rgb.mean(-1)
    nbr = (B - R) / (B + R + 1e-6)           # normiertes Blau-Rot-Verhältnis: hoch = blauer Himmel
    sat = rgb.max(-1) - rgb.min(-1)           # einfache Sättigung: Wolken sind unbunt

    h, w = mask.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    zen, mid, hor = mask & (r < 0.4), mask & (r >= 0.4) & (r < 0.75), mask & (r >= 0.75)

    f = []
    # Farbe & Helligkeit im ganzen Kreis
    for ch in (R, G, B, gray, nbr, sat, R - B):
        f += _stats(ch[mask])
    # Zenit vs. Horizont (Cirrus-Aufhellung, Dunst, Wolken am Rand)
    for ring in (zen, mid, hor):
        f += [float(gray[ring].mean()), float(nbr[ring].mean()), float(sat[ring].mean())]
    f += [float(gray[zen].mean() - gray[hor].mean()), float(nbr[zen].mean() - nbr[hor].mean())]
    # Sonne / Überbelichtung
    f += [float((gray[mask] > 245).mean()), float((gray[mask] > 220).mean())]
    # Bedeckungsgrad und Struktur der Wolkenflächen bei mehreren Schwellen
    n_pix = mask.sum()
    for t in NBR_THRESHOLDS:
        cloud = mask & (nbr < t)
        cover = cloud.sum() / n_pix
        lab, n = ndimage.label(cloud)
        sizes = np.bincount(lab.ravel())[1:] if n else np.array([0])
        sizes = sizes[sizes >= 4] if (sizes >= 4).any() else np.array([0])
        sky = mask & ~cloud
        lab_s, n_s = ndimage.label(sky)
        f += [float(cover), float(np.log1p(len(sizes))), float(sizes.max() / n_pix),
              float(np.log1p(sizes.mean())), float(np.log1p(n_s))]
    # Textur: Kanten (scharf = Cumulus, weich/faserig = Cirrus/Stratus), mehrere Maßstäbe
    g = np.where(mask, gray, gray[mask].mean())
    for sigma in (1, 3):
        gs = ndimage.gaussian_filter(g, sigma)
        mag = np.hypot(ndimage.sobel(gs, 0), ndimage.sobel(gs, 1))[mask]
        lap = np.abs(ndimage.laplace(gs))[mask]
        f += [float(mag.mean()), float(mag.std()), float(np.quantile(mag, 0.9)), float(lap.mean())]
    loc_std = np.sqrt(np.maximum(ndimage.uniform_filter(g ** 2, 9) - ndimage.uniform_filter(g, 9) ** 2, 0))[mask]
    f += [float(loc_std.mean()), float(loc_std.std())]
    return np.asarray(f, dtype=np.float32)


def embed(paths, workers: int) -> np.ndarray:
    with ProcessPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(features, list(paths), chunksize=16)))


def main(workers: int = 4):
    for split, name in [("train", "train"), ("val", "validation"), ("test", "test")]:
        df = data.load_split(name)
        X = embed(df["path"], workers)
        np.save(config.OUT_DIR / f"X_{split}_phys.npy", X)
        print(f"{split}: {X.shape}")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
