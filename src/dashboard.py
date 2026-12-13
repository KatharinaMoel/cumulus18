"""LightningChart-Dashboard für die Wolkenklassifikation (AI4Land-Hackathon).

Start:  set -a; . ./.env; set +a; python -m src.dashboard
        python -m src.dashboard --ohne-screenshots

Der Lizenzschlüssel kommt ausschließlich aus der Umgebungsvariable LIGHTNINGCHART_KEY.
Daten: outputs/dashboard/*.csv (erzeugt von src.dashboard_data).
Screenshots: LightningChart löst Browser-Downloads aus; das Skript holt sie aus
~/Downloads nach docs/dashboard/.
"""
import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATEN = ROOT / "outputs" / "dashboard"
BILDER = ROOT / "docs" / "dashboard"
DOWNLOADS = Path.home() / "Downloads"
PREFIX = "skyclass_"

# Wolkenstockwerk je Klasse -- VORLÄUFIG, noch nicht vom Team-Meteorologen bestätigt.
# tief (kühlt) = Blautöne, mittel = Grün, hoch (wärmt) = Rot/Orange, kein Stockwerk = Grau.
STOCKWERK = {
    "Clear": ("ohne", "#9e9e9e"),
    "Cb/Ns": ("tief", "#08306b"),
    "Cu":    ("tief", "#2171b5"),
    "Sc/As": ("tief", "#6baed6"),  # Sc tief, As mittel -> offen
    "St":    ("tief", "#4292c6"),
    "Ac/Cc": ("mittel", "#41ab5d"),  # Ac mittel, Cc hoch -> offen
    "Ci/Cs": ("hoch", "#e6550d"),
}
VORLAEUFIG = "Farben nach Wolkenstockwerk (vorläufig)"

SCHRITT_KURZ = ["ResNet18", "+DINOv2", "+phys.", "TTA", "TTA+phys.", "α=32"]


def lade_daten():
    noetig = ["klassen.csv", "konfusion_matrix.csv", "f1_je_klasse.csv",
              "embedding_umap.csv", "experimente.csv"]
    fehlt = [n for n in noetig if not (DATEN / n).exists()]
    if fehlt:
        sys.exit(f"Fehlende Dateien in {DATEN}: {fehlt}\n"
                 "Erst `python -m src.dashboard_data` ausführen.")
    return {
        "klassen": pd.read_csv(DATEN / "klassen.csv"),
        "konf": pd.read_csv(DATEN / "konfusion_matrix.csv", index_col=0),
        "f1": pd.read_csv(DATEN / "f1_je_klasse.csv"),
        "emb": pd.read_csv(DATEN / "embedding_umap.csv"),
        "exp": pd.read_csv(DATEN / "experimente.csv"),
    }


def kategorie_ticks(axis, labels, positionen):
    """Ersetzt Zahlen-Ticks durch Textmarken an festen Positionen."""
    axis.set_tick_strategy("Empty")
    for pos, text in zip(positionen, labels):
        tick = axis.add_custom_tick("major")
        tick.set_value(pos)
        tick.set_text(text)


def chart_experimente(db, exp):
    c = db.ChartXY(0, 0, title="1 · Experiment-Verlauf: Macro-F1 Schritt für Schritt")
    x = exp["schritt"].astype(float).tolist()
    cv = c.add_point_line_series()
    cv.set_name("CV-Macro-F1 (gruppiert)")
    cv.add(x, exp["cv_macro_f1_gruppiert"].tolist())
    cv.set_line_thickness(3)
    cv.set_point_size(10)

    lb = exp.dropna(subset=["validation_leaderboard"])
    p = c.add_point_series()
    p.set_name("Validation-Leaderboard 0,9377 (Platz 4)")
    p.add(lb["schritt"].astype(float).tolist(), lb["validation_leaderboard"].tolist())
    p.set_point_shape("star")
    p.set_point_size(22)
    p.set_point_color("#e6550d")

    xa, ya = c.get_default_x_axis(), c.get_default_y_axis()
    kategorie_ticks(xa, SCHRITT_KURZ, x)
    xa.set_interval(0.5, len(x) + 0.5)
    ya.set_interval(0.82, 0.95)
    ya.set_title("Macro-F1")
    return c


def chart_embedding(db, emb):
    c = db.ChartXY(1, 0, column_span=2,
                   title=f"2 · Embedding-Karte (UMAP, 1.381 Trainingsbilder) · ✕ = falsch klassifiziert · {VORLAEUFIG}")
    for kurz, (stock, farbe) in STOCKWERK.items():
        teil = emb[emb["label_kurz"] == kurz]
        s = c.add_point_series()
        s.set_name(f"{kurz} ({stock})")
        s.set_point_color(farbe)
        s.set_point_size(5)
        s.add(teil["x"].tolist(), teil["y"].tolist())

    falsch = emb[~emb["richtig"].astype(bool)]
    f = c.add_point_series()
    f.set_name(f"falsch klassifiziert ({len(falsch)})")
    f.set_point_shape("cross")
    f.set_point_size(11)
    f.set_point_color("#d62728")
    f.add(falsch["x"].tolist(), falsch["y"].tolist())
    c.get_default_x_axis().set_title("UMAP 1")
    c.get_default_y_axis().set_title("UMAP 2")
    return c


def chart_konfusion(db, konf):
    namen = list(konf.columns)
    n = len(namen)
    m = konf.to_numpy(dtype=float)
    anteil = m / m.sum(axis=1, keepdims=True)  # Zeile = wahre Klasse
    # data_order="columns": data[x][y]; x = vorhergesagt, y = wahr (oberste Zeile = erste Klasse)
    daten = [[anteil[n - 1 - y, x] for y in range(n)] for x in range(n)]

    c = db.ChartXY(0, 1, title="3 · Konfusionsmatrix (Anteil je wahrer Klasse) · Cu↔Sc/As, Ci/Cs↔Clear")
    h = c.add_heatmap_grid_series(columns=n, rows=n, data_order="columns")
    h.set_name("Anteil")
    h.set_start(0, 0)
    h.set_end(n - 1, n - 1)
    h.invalidate_intensity_values(daten)
    h.set_palette_coloring(
        steps=[
            {"value": 0.0, "color": "#ffffff", "label": "0 %"},
            {"value": 0.05, "color": "#fdd0a2", "label": "5 %"},
            {"value": 0.2, "color": "#f16913", "label": "20 %"},
            {"value": 1.0, "color": "#08306b", "label": "100 %"},
        ],
        look_up_property="value",
        interpolate=True,
    )
    xa, ya = c.get_default_x_axis(), c.get_default_y_axis()
    kategorie_ticks(xa, namen, range(n))
    kategorie_ticks(ya, namen, [n - 1 - i for i in range(n)])
    xa.set_interval(-0.5, n - 0.5)
    ya.set_interval(-0.5, n - 0.5)
    xa.set_title("vorhergesagt")
    ya.set_title("wahr")
    return c


def chart_verteilung(db, klassen):
    c = db.BarChart(1, 1, title="4 · Klassenverteilung: Training vs. Vorhersage val+test (in %)")
    train = klassen["train"] / klassen["train"].sum() * 100
    vorh = klassen["vorhersage_val_test"] / klassen["vorhersage_val_test"].sum() * 100
    c.set_data_grouped(
        klassen["kurz"].tolist(),
        [
            {"subCategory": f"Training (n={klassen['train'].sum()})",
             "values": train.round(1).tolist(), "color": "#6baed6"},
            {"subCategory": f"Vorhersage val+test (n={klassen['vorhersage_val_test'].sum()})",
             "values": vorh.round(1).tolist(), "color": "#e6550d"},
        ],
    )
    c.set_value_labels(enabled=True, precision=1, unit="%")
    return c


def chart_f1(db, f1):
    c = db.BarChart(2, 1, title=f"5 · F1 je Klasse · {VORLAEUFIG}")
    c.set_sorting("disabled")
    c.set_data([
        {"category": k, "value": round(float(v), 3), "color": STOCKWERK[k][1]}
        for k, v in zip(f1["kurz"], f1["f1"])
    ])
    c.set_value_labels(enabled=True, precision=2)
    return c


def hole_screenshots(seit, erwartet, warte_s=20):
    """Verschiebt neue skyclass_*.png aus ~/Downloads nach docs/dashboard/."""
    BILDER.mkdir(parents=True, exist_ok=True)
    gefunden = {}
    ende = time.time() + warte_s
    while time.time() < ende and len(gefunden) < erwartet:
        for p in DOWNLOADS.glob(f"{PREFIX}*.png"):
            if p.stat().st_mtime >= seit:
                name = re.sub(r" \(\d+\)(?=\.png$)", "", p.name)  # Chrome-Zusatz "(1)"
                gefunden[name] = p
        time.sleep(1)
    for name, p in gefunden.items():
        shutil.move(str(p), BILDER / name)
    return sorted(gefunden)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ohne-screenshots", action="store_true")
    args = ap.parse_args()

    key = os.environ.get("LIGHTNINGCHART_KEY", "").strip()
    if not key:
        # Getestet 13.12.2026: ohne Schlüssel zeigt der Browser nur
        # "License key validation failed: License key not supplied".
        sys.exit("LIGHTNINGCHART_KEY ist nicht gesetzt; ohne Lizenz rendert LightningChart nichts.\n"
                 "Setzen z. B. mit: set -a; . ./.env; set +a")

    import lightningchart as lc
    lc.set_license(key)

    d = lade_daten()
    db = lc.Dashboard(columns=3, rows=2, theme=lc.Themes.Light)
    charts = {
        "1_experimente": chart_experimente(db, d["exp"]),
        "2_embedding": chart_embedding(db, d["emb"]),
        "3_konfusion": chart_konfusion(db, d["konf"]),
        "4_verteilung": chart_verteilung(db, d["klassen"]),
        "5_f1": chart_f1(db, d["f1"]),
    }

    start = time.time()
    db.open(method="browser", live=True)
    print(f"Dashboard-URL: http://127.0.0.1:{db.instance.server_port}/?id={db.instance.id}")
    if not args.ohne_screenshots:
        time.sleep(4)  # Rendering abwarten
        for name, chart in charts.items():
            chart.save_to_file(f"{PREFIX}{name}", scale=2)
            time.sleep(0.5)
        db.save_to_file(f"{PREFIX}0_dashboard", scale=1.5)
        bilder = hole_screenshots(start, erwartet=len(charts) + 1)
        print(f"{len(bilder)} Screenshots in {BILDER.relative_to(ROOT)}: {bilder}")

    print("Dashboard läuft im Browser. Beenden mit Strg+C.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
