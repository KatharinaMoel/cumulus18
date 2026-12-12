"""Urteile von der Artefakt-Seite „Wolkenbilder prüfen“ in review/label_review.csv für src.relabel umwandeln.

python -m src.meteo_review urteile.jsonl [review/artefakt/items.json]

urteile.jsonl: eine Zeile pro Bild, {"id": "img_00669", "data": {"verdict": ..., "correct_label": ..., "tags": [...], "note": ...}}
(so liefert der db_list-Export der Seite die Collection "urteile").

Abbildung auf die drei Urteile von src.relabel:
  label_ok                     -> label_ok
  model_ok                     -> label_wrong, correct_label = Vorhersage des Modells
  both_wrong + Klasse 0..6     -> label_wrong, correct_label = gewählte Klasse
  both_wrong ohne Klasse / -1  -> ambiguous (aus dem Training)
  ambiguous                    -> ambiguous
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from . import config


def convert(jsonl: Path, items_json: Path) -> pd.DataFrame:
    items = {it["id"]: it for it in json.loads(items_json.read_text())}
    rows = []
    for line in jsonl.read_text().splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        iid, d = doc["id"], doc.get("data") or {}
        v, it = d.get("verdict"), items.get(doc["id"])
        if not v or it is None:
            continue
        cl = d.get("correct_label")
        if v == "model_ok":
            verdict, correct = "label_wrong", it["pred"]
        elif v == "both_wrong" and cl is not None and 0 <= int(cl) < len(config.CLASSES):
            verdict, correct = "label_wrong", int(cl)
        elif v == "label_ok":
            verdict, correct = "label_ok", None
        else:
            verdict, correct = "ambiguous", None
        rows.append({"image_id": iid, "label": it["label"], "pred": it["pred"], "verdict": verdict,
                     "correct_label": correct, "urteil_seite": v,
                     "tags": "; ".join(d.get("tags") or []), "note": d.get("note") or ""})
    return pd.DataFrame(rows)


def main(jsonl, items_json="review/artefakt/items.json"):
    df = convert(Path(jsonl), Path(items_json))
    out = config.ROOT / "review" / "label_review.csv"
    df.to_csv(out, index=False)
    print(f"{out}: {len(df)} Urteile")
    print(df["urteil_seite"].value_counts().to_string())
    tags = Counter(t for ts in df["tags"] for t in ts.split("; ") if t)
    if tags:
        print("Merkmale:", dict(tags.most_common()))


if __name__ == "__main__":
    main(*sys.argv[1:])
