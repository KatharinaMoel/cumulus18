"""Eine Submission-CSV hochladen und den Validierungswert in outputs/leaderboard.csv eintragen.

python -m src.submit outputs/submission_resnet18_rot4+dinov2_vits14_rot4.csv --note "ResNet18+DINOv2 rot4-TTA, CV 0,896"
python -m src.submit outputs/submission_resnet18.csv --dry-run    # nur prüfen, nichts hochladen

Jeder erfolgreiche Upload zählt als eine der Abgaben (gewertet: beste der letzten 10).
Das Team-Passwort kommt aus der Umgebungsvariable TEAM_PASSWORD oder aus der lokalen .env.
"""
import argparse
import hashlib
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from . import config

APP_URL = "https://tu-berlin-ml-hackathon.vercel.app"  # wie im Starter-Notebook
LEADERBOARD = config.OUT_DIR / "leaderboard.csv"
N_ROWS = 175 + 177  # validation + test


def team_password() -> str:
    pw = os.environ.get("TEAM_PASSWORD", "")
    env = config.ROOT / ".env"
    if not pw and env.exists():
        for line in env.read_text().splitlines():
            key, _, val = line.partition("=")
            if key.strip() == "TEAM_PASSWORD":
                pw = val.strip().strip('"').strip("'")
    if not pw:
        sys.exit("TEAM_PASSWORD fehlt: als Umgebungsvariable setzen oder in .env eintragen.")
    return pw


def check(df: pd.DataFrame) -> None:
    """Dieselben Prüfungen wie predict.py plus Wertebereich, bevor eine Abgabe verbraucht wird."""
    errs = []
    if list(df.columns) != [config.SUB_ID_COL, config.SUB_PRED_COL]:
        errs.append(f"Spalten {list(df.columns)}, erwartet {[config.SUB_ID_COL, config.SUB_PRED_COL]}")
    else:
        if len(df) != N_ROWS:
            errs.append(f"{len(df)} Zeilen, erwartet {N_ROWS}")
        if not df[config.SUB_ID_COL].is_unique:
            errs.append("doppelte image_id")
        if not df[config.SUB_PRED_COL].isin(list(config.CLASSES)).all():
            errs.append("Vorhersagen außerhalb 0-6")
        sample = config.DATA_DIR / "sample_submission.csv"
        if sample.exists() and set(pd.read_csv(sample)[config.SUB_ID_COL]) != set(df[config.SUB_ID_COL]):
            errs.append("IDs weichen von data/sample_submission.csv ab")
    if errs:
        sys.exit("Submission ungültig: " + "; ".join(errs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--note", default="", help="kurze Beschreibung für leaderboard.csv")
    ap.add_argument("--dry-run", action="store_true", help="nur prüfen, nichts hochladen")
    ap.add_argument("--yes", action="store_true", help="ohne Rückfrage hochladen")
    ap.add_argument("--force", action="store_true", help="auch hochladen, wenn dieselbe Datei schon eingetragen ist")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    check(df)
    digest = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:12]
    counts = df[config.SUB_PRED_COL].map(config.CLASSES).value_counts().to_dict()
    print(f"{a.csv}: {len(df)} Zeilen, gültig, sha256 {digest}\nVerteilung: {counts}")

    board = pd.read_csv(LEADERBOARD) if LEADERBOARD.exists() else pd.DataFrame()
    if len(board):
        print(f"Bisher eingetragen: {len(board)} Abgaben, beste Validierung {board['validation_macro_f1'].max():.4f}")
        if digest in set(board["sha256"]) and not a.force:
            sys.exit("Genau diese Vorhersagen sind schon hochgeladen (siehe leaderboard.csv). Abbruch, --force zum Erzwingen.")
    if a.dry_run:
        print("--dry-run: nichts hochgeladen.")
        return
    if not a.yes and input("Hochladen? Das verbraucht eine Abgabe. [j/N] ").strip().lower() not in ("j", "ja", "y", "yes"):
        print("Abgebrochen, nichts hochgeladen.")
        return

    r = requests.post(APP_URL + "/api/challenge", timeout=60,
                      json={"action": "submit", "password": team_password(), "csv": df.to_csv(index=False)})
    try:
        res = r.json()
    except ValueError:
        sys.exit(f"Server antwortete mit HTTP {r.status_code} ohne JSON. Ob die Abgabe zählt, auf der Website prüfen.")
    if not r.ok:
        sys.exit(f"Abgabe fehlgeschlagen (HTTP {r.status_code}): {res.get('error', res)}")

    val = float(res["validation"])
    print(f"Validation Macro-F1: {val:.2%}")
    row = {"time": datetime.now().isoformat(timespec="seconds"), "file": a.csv.name, "sha256": digest,
           "validation_macro_f1": val, "note": a.note}
    pd.DataFrame([row]).to_csv(LEADERBOARD, mode="a", header=not LEADERBOARD.exists(), index=False)
    print(f"-> eingetragen in {LEADERBOARD}")


if __name__ == "__main__":
    main()
