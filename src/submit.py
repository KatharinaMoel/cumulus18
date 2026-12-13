"""Eine Submission-CSV hochladen und den Validierungswert in outputs/leaderboard.csv eintragen.

python -m src.submit "outputs/submission_resnet18_rot4+dinov2_vits14_rot4+phys.csv" --note "TTA + phys, alpha=32"
python -m src.submit outputs/submission_resnet18.csv --dry-run    # nur prüfen, nichts hochladen

Jeder erfolgreiche Upload zählt als eine der Abgaben (gewertet: beste der letzten 10).
Das Team-Passwort kommt aus der Umgebungsvariable TEAM_PASSWORD oder aus der lokalen .env.
outputs/leaderboard.csv ist nur lokal (nicht im Repo); der Schutz vor doppeltem Upload gilt pro Rechner.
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
            if key.strip().removeprefix("export ").strip() == "TEAM_PASSWORD":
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
        if not pd.api.types.is_integer_dtype(df[config.SUB_PRED_COL]):
            errs.append(f"Vorhersagen sind {df[config.SUB_PRED_COL].dtype}, erwartet ganze Zahlen (z. B. 3, nicht 3.0)")
        elif not df[config.SUB_PRED_COL].isin(list(config.CLASSES)).all():
            errs.append("Vorhersagen außerhalb 0-6")
        sample = config.DATA_DIR / "sample_submission.csv"
        if not sample.exists():
            errs.append(f"{sample} fehlt, IDs nicht prüfbar")
        elif set(pd.read_csv(sample)[config.SUB_ID_COL]) != set(df[config.SUB_ID_COL]):
            errs.append("IDs weichen von data/sample_submission.csv ab")
    if errs:
        sys.exit("Submission ungültig: " + "; ".join(errs))


def fingerprint(df: pd.DataFrame) -> str:
    """Prüfsumme der Vorhersagen unabhängig von der Zeilenreihenfolge."""
    canon = df.sort_values(config.SUB_ID_COL).to_csv(index=False)
    return hashlib.sha256(canon.encode()).hexdigest()[:12]


def log_row(csv: Path, digest: str, val: float, note: str) -> None:
    row = {"time": datetime.now().isoformat(timespec="seconds"), "file": csv.name, "sha256": digest,
           "validation_macro_f1": val, "note": note}
    pd.DataFrame([row]).to_csv(LEADERBOARD, mode="a", header=not LEADERBOARD.exists(), index=False)
    print(f"-> eingetragen in {LEADERBOARD}")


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
    digest = fingerprint(df)
    legacy = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:12]  # Format älterer Einträge
    counts = df[config.SUB_PRED_COL].map(config.CLASSES).value_counts().to_dict()
    print(f"{a.csv}: {len(df)} Zeilen, gültig, sha256 {digest}\nVerteilung: {counts}")

    board = pd.read_csv(LEADERBOARD) if LEADERBOARD.exists() else pd.DataFrame()
    if len(board):
        print(f"Bisher eingetragen: {len(board)} Abgaben, beste Validierung {board['validation_macro_f1'].max():.4f}")
        if {digest, legacy} & set(board["sha256"]) and not a.force:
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
        res = None
    if not r.ok:
        # Nur das Fehlerfeld ausgeben, nie die ganze Antwort (könnte die Anfrage spiegeln).
        err = res.get("error") if isinstance(res, dict) else None
        sys.exit(f"Abgabe fehlgeschlagen (HTTP {r.status_code}){': ' + str(err) if err else ''}")
    try:
        val = float(res["validation"])
    except (TypeError, KeyError, ValueError):
        # HTTP ok, aber kein Wert: Abgabe vermutlich verbraucht -> trotzdem eintragen, damit der Doppel-Schutz greift.
        log_row(a.csv, digest, float("nan"), (a.note + " | ohne Validierungswert").strip(" |"))
        sys.exit(f"HTTP {r.status_code}, aber keine Validierung in der Antwort. Ob die Abgabe zählt, auf der Website prüfen.")
    print(f"Validation Macro-F1: {val:.2%}")
    log_row(a.csv, digest, val, a.note)


if __name__ == "__main__":
    main()
