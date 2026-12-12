"""Bildergalerie der CV-Fehler für die fachliche Durchsicht (Meteorologe).

python -m src.error_gallery   -> review/fehler_galerie.html (enthält Datensatzbilder, nicht committen)

Gleiche Folds wie src.train (Ersatz-Tage, N_GROUPS). Pro Fehlerbild: Label, Vorhersage, Sicherheit.
In der HTML-Seite lässt sich je Bild ein Urteil erfassen und als CSV exportieren.
"""
import base64
import io
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from . import config, data
from .cv import splits
from .train import N_GROUPS, load_X, make_model

OUT = config.ROOT / "review"
THUMB = 384
N_REF = 4  # sichere, richtig erkannte Beispiele pro Klasse


def thumb(path) -> str:
    img = data.load_image(path)
    img.thumbnail((THUMB, THUMB))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    tag = config.BACKBONE
    X = load_X("train", tag)
    meta = pd.read_csv(config.OUT_DIR / "train_meta.csv")
    y = meta["label"].astype(int).values
    proba = cross_val_predict(make_model(), X, y, cv=splits(load_X("train", "resnet18"), y, N_GROUPS), method="predict_proba", n_jobs=-1)
    pred = proba.argmax(1)
    paths = {r.id: config.DATA_DIR / p for r, p in zip(
        meta.itertuples(), pd.read_csv(config.MANIFEST).set_index("image_id").loc[meta["id"], "path"])}

    df = pd.DataFrame({"id": meta["id"], "label": y, "pred": pred,
                       "p_pred": proba.max(1), "p_label": proba[np.arange(len(y)), y]})
    err = df[df.label != df.pred].copy()
    pair_n = err.groupby(["label", "pred"]).size().rename("pair_n")
    err = err.join(pair_n, on=["label", "pred"]).sort_values(["pair_n", "label", "pred", "p_pred"],
                                                              ascending=[False, True, True, False])
    ref = (df[df.label == df.pred].sort_values("p_pred", ascending=False)
           .groupby("label").head(N_REF).sort_values(["label", "p_pred"], ascending=[True, False]))
    print(f"{len(err)} Fehler von {len(df)} Bildern, {len(ref)} Referenzbilder")

    items = [{"id": r.id, "label": int(r.label), "pred": int(r.pred), "p_pred": round(float(r.p_pred), 3),
              "p_label": round(float(r.p_label), 3), "img": thumb(paths[r.id])} for r in err.itertuples()]
    refs = [{"id": r.id, "label": int(r.label), "img": thumb(paths[r.id])} for r in ref.itertuples()]
    OUT.mkdir(exist_ok=True)
    out = OUT / "fehler_galerie.html"
    payload = json.dumps({"classes": config.CLASSES, "items": items, "refs": refs, "n_total": len(df),
                          "cv": f"gruppierte 5-fach-CV, {N_GROUPS} Ersatz-Tage, {tag}"})
    # <, >, & maskieren, damit kein Wert das <script>-Element beenden kann
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    out.write_text(TEMPLATE.replace("__DATA__", payload), encoding="utf-8")
    print(out)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8">
<title>Wolkenklassen – Fehlerdurchsicht</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 :root{--bg:#f6f7f9;--card:#fff;--ink:#1d232b;--mute:#5d6875;--line:#d9dee4;--acc:#2f6fb1;--warn:#b5532a}
 *{box-sizing:border-box} body{margin:0;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
 header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 20px;
   display:flex;gap:16px;align-items:center;flex-wrap:wrap}
 header h1{font-size:17px;margin:0} .mute{color:var(--mute)} .prog{font-variant-numeric:tabular-nums}
 button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:pointer}
 button.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
 main{max-width:1400px;margin:0 auto;padding:16px 20px 60px}
 .intro{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin-bottom:16px}
 .intro ol{margin:6px 0 0;padding-left:20px}
 details.refs{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 16px;margin-bottom:20px}
 details.refs summary{cursor:pointer;font-weight:600}
 .refrow{display:flex;gap:8px;align-items:center;margin:8px 0} .refrow b{width:230px;flex:none;font-size:14px}
 .refrow img{width:110px;height:110px;border-radius:50%;object-fit:cover;cursor:zoom-in}
 h2{font-size:16px;margin:26px 0 8px;padding-bottom:4px;border-bottom:2px solid var(--line)}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:12px}
 .card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}
 .card.done{border-color:#7fae8c;box-shadow:inset 0 0 0 1px #7fae8c}
 .card img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:50%;cursor:zoom-in;background:#000}
 .meta{font-size:13px;margin:6px 0} .meta .lab{color:var(--acc);font-weight:600} .meta .pr{color:var(--warn);font-weight:600}
 .opts label{display:block;font-size:13.5px;cursor:pointer;padding:1px 0}
 select,input[type=text]{font:inherit;font-size:13px;width:100%;margin-top:4px;padding:4px;border:1px solid var(--line);border-radius:4px}
 #zoom{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:9;cursor:zoom-out}
 #zoom img{max-width:92vmin;max-height:92vmin;border-radius:50%}
 @media print{header button,#zoom{display:none}}
</style></head><body>
<header>
 <h1>Wolkenklassen – Fehlerdurchsicht</h1>
 <span class="mute prog" id="prog"></span>
 <span style="flex:1"></span>
 <button id="only">Nur offene zeigen</button>
 <button class="primary" id="export">Urteile als CSV speichern</button>
</header>
<main>
 <div class="intro">
  <b>Worum es geht:</b> Diese Trainingsbilder ordnet unser Modell einer anderen Klasse zu als das Label
  (<span id="cvinfo"></span>). Sortiert nach den häufigsten Verwechslungen, innerhalb einer Gruppe die sichersten Fehlvorhersagen zuerst –
  dort ist am ehesten das Label falsch.
  <ol>
   <li>Pro Bild ankreuzen: <b>Label stimmt</b> (Modell irrt), <b>Label falsch</b> (dann richtige Klasse wählen) oder <b>mehrdeutig</b>.</li>
   <li>Optional ein Stichwort, woran man es erkennt (z.&nbsp;B. „faserige Ränder“, „keine Schatten“).</li>
   <li>Klick aufs Bild vergrößert. Eingaben bleiben in diesem Browser gespeichert. Am Ende „Urteile als CSV speichern“ und die Datei zurückschicken.</li>
  </ol>
 </div>
 <details class="refs"><summary>Referenz: sicher erkannte Beispiele je Klasse</summary><div id="refs"></div></details>
 <div id="groups"></div>
</main>
<div id="zoom"><img alt=""></div>
<script>
const D = __DATA__;
const C = D.classes, KEY = "wolken-review-v1";
const state = JSON.parse(localStorage.getItem(KEY) || "{}");
const esc = v => String(v).replace(/[&<>"']/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[ch]);
const cname = k => `${k} · ${C[k]}`;
const save = () => { localStorage.setItem(KEY, JSON.stringify(state)); progress(); };
document.getElementById("cvinfo").textContent = `${D.items.length} von ${D.n_total} Bildern, ${D.cv}`;

const zoom = document.getElementById("zoom");
const showZoom = src => { zoom.querySelector("img").src = src; zoom.style.display = "flex"; };
zoom.onclick = () => zoom.style.display = "none";
document.addEventListener("keydown", e => { if (e.key === "Escape") zoom.style.display = "none"; });

const refs = document.getElementById("refs");
Object.keys(C).forEach(k => {
  const row = document.createElement("div"); row.className = "refrow";
  const b = document.createElement("b"); b.textContent = cname(k); row.append(b);
  D.refs.filter(r => r.label == k).forEach(r => {
    const im = new Image(); im.src = "data:image/jpeg;base64," + r.img; im.alt = r.id; im.title = r.id;
    im.onclick = () => showZoom(im.src); row.append(im);
  });
  refs.append(row);
});

const groups = document.getElementById("groups");
let cur = null;
D.items.forEach(it => {
  const gk = it.label + ">" + it.pred;
  if (gk !== cur) {
    cur = gk;
    const n = D.items.filter(x => x.label === it.label && x.pred === it.pred).length;
    const h = document.createElement("h2");
    h.textContent = `Label ${cname(it.label)}  →  Modell sagt ${cname(it.pred)}  (${n})`;
    const g = document.createElement("div"); g.className = "grid"; g.id = "g" + gk;
    groups.append(h, g);
  }
  const s = state[it.id] || {};
  const card = document.createElement("div"); card.className = "card"; card.dataset.id = it.id;
  const opts = Object.keys(C).map(k => `<option value="${esc(k)}" ${s.correct == k ? "selected" : ""}>${esc(cname(k))}</option>`).join("");
  card.innerHTML = `
    <img alt="${esc(it.id)}" src="data:image/jpeg;base64,${esc(it.img)}">
    <div class="meta">${esc(it.id)} · Label <span class="lab">${esc(C[it.label])}</span><br>
      Modell <span class="pr">${esc(C[it.pred])}</span> (${Math.round(it.p_pred*100)} %, Label: ${Math.round(it.p_label*100)} %)</div>
    <div class="opts">
      <label><input type="radio" name="v${esc(it.id)}" value="label_ok"> Label stimmt</label>
      <label><input type="radio" name="v${esc(it.id)}" value="label_wrong"> Label falsch, richtig ist:</label>
      <select disabled><option value="">– Klasse wählen –</option>${opts}</select>
      <label><input type="radio" name="v${esc(it.id)}" value="ambiguous"> mehrdeutig / nicht entscheidbar</label>
      <input type="text" placeholder="Stichwort (optional)" value="${esc(s.note || "")}">
    </div>`;
  const sel = card.querySelector("select"), note = card.querySelector("input[type=text]");
  const sync = () => {
    sel.disabled = (state[it.id] || {}).verdict !== "label_wrong";
    const v = state[it.id] || {};
    card.classList.toggle("done", !!v.verdict && (v.verdict !== "label_wrong" || v.correct !== undefined && v.correct !== ""));
  };
  card.querySelectorAll("input[type=radio]").forEach(r => {
    if (s.verdict === r.value) r.checked = true;
    r.onchange = () => { state[it.id] = { ...(state[it.id] || {}), verdict: r.value }; sync(); save(); };
  });
  sel.onchange = () => { state[it.id] = { ...(state[it.id] || {}), correct: sel.value }; sync(); save(); };
  note.oninput = () => { state[it.id] = { ...(state[it.id] || {}), note: note.value }; save(); };
  card.querySelector("img").onclick = e => showZoom(e.target.src);
  document.getElementById("g" + gk).append(card);
  sync();
});

function progress() {
  const n = document.querySelectorAll(".card.done").length;
  document.getElementById("prog").textContent = `${n} / ${D.items.length} beurteilt`;
}
progress();

let onlyOpen = false;
document.getElementById("only").onclick = e => {
  onlyOpen = !onlyOpen; e.target.textContent = onlyOpen ? "Alle zeigen" : "Nur offene zeigen";
  document.querySelectorAll(".card").forEach(c => c.style.display = onlyOpen && c.classList.contains("done") ? "none" : "");
};

document.getElementById("export").onclick = () => {
  const q = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const rows = [["image_id","label","pred","p_pred","verdict","correct_label","note"].join(",")];
  D.items.forEach(it => {
    const s = state[it.id]; if (!s || !s.verdict) return;
    rows.push([it.id, it.label, it.pred, it.p_pred, s.verdict, s.verdict === "label_wrong" ? (s.correct ?? "") : "", q(s.note)].join(","));
  });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\n") + "\n"], { type: "text/csv" }));
  a.download = "label_review.csv"; a.click();
};
</script></body></html>
"""

if __name__ == "__main__":
    main()
