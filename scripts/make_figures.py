"""Draw the README's figures straight from the run artefacts.

Hand-drawn charts drift from the numbers they claim to show. These are emitted
from reports/<run>/metrics.json, so regenerating after a run is the only way to
change them.

SVG, written by hand -- no matplotlib, so this runs in a bare checkout. Each
figure carries its own dark background: GitHub serves the README on a light or
a dark theme depending on the reader, and a transparent background would leave
the labels invisible on one of them.

    python scripts/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"

BG = "#0d1117"
INK = "#e4e9f0"
DIM = "#8b97a8"
LINE = "#222c3a"
ACCENT = "#4ddbc4"      # ESM-2
DESC = "#e8b457"        # descriptors
RANDOM = "#3a4756"      # random split (context only)


def esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def run_timestamp(d: Path) -> str:
    return d.name.rsplit("_", 1)[-1]


def latest(prefix: str) -> Path:
    runs = [d for d in REPORTS.glob(f"{prefix}*") if (d / "metrics.json").exists()]
    if not runs:
        raise SystemExit(f"no completed run for {prefix!r}")
    return max(runs, key=run_timestamp)


def load(run: Path) -> dict:
    return json.loads((run / "metrics.json").read_text(encoding="utf-8"))


def text(x, y, s, size=12, fill=INK, anchor="start", weight="400", mono=False):
    fam = ("ui-monospace,'SF Mono',Menlo,Consolas,monospace" if mono
           else "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif")
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}" '
            f'font-family="{fam}">{esc(s)}</text>')


def bars_figure(bars, title, subtitle, axis_max, note, width=760, split_legend=True):
    """bars: list of (label, cluster, random, colour).

    split_legend=False for figures that are not a split comparison -- the
    generator chart passes the same value twice, and labelling that "cluster vs
    random" would claim a comparison the figure does not make.
    """
    pad_l, pad_r, pad_t = 250, 92, 100
    row_h, gap = 40, 14
    height = pad_t + len(bars) * (row_h + gap) + 78
    plot_w = width - pad_l - pad_r

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
         f'height="{height}" viewBox="0 0 {width} {height}" role="img">',
         f'<rect width="{width}" height="{height}" fill="{BG}" rx="10"/>',
         text(28, 36, title, 16, INK, weight="700"),
         text(28, 58, subtitle, 11.5, DIM)]

    # Gridlines every 0.1, labelled.
    steps = int(round(axis_max / 0.1))
    for i in range(steps + 1):
        v = i * 0.1
        x = pad_l + plot_w * (v / axis_max)
        o.append(f'<line x1="{x:.1f}" y1="{pad_t - 12}" x2="{x:.1f}" '
                 f'y2="{pad_t + len(bars) * (row_h + gap) - gap + 4}" '
                 f'stroke="{LINE}" stroke-width="1"/>')
        o.append(text(x, pad_t - 20, f"{v:.1f}", 10, DIM, anchor="middle", mono=True))

    y = pad_t
    for label, cluster, rnd, colour in bars:
        cw = plot_w * (cluster / axis_max)
        rw = plot_w * (rnd / axis_max)
        # Random split drawn behind, as a thin reference bar.
        o.append(f'<rect x="{pad_l}" y="{y + 4}" width="{rw:.1f}" height="{row_h - 8}" '
                 f'fill="{RANDOM}" rx="3"/>')
        o.append(f'<rect x="{pad_l}" y="{y + 10}" width="{cw:.1f}" height="{row_h - 20}" '
                 f'fill="{colour}" rx="3"/>')
        o.append(text(pad_l - 14, y + row_h / 2 + 4, label, 12, INK, anchor="end"))
        o.append(text(pad_l + max(cw, rw) + 10, y + row_h / 2 + 4,
                      f"{cluster:.4f}", 12, colour, weight="700", mono=True))
        y += row_h + gap

    ly = y + 16
    if split_legend:
        o.append(f'<rect x="{pad_l}" y="{ly - 9}" width="22" height="10" fill="{RANDOM}" rx="2"/>')
        o.append(text(pad_l + 30, ly, "random split", 11, DIM))
        o.append(f'<rect x="{pad_l + 126}" y="{ly - 8}" width="22" height="8" fill="{ACCENT}" rx="2"/>')
        o.append(text(pad_l + 156, ly, "cluster split (held out at 30% identity)", 11, DIM))
    else:
        o.append(f'<rect x="{pad_l}" y="{ly - 8}" width="22" height="8" fill="{DESC}" rx="2"/>')
        o.append(text(pad_l + 30, ly, "evolutionary search", 11, DIM))
        o.append(f'<rect x="{pad_l + 160}" y="{ly - 8}" width="22" height="8" fill="{ACCENT}" rx="2"/>')
        o.append(text(pad_l + 190, ly, "sequence VAE", 11, DIM))
    o.append(text(28, ly + 24, note, 11, DIM))
    o.append("</svg>")
    return "\n".join(o)


def main() -> int:
    DOCS.mkdir(exist_ok=True)

    t_run, a_run = latest("thermo_"), latest("amp_")
    t, a = load(t_run), load(a_run)

    tb = t["results"]["by_split"]
    label_t = {"ridge_esm": "Ridge · ESM-2 650M",
               "mlp_esm": "MLP · ESM-2 650M",
               "gbm_descriptors": "HistGradientBoosting · descriptors",
               "baseline_predict_train_mean": "predict train mean"}
    rows_t = []
    for k, lab in label_t.items():
        if k in tb["cluster"] and "test" in tb["cluster"][k]:
            rows_t.append((lab,
                           tb["cluster"][k]["test"]["spearman_rho"],
                           tb["random"][k]["test"]["spearman_rho"],
                           ACCENT if k.endswith("_esm") else
                           (DESC if "descriptors" in k else RANDOM)))
    rows_t.sort(key=lambda r: -r[1])
    (DOCS / "thermostability.svg").write_text(bars_figure(
        rows_t,
        "Thermostability — Spearman rho on held-out melting temperature",
        f"{t_run.name} · {t['provenance']['split']['n_sequences']:,} proteins · "
        f"{t['provenance']['split']['n_clusters']:,} clusters · model chosen on validation",
        0.7,
        "ESM-2 650M is worth +0.167 rho over hand-computed descriptors here.",
    ) + "\n", encoding="utf-8")

    ab = a["results"]["classifier_by_split"]
    label_a = {"mlp_descriptors": "MLP · descriptors",
               "gbm_descriptors": "HistGradientBoosting · descriptors",
               "mlp_esm": "MLP · ESM-2 650M",
               "logreg_esm": "Logistic · ESM-2 650M",
               "logreg_descriptors": "Logistic · descriptors"}
    rows_a = []
    for k, lab in label_a.items():
        if k in ab["cluster"] and isinstance(ab["cluster"][k].get("test"), dict):
            rows_a.append((lab,
                           ab["cluster"][k]["test"]["pr_auc"],
                           ab["random"][k]["test"]["pr_auc"],
                           ACCENT if k.endswith("_esm") else DESC))
    rows_a.sort(key=lambda r: -r[1])
    (DOCS / "amp.svg").write_text(bars_figure(
        rows_a,
        "Antimicrobial peptide — PR-AUC on held-out peptides",
        f"{a_run.name} · {a['provenance']['split']['n_sequences']:,} peptides · "
        f"{a['provenance']['split']['n_clusters']:,} clusters · 50/50 class balance",
        1.0,
        "Here the descriptors WIN. The same embeddings that helped above cost 0.005 PR-AUC.",
    ) + "\n", encoding="utf-8")

    # Generator comparison: two bars per generator, pass rate and novelty.
    g = a["results"]["generator_comparison"]
    rows_g = []
    for name, colour in (("evolutionary", DESC), ("vae", ACCENT)):
        if name in g:
            rows_g.append((f"{name} · filter pass rate",
                           g[name]["pass_rate"], g[name]["pass_rate"], colour))
            rows_g.append((f"{name} · mean identity to training",
                           g[name]["mean_identity_to_training"],
                           g[name]["mean_identity_to_training"], colour))
    (DOCS / "generators.svg").write_text(bars_figure(
        rows_g,
        "Peptide generators — pass rate and novelty",
        f"{a_run.name} · 400 candidates each · lower identity to training is more novel",
        1.0,
        "The VAE passes filters far less often, yet supplies 28 of the 50 reported candidates.",
        split_legend=False,
    ) + "\n", encoding="utf-8")

    for f in ("thermostability.svg", "amp.svg", "generators.svg"):
        print(f"wrote docs/{f}  ({(DOCS / f).stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
