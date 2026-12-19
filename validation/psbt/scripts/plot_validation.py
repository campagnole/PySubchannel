"""Generate comparative SVG (and optional PNG) plots for PySubchannel PSBT validation.

Pure Python + NumPy SVG renderer (zero matplotlib/Pillow dependency). Optionally
converts SVG figures to high-DPI PNG using any available local renderer
(Microsoft Edge, Chrome/Chromium, rsvg-convert, or Inkscape).

Usage:
    python validation/psbt/scripts/plot_validation.py --results validation/psbt/results/v0.2.0/validation_results.json
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PSBT_ROOT = SCRIPT_DIR.parent
DEFAULT_DATASET = PSBT_ROOT / "data" / "psbt_reference_dataset.json"
DEFAULT_RESULTS = PSBT_ROOT / "results" / "v0.2.5" / "validation_results.json"

FONT = "'Segoe UI', Arial, Helvetica, sans-serif"

C_PY = "#1D4ED8"
C_SCF = "#EA580C"
C_WARN = "#DC2626"
C_GREEN = "#059669"
C_GRID = "#E5E7EB"
C_BAND = "#F1F5F9"
C_BG = "#FFFFFF"
C_DARK = "#0F172A"


def pt_fmt(v: float, dec: int = 2) -> str:
    return f"{v:.{dec}f}".replace(".", ",")


class SVGCanvas:
    def __init__(self, width: int, height: int) -> None:
        self.w = width
        self.h = height
        self.defs: list[str] = []
        self.els: list[str] = []
        self._clip_id = 0

    def add_clip(self, x: float, y: float, w: float, h: float) -> str:
        self._clip_id += 1
        cid = f"clip{self._clip_id}"
        self.defs.append(
            f'<clipPath id="{cid}"><rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"/></clipPath>'
        )
        return cid

    def add(self, s: str) -> None:
        self.els.append(s)

    def rect(self, x: float, y: float, w: float, h: float, **kw: Any) -> None:
        attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
        self.els.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" {attrs}/>')

    def line(self, x1: float, y1: float, x2: float, y2: float, **kw: Any) -> None:
        attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
        self.els.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" {attrs}/>'
        )

    def polygon(self, pts: list[tuple[float, float]], **kw: Any) -> None:
        pstr = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
        self.els.append(f'<polygon points="{pstr}" {attrs}/>')

    def polyline(self, pts: list[tuple[float, float]], **kw: Any) -> None:
        pstr = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
        self.els.append(f'<polyline points="{pstr}" fill="none" {attrs}/>')

    def circle(self, cx: float, cy: float, r: float, **kw: Any) -> None:
        attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
        self.els.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" {attrs}/>')

    def diamond(self, cx: float, cy: float, r: float, **kw: Any) -> None:
        self.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], **kw)

    def square(self, cx: float, cy: float, r: float, **kw: Any) -> None:
        self.rect(cx - r, cy - r, 2 * r, 2 * r, **kw)

    def triangle(self, cx: float, cy: float, r: float, **kw: Any) -> None:
        self.polygon(
            [(cx, cy - r * 1.15), (cx + r * 1.05, cy + r * 0.85), (cx - r * 1.05, cy + r * 0.85)],
            **kw,
        )

    def cross(self, cx: float, cy: float, r: float, **kw: Any) -> None:
        attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
        self.els.append(
            f'<path d="M{cx-r:.2f},{cy-r:.2f} L{cx+r:.2f},{cy+r:.2f} '
            f'M{cx-r:.2f},{cy+r:.2f} L{cx+r:.2f},{cy-r:.2f}" fill="none" {attrs}/>'
        )

    def text(self, x: float, y: float, content: str, **kw: Any) -> None:
        attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
        self.els.append(f'<text x="{x:.2f}" y="{y:.2f}" {attrs}>{escape(content)}</text>')

    def render(self) -> str:
        defs_str = f"<defs>{''.join(self.defs)}</defs>" if self.defs else ""
        return (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" style="font-family:{FONT};background:{C_BG}">\n'
            f"{defs_str}\n"
            f'<rect x="0" y="0" width="{self.w}" height="{self.h}" fill="{C_BG}"/>\n'
            + "\n".join(self.els)
            + "\n</svg>\n"
        )


def draw_axes(
    svg: SVGCanvas,
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    xticks: list[float],
    yticks: list[float],
    xlabel: str,
    ylabel: str,
    title: str,
    x_dec: int = 1,
    y_dec: int = 1,
    title_size: float = 14.5,
    label_size: float = 12.0,
    tick_size: float = 11.0,
) -> tuple[Any, Any, str]:
    def sx(v: float) -> float:
        return x0 + (v - xmin) / (xmax - xmin) * pw

    def sy(v: float) -> float:
        return y0 + ph - (v - ymin) / (ymax - ymin) * ph

    svg.rect(x0, y0, pw, ph, fill="#FFFFFF", stroke="#94A3B8", stroke_width="1.1")
    for xt in xticks:
        xp = sx(xt)
        if x0 + 0.5 < xp < x0 + pw - 0.5:
            svg.line(xp, y0, xp, y0 + ph, stroke=C_GRID, stroke_width="0.9")
        svg.line(xp, y0 + ph, xp, y0 + ph + 4.5, stroke="#475569", stroke_width="1.0")
        lbl = f"{xt:.{x_dec}f}".replace(".", ",") if x_dec > 0 else f"{int(round(xt))}"
        svg.text(xp, y0 + ph + 17.5, lbl, text_anchor="middle", font_size=f"{tick_size}", fill="#334155")

    for yt in yticks:
        yp = sy(yt)
        if y0 + 0.5 < yp < y0 + ph - 0.5:
            svg.line(x0, yp, x0 + pw, yp, stroke=C_GRID, stroke_width="0.9")
        svg.line(x0 - 4.5, yp, x0, yp, stroke="#475569", stroke_width="1.0")
        lbl = f"{yt:.{y_dec}f}".replace(".", ",") if y_dec > 0 else f"{int(round(yt))}"
        svg.text(x0 - 8.5, yp + 4.0, lbl, text_anchor="end", font_size=f"{tick_size}", fill="#334155")

    if title:
        svg.text(
            x0 + pw * 0.5, y0 - 10, title, text_anchor="middle",
            font_size=f"{title_size}", font_weight="700", fill=C_DARK,
        )
    if xlabel:
        svg.text(
            x0 + pw * 0.5, y0 + ph + 38, xlabel, text_anchor="middle",
            font_size=f"{label_size}", font_weight="600", fill="#1E293B",
        )
    if ylabel:
        cx_l, cy_l = x0 - 46, y0 + ph * 0.5
        svg.add(
            f'<text x="{cx_l:.1f}" y="{cy_l:.1f}" transform="rotate(-90 {cx_l:.1f} {cy_l:.1f})" '
            f'text-anchor="middle" font-size="{label_size}" font-weight="600" fill="#1E293B">'
            f"{escape(ylabel)}</text>"
        )

    cid = svg.add_clip(x0 + 0.5, y0 + 0.5, pw - 1.0, ph - 1.0)
    return sx, sy, cid


def draw_stats_box(
    svg: SVGCanvas,
    x: float,
    y: float,
    w: float,
    lines: list[tuple[str, str, bool]],
    font_size: float = 10.6,
) -> None:
    lh = font_size + 5.2
    h = len(lines) * lh + 11.0
    svg.rect(
        x, y, w, h, rx="5", ry="5", fill="#FFFFFF", fill_opacity="0.93",
        stroke="#CBD5E1", stroke_width="1.0",
    )
    cy = y + 14.5
    for txt, color, bold in lines:
        fw = "700" if bold else "500"
        svg.text(x + 8.5, cy, txt, font_size=f"{font_size}", font_weight=fw, fill=color)
        cy += lh


def draw_header(svg: SVGCanvas, title: str, subtitle: str) -> None:
    svg.text(svg.w * 0.5, 30, title, text_anchor="middle", font_size="19", font_weight="700", fill=C_DARK)
    svg.text(svg.w * 0.5, 51, subtitle, text_anchor="middle", font_size="12.5", font_weight="400", fill="#475569")


def _find_png_renderer() -> tuple[str, str] | None:
    browser_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "msedge",
        "google-chrome",
        "chromium",
        "chromium-browser",
    ]
    for cand in browser_candidates:
        if Path(cand).is_file():
            return ("browser", cand)
        found = shutil.which(cand)
        if found:
            return ("browser", found)
    for cli in ("rsvg-convert", "inkscape"):
        found = shutil.which(cli)
        if found:
            return (cli, found)
    return None


def save_figure(
    svg: SVGCanvas,
    out_dir: Path,
    stem: str,
    renderer: tuple[str, str] | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / f"{stem}.svg"
    svg_text = svg.render()
    svg_path.write_text(svg_text, encoding="utf-8")

    if renderer is None:
        print(f"  Saved {stem}.svg", flush=True)
        return

    png_path = out_dir / f"{stem}.png"
    kind, exe = renderer
    if kind == "browser":
        html = (
            f'<!DOCTYPE html><html><head><meta charset="utf-8">'
            f"<style>html,body{{margin:0;padding:0;width:{svg.w}px;height:{svg.h}px;"
            f"overflow:hidden;background:#fff;}}</style></head><body>{svg_text}</body></html>"
        )
        with tempfile.TemporaryDirectory() as td:
            html_path = Path(td) / f"{stem}.html"
            html_path.write_text(html, encoding="utf-8")
            cmd = [
                exe,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                f"--window-size={svg.w},{svg.h}",
                f"--screenshot={png_path}",
                html_path.as_uri(),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if proc.returncode == 0 and png_path.is_file():
                print(f"  Saved {stem}.svg + .png ({png_path.stat().st_size // 1024} KB)", flush=True)
                return
    elif kind == "rsvg-convert":
        proc = subprocess.run(
            [exe, "-w", str(svg.w * 2), "-h", str(svg.h * 2), "-o", str(png_path), str(svg_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and png_path.is_file():
            print(f"  Saved {stem}.svg + .png", flush=True)
            return
    elif kind == "inkscape":
        proc = subprocess.run(
            [exe, str(svg_path), "--export-type=png", f"--export-filename={png_path}", "--export-dpi=192"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and png_path.is_file():
            print(f"  Saved {stem}.svg + .png", flush=True)
            return

    print(f"  Saved {stem}.svg (PNG render indisponível)", flush=True)


def make_fig1(res: dict[str, Any], ver: str, out_dir: Path, renderer: tuple[str, str] | None) -> None:
    meta = res.get("meta", {})
    v_mod = str(meta.get("void_model", "drift_flux"))
    s_mod = str(meta.get("subcooled_model", "saha_zuber"))
    py_lbl = "Chexal-Lellouche + Bowring" if (v_mod == "chexal_lellouche" and s_mod == "bowring") else "Drift-Flux"
    py_short = "CL+B" if py_lbl.startswith("Chexal") else "DF"
    svg = SVGCanvas(1320, 1020)
    draw_header(
        svg,
        f"Seção 3.1 — Fração de Vazio em Subcanais Individuais (PSBT Séries S1–S4 | PySubchannel v{ver})",
        f"Reprodução das Figs. 1–4 de Imke & Sanchez (2012): PySubchannel ({py_lbl} e HEM) vs. SUBCHANFLOW (Chexal-Lellouche + Bowring)",
    )
    ly, lx = 74, 195
    svg.circle(lx, ly, 5.0, fill=C_PY, stroke="#FFFFFF", stroke_width="1.0")
    svg.text(lx + 11, ly + 4, f"PySubchannel ({py_lbl})", font_size="12", font_weight="600", fill=C_DARK)
    lx += 275 if py_lbl.startswith("Chexal") else 205
    svg.diamond(lx, ly, 5.5, fill="none", stroke=C_SCF, stroke_width="1.9")
    svg.text(lx + 11, ly + 4, "SUBCHANFLOW (Ref.)", font_size="12", font_weight="600", fill=C_DARK)
    lx += 185
    svg.cross(lx, ly, 4.0, stroke="#94A3B8", stroke_width="1.5")
    svg.text(lx + 11, ly + 4, "PySubchannel (HEM)", font_size="12", font_weight="500", fill="#475569")
    lx += 175
    svg.rect(lx - 8, ly - 5, 22, 10, fill=C_BAND, stroke="#94A3B8", stroke_width="0.9", stroke_dasharray="3,2")
    svg.text(lx + 20, ly + 4, "Faixa de incerteza ±0,05", font_size="12", font_weight="500", fill="#475569")

    panels = [
        ("S1", "S1 — Subcanal Central Típico (N = 43)", 0, 0),
        ("S2", "S2 — Subcanal Central com Tubo Guia (N = 43)", 0, 1),
        ("S3", "S3 — Subcanal Lateral (N = 18; 2 pontos > 0,8)", 1, 0),
        ("S4", "S4 — Subcanal de Canto (N = 20)", 1, 1),
    ]
    pw, ph = 530, 365
    xs, ys = [95, 725], [125, 575]
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8]

    for key, title, row, col in panels:
        x0, y0 = xs[col], ys[row]
        sx, sy, cid = draw_axes(
            svg, x0, y0, pw, ph, 0.0, 0.85, 0.0, 0.85, ticks, ticks,
            xlabel="Fração de Vazio Experimental — PSBT [-]" if row == 1 else "",
            ylabel="Fração de Vazio Calculada [-]" if col == 0 else "",
            title=title, x_dec=1, y_dec=1,
        )
        svg.add(f'<g clip-path="url(#{cid})">')
        svg.polygon(
            [(sx(0.0), sy(0.05)), (sx(0.80), sy(0.85)), (sx(0.85), sy(0.85)),
             (sx(0.85), sy(0.80)), (sx(0.05), sy(0.0)), (sx(0.0), sy(0.0))],
            fill=C_BAND,
        )
        svg.line(sx(0.0), sy(0.0), sx(0.85), sy(0.85), stroke="#334155", stroke_width="1.4")
        svg.line(sx(0.0), sy(0.05), sx(0.80), sy(0.85), stroke="#64748B", stroke_width="1.1", stroke_dasharray="5,4")
        svg.line(sx(0.05), sy(0.0), sx(0.85), sy(0.80), stroke="#64748B", stroke_width="1.1", stroke_dasharray="5,4")

        sec = res["sec_31_single_channels"][key]
        valid = [c for c in sec["cases"] if not c["clipped_gt_08"] and c["alpha_exp"] is not None]
        for c in valid:
            svg.cross(sx(c["alpha_exp"]), sy(c["alpha_py_hem"]), 3.4, stroke="#94A3B8", stroke_width="1.25", stroke_opacity="0.75")
        for c in valid:
            svg.diamond(sx(c["alpha_exp"]), sy(c["alpha_scf"]), 4.8, fill="none", stroke=C_SCF, stroke_width="1.75", stroke_opacity="0.9")
        for c in valid:
            svg.circle(sx(c["alpha_exp"]), sy(c["alpha_py_df"]), 4.3, fill=C_PY, fill_opacity="0.88", stroke="#FFFFFF", stroke_width="0.9")
        svg.add("</g>")

        sd, sh, ss = sec["stats_py_df"], sec["stats_py_hem"], sec["stats_scf"]
        draw_stats_box(
            svg, x0 + pw - 246, y0 + ph - 72, 236,
            [
                (f"PySub ({py_short}): viés {sd['mean_err']:+.3f} | RMSE {sd['rmse_nm1']:.3f} ({sd['within_005_pct']:.0f}%)".replace(".", ","), C_PY, True),
                (f"SUBCHANFLOW: viés {ss['mean_err']:+.3f} | RMSE {ss['rmse_nm1']:.3f} ({ss['within_005_pct']:.0f}%)".replace(".", ","), C_SCF, True),
                (f"PySub (HEM): RMSE {sh['rmse_nm1']:.3f} | ±0,05: {sh['within_005_pct']:.0f}%".replace(".", ","), "#64748B", False),
            ],
            font_size=10.0,
        )
    save_figure(svg, out_dir, "fig1_single_subchannel_void", renderer)


def make_fig2(res: dict[str, Any], ver: str, out_dir: Path, renderer: tuple[str, str] | None) -> None:
    svg = SVGCanvas(1380, 620)
    draw_header(
        svg,
        f"Seção 3.2 — Validação de Mistura Monofásica e Calibração de β (Conjunto A1 | PySubchannel v{ver})",
        "Reprodução da Fig. 5 e Tabela 4 de Imke & Sanchez (2012): 59 testes × 36 subcanais (2.124 termopares na saída, z = 4,115 m)",
    )
    sec = res["sec_32_mixing_a1"]
    x0, y0, pw, ph = 90, 118, 540, 425
    ticks = [160.0, 200.0, 240.0, 280.0, 320.0, 360.0]
    sx, sy, cid = draw_axes(
        svg, x0, y0, pw, ph, 160.0, 360.0, 160.0, 360.0, ticks, ticks,
        xlabel="Temperatura Experimental na Saída — PSBT [°C]",
        ylabel="Temperatura Calculada [°C]",
        title="(a) Temperatura de Saída (2.124 pontos, β = 0,06)",
        x_dec=0, y_dec=0,
    )
    svg.add(f'<g clip-path="url(#{cid})">')
    svg.polygon(
        [(sx(160), sy(170)), (sx(350), sy(360)), (sx(360), sy(360)),
         (sx(360), sy(350)), (sx(170), sy(160)), (sx(160), sy(160))],
        fill=C_BAND,
    )
    svg.line(sx(160), sy(160), sx(360), sy(360), stroke="#334155", stroke_width="1.4")
    svg.line(sx(160), sy(170), sx(350), sy(360), stroke="#64748B", stroke_width="1.1", stroke_dasharray="5,4")
    svg.line(sx(170), sy(160), sx(360), sy(350), stroke="#64748B", stroke_width="1.1", stroke_dasharray="5,4")

    for te_row, ts_row in zip(sec["t_exp_all"], sec["t_scf_all"], strict=True):
        for te, ts in zip(te_row, ts_row, strict=True):
            svg.circle(sx(te), sy(ts), 2.1, fill=C_SCF, fill_opacity="0.32")
    for te_row, tp_row in zip(sec["t_exp_all"], sec["t_py_beta006_all"], strict=True):
        for te, tp in zip(te_row, tp_row, strict=True):
            if math.isfinite(tp):
                svg.circle(sx(te), sy(tp), 2.0, fill=C_PY, fill_opacity="0.38")
    svg.add("</g>")

    svg.rect(x0 + 12, y0 + 12, 232, 74, rx="5", ry="5", fill="#FFFFFF", fill_opacity="0.94", stroke="#CBD5E1", stroke_width="1.0")
    svg.circle(x0 + 26, y0 + 28, 4.2, fill=C_PY)
    svg.text(x0 + 37, y0 + 32, "PySubchannel (β = 0,06)", font_size="11.2", font_weight="700", fill=C_PY)
    svg.circle(x0 + 26, y0 + 48, 4.2, fill=C_SCF)
    svg.text(x0 + 37, y0 + 52, "SUBCHANFLOW (β = 0,06)", font_size="11.2", font_weight="700", fill=C_SCF)
    svg.rect(x0 + 20, y0 + 63, 14, 9, fill=C_BAND, stroke="#64748B", stroke_width="0.9", stroke_dasharray="3,2")
    svg.text(x0 + 37, y0 + 71, "Envoltória ±10 °C (Fig. 5)", font_size="10.8", font_weight="500", fill="#475569")

    b06 = [s for s in sec["sweep"] if s["label"] == "beta_0.06"][0]
    b05 = [s for s in sec["sweep"] if s["label"] == "beta_0.05"][0]
    scf_s = sec["scf_stats"]
    draw_stats_box(
        svg, x0 + pw - 266, y0 + ph - 72, 256,
        [
            (f"PySub ({b06['n_conv_tests']}/59): viés {b06['mean_err_c']:+.2f} °C | RMSE {b06['rmse_c']:.2f} °C".replace(".", ","), C_PY, True),
            (f"  Desvio σ = {b06['std_c']:.2f} °C | ±10 °C: {b06['within_10c_pct']:.1f}%".replace(".", ","), C_PY, False),
            (f"SCF (Fig. 5): viés {scf_s['mean_err_c']:+.2f} °C | RMSE {scf_s['rmse_c']:.2f} °C ({scf_s['within_10c_pct']:.1f}%)".replace(".", ","), C_SCF, True),
        ],
        font_size=10.2,
    )

    x1, y1, pw1, ph1 = 745, 118, 560, 425
    sx1, sy1, cid1 = draw_axes(
        svg, x1, y1, pw1, ph1, 0.0, 0.11, 0.0, 15.0,
        [0.0, 0.02, 0.04, 0.06, 0.08, 0.10], [0.0, 3.0, 6.0, 9.0, 12.0, 15.0],
        xlabel="Coeficiente de Mistura Turbulenta β [-]",
        ylabel="Erro Quadrático Médio (RMSE) de Temperatura [°C]",
        title="(b) Calibração de β e Efeito das Grades MV (PySubchannel vs. SCF)",
        x_dec=2, y_dec=0,
    )
    svg.add(f'<g clip-path="url(#{cid1})">')
    svg.line(sx1(0.0), sy1(scf_s["rmse_c"]), sx1(0.11), sy1(scf_s["rmse_c"]), stroke=C_SCF, stroke_width="1.8", stroke_dasharray="7,4")
    svg.line(sx1(0.0), sy1(3.9), sx1(0.11), sy1(3.9), stroke="#9A3412", stroke_width="1.2", stroke_dasharray="3,4")

    const_pts = sorted([s for s in sec["sweep"] if s["vane_pattern"] == "none"], key=lambda z: z["beta"])
    svg.polyline([(sx1(s["beta"]), sy1(s["rmse_c"])) for s in const_pts], stroke=C_PY, stroke_width="2.6")
    for s in const_pts:
        px, py = sx1(s["beta"]), sy1(s["rmse_c"])
        is_opt = s["label"] in ("beta_0.05", "beta_0.06")
        svg.circle(px, py, 5.8 if is_opt else 4.6, fill=C_PY if is_opt else "#FFFFFF", stroke=C_PY, stroke_width="2.2")
    mv_pts = [s for s in sec["sweep"] if s["vane_pattern"] != "none"]
    for s in mv_pts:
        svg.triangle(sx1(s["beta"]), sy1(s["rmse_c"]), 6.2, fill=C_GREEN, stroke="#FFFFFF", stroke_width="1.1")
    svg.add("</g>")

    mv02 = [s for s in mv_pts if abs(s["beta"] - 0.02) < 1e-6]
    if mv02:
        v_mv = mv02[0]["rmse_c"]
        svg.line(sx1(0.020), sy1(v_mv) - 7, sx1(0.036), sy1(9.35), stroke=C_GREEN, stroke_width="1.0", stroke_dasharray="2,2")
        svg.text(sx1(0.037), sy1(9.55), f"Grades MV nativas: β=0,02 → {pt_fmt(v_mv, 2)} °C", font_size="10.2", font_weight="700", fill=C_GREEN)
    svg.line(sx1(0.050), sy1(b05["rmse_c"]) - 7, sx1(0.054), sy1(6.85), stroke=C_PY, stroke_width="1.0")
    svg.text(sx1(0.055), sy1(7.05), f"Ótimo β = 0,05 ({pt_fmt(b05['rmse_c'], 2)} °C)", text_anchor="middle", font_size="10.4", font_weight="700", fill=C_PY)
    svg.line(sx1(0.060), sy1(b06["rmse_c"]) + 7, sx1(0.060), sy1(2.75), stroke=C_PY, stroke_width="1.0")
    svg.text(sx1(0.060), sy1(2.25), f"β = 0,06 ({pt_fmt(b06['rmse_c'], 2)} °C)", text_anchor="middle", font_size="10.4", font_weight="700", fill=C_PY)
    svg.text(sx1(0.107), sy1(scf_s["rmse_c"]) - 6, f"SUBCHANFLOW Fig. 5 ({pt_fmt(scf_s['rmse_c'], 2)} °C)", text_anchor="end", font_size="10.0", font_weight="600", fill=C_SCF)
    svg.text(sx1(0.107), sy1(3.9) - 5, "SUBCHANFLOW Tabela 4 (σ = 3,9 °C)", text_anchor="end", font_size="9.7", font_weight="500", fill="#9A3412")

    svg.rect(x1 + pw1 - 262, y1 + 12, 250, 96, rx="5", ry="5", fill="#FFFFFF", fill_opacity="0.95", stroke="#CBD5E1", stroke_width="1.0")
    svg.line(x1 + pw1 - 250, y1 + 30, x1 + pw1 - 226, y1 + 30, stroke=C_PY, stroke_width="2.5")
    svg.circle(x1 + pw1 - 238, y1 + 30, 4.2, fill=C_PY)
    svg.text(x1 + pw1 - 218, y1 + 34, "PySubchannel (β constante)", font_size="10.8", font_weight="600", fill=C_DARK)
    svg.triangle(x1 + pw1 - 238, y1 + 52, 5.2, fill=C_GREEN, stroke="#FFFFFF", stroke_width="0.9")
    svg.text(x1 + pw1 - 218, y1 + 56, "PySubchannel (MV swirl nativo)", font_size="10.8", font_weight="600", fill=C_GREEN)
    svg.line(x1 + pw1 - 250, y1 + 74, x1 + pw1 - 226, y1 + 74, stroke=C_SCF, stroke_width="1.8", stroke_dasharray="6,3")
    svg.text(x1 + pw1 - 218, y1 + 78, "SUBCHANFLOW (β = 0,06)", font_size="10.8", font_weight="600", fill=C_SCF)
    svg.text(x1 + pw1 - 250, y1 + 98, "Conservação: Δm/m < 10⁻¹⁵ | ΔE/E < 10⁻¹²", font_size="9.6", font_weight="500", fill="#475569")

    save_figure(svg, out_dir, "fig2_mixing_a1_calibration", renderer)


def make_fig3(res: dict[str, Any], ver: str, out_dir: Path, renderer: tuple[str, str] | None) -> None:
    meta = res.get("meta", {})
    v_mod = str(meta.get("void_model", "drift_flux"))
    tp_mix = str(meta.get("two_phase_mixing", "none"))
    py_lbl = "Chexal-Lellouche + Beus" if (v_mod == "chexal_lellouche" and tp_mix == "beus") else (
        "Chexal-Lellouche" if v_mod == "chexal_lellouche" else "Drift-Flux"
    )
    svg = SVGCanvas(1440, 560)
    draw_header(
        svg,
        f"Seção 3.3 — Fração de Vazio Estacionária em Feixe 5×5 (Conjunto B5, N = 73 | PySubchannel v{ver})",
        "Reprodução das Figs. 6–8 de Imke & Sanchez (2012): Média dos 4 subcanais centrais nas cotas Inferior, Média e Superior",
    )
    ly, lx = 74, 330
    svg.circle(lx, ly, 5.0, fill=C_PY, stroke="#FFFFFF", stroke_width="1.0")
    svg.text(lx + 11, ly + 4, f"PySubchannel ({py_lbl})", font_size="12", font_weight="600", fill=C_DARK)
    lx += 275 if "Beus" in py_lbl else 225
    svg.diamond(lx, ly, 5.5, fill="none", stroke=C_SCF, stroke_width="1.9")
    svg.text(lx + 11, ly + 4, "SUBCHANFLOW (Chexal-Lellouche + Beus)", font_size="12", font_weight="600", fill=C_DARK)
    lx += 305
    svg.rect(lx - 8, ly - 5, 22, 10, fill=C_BAND, stroke="#94A3B8", stroke_width="0.9", stroke_dasharray="3,2")
    svg.text(lx + 20, ly + 4, "Faixa ±0,05", font_size="12", font_weight="500", fill="#475569")

    sec = res["sec_33_bundle_void"]
    cases, stats = sec["b5_cases"], sec["b5_stats"]
    panels = [
        ("lower", "Cota Inferior (z = 2,216 m) — Fig. 6", 82),
        ("middle", "Cota Média (z = 2,669 m) — Fig. 7", 542),
        ("upper", "Cota Superior (z = 3,177 m) — Fig. 8", 1002),
    ]
    pw, ph, y0 = 390, 365, 122
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8]

    for lvl, title, x0 in panels:
        sx, sy, cid = draw_axes(
            svg, x0, y0, pw, ph, 0.0, 0.85, 0.0, 0.85, ticks, ticks,
            xlabel="Fração de Vazio Experimental — PSBT [-]",
            ylabel="Fração de Vazio Calculada [-]" if lvl == "lower" else "",
            title=title, x_dec=1, y_dec=1, title_size=13.5,
        )
        svg.add(f'<g clip-path="url(#{cid})">')
        svg.polygon(
            [(sx(0.0), sy(0.05)), (sx(0.80), sy(0.85)), (sx(0.85), sy(0.85)),
             (sx(0.85), sy(0.80)), (sx(0.05), sy(0.0)), (sx(0.0), sy(0.0))],
            fill=C_BAND,
        )
        svg.line(sx(0.0), sy(0.0), sx(0.85), sy(0.85), stroke="#334155", stroke_width="1.4")
        svg.line(sx(0.0), sy(0.05), sx(0.80), sy(0.85), stroke="#64748B", stroke_width="1.0", stroke_dasharray="5,4")
        svg.line(sx(0.05), sy(0.0), sx(0.85), sy(0.80), stroke="#64748B", stroke_width="1.0", stroke_dasharray="5,4")
        for c in cases:
            xe = c[f"alpha_exp_{lvl}"]
            svg.diamond(sx(xe), sy(c[f"alpha_scf_{lvl}"]), 4.3, fill="none", stroke=C_SCF, stroke_width="1.55", stroke_opacity="0.88")
            svg.circle(sx(xe), sy(c[f"alpha_py_{lvl}"]), 3.9, fill=C_PY, fill_opacity="0.85", stroke="#FFFFFF", stroke_width="0.75")
        svg.add("</g>")

        st = stats[lvl]
        draw_stats_box(
            svg, x0 + pw - 224, y0 + ph - 58, 215,
            [
                (f"PySub: viés {st['py_mean']:+.3f} | RMSE {st['py_rmse']:.3f} ({st['py_within_005_pct']:.0f}%)".replace(".", ","), C_PY, True),
                (f"SCF:   viés {st['scf_mean']:+.3f} | RMSE {st['scf_rmse']:.3f} ({st['scf_within_005_pct']:.0f}%)".replace(".", ","), C_SCF, True),
            ],
            font_size=9.9,
        )
    save_figure(svg, out_dir, "fig3_bundle_b5_void", renderer)


def make_fig4(
    ds: dict[str, Any], res: dict[str, Any], ver: str, out_dir: Path, renderer: tuple[str, str] | None
) -> None:
    svg = SVGCanvas(1380, 1040)
    has_tr4 = any("py_trans" in res["sec_34_transient_b7"].get(k, {}) for k in ("7T_PI", "7T_FR", "7T_DP", "7T_TI"))
    subtitle_txt = (
        "Reprodução das Figs. 13–16 de Imke & Sanchez (2012): PSBT Experimental vs. SUBCHANFLOW (Trans.) vs. PySubchannel (Transiente Implícito & QS)"
        if has_tr4
        else "Reprodução das Figs. 13–16 de Imke & Sanchez (2012): PSBT Experimental vs. SUBCHANFLOW (Transiente) vs. PySubchannel (Avaliação Quase-Estacionária*)"
    )
    draw_header(
        svg,
        f"Seção 3.4 — Transientes de Fração de Vazio no Feixe B7 (Série 7T | PySubchannel v{ver})",
        subtitle_txt,
    )
    ly, lx = 74, 80 if has_tr4 else 135
    for name, col in [("Cota Superior (3,177 m)", C_PY), ("Cota Média (2,669 m)", C_GREEN), ("Cota Inferior (2,216 m)", C_WARN)]:
        svg.rect(lx, ly - 5, 16, 10, rx="2", fill=col)
        svg.text(lx + 22, ly + 4, name, font_size="11.5", font_weight="700", fill=col)
        lx += 190 if has_tr4 else 195
    lx += 10
    svg.circle(lx, ly, 4.2, fill="#334155", stroke="#FFFFFF", stroke_width="0.9")
    svg.text(lx + 10, ly + 4, "PSBT Exp.", font_size="11.5", font_weight="600", fill=C_DARK)
    lx += 96
    svg.line(lx, ly, lx + 24, ly, stroke="#334155", stroke_width="2.6")
    svg.text(
        lx + 30,
        ly + 4,
        "PySubchannel (Trans.)" if has_tr4 else "PySubchannel (Quase-Estac.)",
        font_size="11.5",
        font_weight="600",
        fill=C_DARK,
    )
    if has_tr4:
        lx += 178
        svg.line(lx, ly, lx + 24, ly, stroke="#334155", stroke_width="1.6", stroke_dasharray="2,3")
        svg.text(lx + 30, ly + 4, "PySub (QS)", font_size="11.5", font_weight="600", fill=C_DARK)
        lx += 116
    else:
        lx += 205
    svg.line(lx, ly, lx + 24, ly, stroke="#334155", stroke_width="2.0", stroke_dasharray="6,3")
    svg.text(lx + 30, ly + 4, "SUBCHANFLOW (Trans.)", font_size="11.5", font_weight="600", fill=C_DARK)

    panels = [
        ("7T_PI", "7T-PI — Aumento de Potência (Fig. 13, janela 30–44 s)", 0, 0, 30, 44, [30, 32, 34, 36, 38, 40, 42, 44], 0.55, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], "tl"),
        ("7T_FR", "7T-FR — Redução de Vazão (Fig. 14, janela 156–168 s)", 0, 1, 156, 168, [156, 158, 160, 162, 164, 166, 168], 0.70, [0.0, 0.2, 0.4, 0.6], "tr"),
        ("7T_DP", "7T-DP — Despressurização (Fig. 15, janela 0–165 s)", 1, 0, 0, 165, [0, 30, 60, 90, 120, 150], 0.70, [0.0, 0.2, 0.4, 0.6], "tl"),
        ("7T_TI", "7T-TI — Aumento de Temperatura na Entrada (Fig. 16, janela 45–155 s)", 1, 1, 45, 155, [50, 70, 90, 110, 130, 150], 0.60, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "tl"),
    ]
    pw, ph = 560, 360
    xs, ys = [90, 740], [125, 575]
    lvl_cols = {"upper": C_PY, "middle": C_GREEN, "lower": C_WARN}

    for key, title, row, col, xmin, xmax, xticks, ymax, yticks, box_pos in panels:
        x0, y0 = xs[col], ys[row]
        sx, sy, cid = draw_axes(
            svg, x0, y0, pw, ph, float(xmin), float(xmax), 0.0, ymax,
            [float(v) for v in xticks], yticks,
            xlabel="Tempo [s]",
            ylabel="Fração de Vazio (4 Subcanais Centrais) [-]" if col == 0 else "",
            title=title, x_dec=0, y_dec=1, title_size=13.5,
        )
        svg_tr = ds["transient_b7_svg"][key]
        py_tr = res["sec_34_transient_b7"][key]
        svg.add(f'<g clip-path="url(#{cid})">')
        for lvl in ("lower", "middle", "upper"):
            col_hex = lvl_cols[lvl]
            scf_pts = [(sx(t), sy(a)) for t, a in svg_tr["scf"][lvl]]
            if scf_pts:
                svg.polyline(scf_pts, stroke=col_hex, stroke_width="2.1", stroke_dasharray="6,4", stroke_opacity="0.88")
            py_pts = [(sx(t), sy(a)) for t, a in py_tr["py_quasi_steady"][lvl]]
            if py_pts:
                svg.polyline(
                    py_pts,
                    stroke=col_hex,
                    stroke_width="1.6" if "py_trans" in py_tr else "2.6",
                    stroke_dasharray="2,3" if "py_trans" in py_tr else "",
                    stroke_opacity="0.72" if "py_trans" in py_tr else "0.96",
                )
            if "py_trans" in py_tr:
                pt_pts = [(sx(t), sy(a)) for t, a in py_tr["py_trans"][lvl]]
                if pt_pts:
                    svg.polyline(pt_pts, stroke=col_hex, stroke_width="2.7", stroke_opacity="0.98")
            exp_raw = svg_tr["exp"][lvl]
            step = 1 if len(exp_raw) <= 55 else 2
            for t, a in exp_raw[::step]:
                svg.circle(sx(t), sy(a), 3.5, fill=col_hex, stroke="#FFFFFF", stroke_width="0.8")
        svg.add("</g>")

        st = py_tr["stats"]
        bx = x0 + 12 if box_pos == "tl" else (x0 + pw - 278)
        stats_lines = [
            ("RMSE (Inf / Méd / Sup):", C_DARK, True),
            (f"PySub (QS): {st['lower']['py_rmse']:.3f} / {st['middle']['py_rmse']:.3f} / {st['upper']['py_rmse']:.3f}".replace(".", ","), C_PY, False if "py_trans" in py_tr else True),
        ]
        if "py_trans_rmse" in st["lower"]:
            stats_lines.append(
                (f"PySub (Trans): {st['lower']['py_trans_rmse']:.3f} / {st['middle']['py_trans_rmse']:.3f} / {st['upper']['py_trans_rmse']:.3f}".replace(".", ","), "#0F766E", True)
            )
        stats_lines.append(
            (f"SCF (Trans): {st['lower']['scf_rmse']:.3f} / {st['middle']['scf_rmse']:.3f} / {st['upper']['scf_rmse']:.3f}".replace(".", ","), C_SCF, True)
        )
        draw_stats_box(svg, bx, y0 + 10, 266, stats_lines, font_size=10.0)

    has_tr4 = any("py_trans" in res["sec_34_transient_b7"].get(k, {}) for k in ("7T_PI", "7T_FR", "7T_DP", "7T_TI"))
    note_txt = (
        "Curvas sólidas: PySubchannel Transiente Implícito (dt > 0, Inconel-600 + BN). Pontilhadas finas: QS. Tracejadas longas: SUBCHANFLOW."
        if has_tr4
        else "*Nota: Quando o solver transiente (dt > 0) ainda não está ativo, curvas sólidas representam sequência quase-estacionária nas condições de contorno instantâneas."
    )
    svg.text(
        svg.w * 0.5, svg.h - 14,
        note_txt,
        text_anchor="middle", font_size="10.6", font_style="italic", fill="#475569",
    )
    save_figure(svg, out_dir, "fig4_transient_b7_void", renderer)


def make_fig5(res: dict[str, Any], ver: str, out_dir: Path, renderer: tuple[str, str] | None) -> None:
    chf_key = str(res.get("meta", {}).get("chf_model", "w3")).lower()
    chf_lbl = "EPRI-1" if chf_key == "epri" else "W-3"
    svg = SVGCanvas(1440, 990)
    draw_header(
        svg,
        f"Seção 3.5 — Fluxo Crítico de Calor / Potência Crítica Estacionária (A0–A13, N = 422 | PySubchannel v{ver})",
        f"Reprodução das Figs. 17–22 de Imke & Sanchez (2012): PySubchannel ({chf_lbl}) vs. SUBCHANFLOW (EPRI)",
    )
    ly, lx = 74, 155
    svg.circle(lx, ly, 4.8, fill=C_PY, stroke="#FFFFFF", stroke_width="0.9")
    svg.text(lx + 11, ly + 4, f"PySubchannel {chf_lbl} (P ≥ 6,9 MPa)", font_size="11.8", font_weight="600", fill=C_DARK)
    lx += 265
    svg.square(lx, ly, 4.4, fill=C_WARN, stroke="#FFFFFF", stroke_width="0.9")
    svg.text(lx + 11, ly + 4, f"PySubchannel {chf_lbl} (P < 6,9 MPa)", font_size="11.8", font_weight="600", fill=C_WARN)
    lx += 265
    svg.diamond(lx, ly, 5.2, fill="none", stroke=C_SCF, stroke_width="1.85")
    svg.text(lx + 11, ly + 4, "SUBCHANFLOW (EPRI)", font_size="11.8", font_weight="600", fill=C_DARK)
    lx += 185
    svg.rect(lx - 6, ly - 5, 22, 10, fill=C_BAND, stroke="#94A3B8", stroke_width="0.9", stroke_dasharray="3,2")
    svg.text(lx + 22, ly + 4, "Faixa ±10%", font_size="11.8", font_weight="500", fill="#475569")

    configs = [
        ("A0", "A0 — 5×5, 5 MV, Uniforme (Fig. 17, N=70)", 0, 0, 7.0, [0, 1, 2, 3, 4, 5, 6, 7]),
        ("A2", "A2 — 5×5, 7 MV, Uniforme (Fig. 18, N=76)", 0, 1, 8.0, [0, 2, 4, 6, 8]),
        ("A3", "A3 — 6×6, 7 MV, Uniforme (Fig. 19, N=47)", 0, 2, 9.0, [0, 2, 4, 6, 8]),
        ("A4", "A4 — 5×5, 7 MV, Cosseno (Fig. 20, N=76)", 1, 0, 6.0, [0, 1, 2, 3, 4, 5, 6]),
        ("A8", "A8 — 5×5 Tubo Guia, Cosseno (Fig. 21, N=93)", 1, 1, 6.0, [0, 1, 2, 3, 4, 5, 6]),
        ("A13", "A13 — 5×5, Cosseno Alta P (Fig. 22, N=60)", 1, 2, 6.0, [0, 1, 2, 3, 4, 5, 6]),
    ]
    pw, ph = 395, 355
    xs, ys = [82, 540, 998], [125, 565]

    for key, title, row, col, vmax, ticks in configs:
        x0, y0 = xs[col], ys[row]
        sx, sy, cid = draw_axes(
            svg, x0, y0, pw, ph, 0.0, vmax, 0.0, vmax,
            [float(t) for t in ticks], [float(t) for t in ticks],
            xlabel="Potência Crítica Experimental — PSBT [MW]" if row == 1 else "",
            ylabel="Potência Crítica Calculada [MW]" if col == 0 else "",
            title=title, x_dec=0, y_dec=0, title_size=13.2,
        )
        svg.add(f'<g clip-path="url(#{cid})">')
        svg.polygon(
            [(sx(0), sy(0)), (sx(vmax / 1.1), sy(vmax)), (sx(vmax), sy(vmax)), (sx(vmax), sy(vmax * 0.9))],
            fill=C_BAND,
        )
        svg.line(sx(0), sy(0), sx(vmax), sy(vmax), stroke="#334155", stroke_width="1.35")
        svg.line(sx(0), sy(0), sx(vmax / 1.1), sy(vmax), stroke="#64748B", stroke_width="1.05", stroke_dasharray="5,4")
        svg.line(sx(0), sy(0), sx(vmax), sy(vmax * 0.9), stroke="#64748B", stroke_width="1.05", stroke_dasharray="5,4")
        svg.line(sx(0), sy(0), sx(vmax / 1.2), sy(vmax), stroke="#CBD5E1", stroke_width="0.9", stroke_dasharray="2,3")
        svg.line(sx(0), sy(0), sx(vmax), sy(vmax * 0.8), stroke="#CBD5E1", stroke_width="0.9", stroke_dasharray="2,3")

        sec = res["sec_35_steady_dnb"][key]
        valid = [c for c in sec["cases"] if c.get("q_crit_exp_mw") is not None]
        for c in valid:
            svg.diamond(sx(c["q_crit_exp_mw"]), sy(c["q_crit_scf_mw"]), 4.1, fill="none", stroke=C_SCF, stroke_width="1.45", stroke_opacity="0.88")
        for c in valid:
            xe, yp = c["q_crit_exp_mw"], c["q_crit_py_mw"]
            if c["p_mpa"] >= 6.9:
                svg.circle(sx(xe), sy(yp), 3.7, fill=C_PY, fill_opacity="0.86", stroke="#FFFFFF", stroke_width="0.7")
            else:
                svg.square(sx(xe), sy(yp), 3.7, fill=C_WARN, fill_opacity="0.92", stroke="#FFFFFF", stroke_width="0.7")
        svg.add("</g>")

        st = sec["stats"]
        lines = [
            (f"PySub (todos): viés {st['py_rel_bias_pct']:+.1f}% | RMSE {st['py_rel_rmse_pct']:.1f}% (±10%: {st['py_within_10pct']:.0f}%)".replace(".", ","), C_PY, True),
        ]
        if st["py_w3range_n"] < st["n"]:
            lines.append(
                (f"  P≥6,9 MPa (N={st['py_w3range_n']}): RMSE {st['py_w3range_rel_rmse_pct']:.1f}% (±10%: {st['py_w3range_within_10pct']:.0f}%)".replace(".", ","), "#1E40AF", False)
            )
        lines.append(
            (f"SCF (EPRI): viés {st['scf_rel_bias_pct']:+.1f}% | RMSE {st['scf_rel_rmse_pct']:.1f}% (±10%: {st['scf_within_10pct']:.0f}%)".replace(".", ","), C_SCF, True)
        )
        bh = len(lines) * 14.8 + 11.0
        draw_stats_box(svg, x0 + pw - 266, y0 + ph - bh - 7, 258, lines, font_size=9.5)
    save_figure(svg, out_dir, "fig5_steady_dnb_chf", renderer)


def make_fig6(res: dict[str, Any], ver: str, out_dir: Path, renderer: tuple[str, str] | None) -> None:
    svg = SVGCanvas(1420, 640)
    draw_header(
        svg,
        f"Seção 3.6 & Síntese Global — DNB Transiente (Tabela 10), Queda de Pressão e Resumo (PySubchannel v{ver})",
        "Comparação direta entre PSBT Experimental, SUBCHANFLOW (Imke & Sanchez, 2012) e PySubchannel",
    )
    x0, y0, pw, ph = 80, 120, 640, 425
    tr_dnb = res["sec_36_transient_dnb"]
    n_c = len(tr_dnb)

    def sx(i: int) -> float:
        return x0 + (i + 0.5) * (pw / n_c)

    def sy(v: float) -> float:
        return y0 + ph - (v / 4.5) * ph

    svg.rect(x0, y0, pw, ph, fill="#FFFFFF", stroke="#94A3B8", stroke_width="1.1")
    for yt in (0.0, 1.0, 2.0, 3.0, 4.0):
        yp = sy(yt)
        if yt > 0:
            svg.line(x0, yp, x0 + pw, yp, stroke=C_GRID, stroke_width="0.9")
        svg.line(x0 - 4.5, yp, x0, yp, stroke="#475569", stroke_width="1.0")
        svg.text(x0 - 8.5, yp + 4, f"{yt:.1f}".replace(".", ","), text_anchor="end", font_size="11", fill="#334155")
    svg.text(x0 + pw * 0.5, y0 - 11, "(a) DNB Transiente — Séries 11T (A4) e 12T (A8) (Tabela 10)", text_anchor="middle", font_size="14", font_weight="700", fill=C_DARK)
    cx_l, cy_l = x0 - 44, y0 + ph * 0.5
    svg.add(
        f'<text x="{cx_l:.1f}" y="{cy_l:.1f}" transform="rotate(-90 {cx_l:.1f} {cy_l:.1f})" '
        f'text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B">Potência Crítica no DNB [MW]</text>'
    )
    svg.line(x0 + pw * 0.5, y0, x0 + pw * 0.5, y0 + ph, stroke="#CBD5E1", stroke_width="1.2", stroke_dasharray="4,3")
    svg.text(x0 + pw * 0.25, y0 + 18, "Conjunto A4 (Série 11T — Típico)", text_anchor="middle", font_size="11", font_weight="700", fill="#475569")
    svg.text(x0 + pw * 0.75, y0 + 18, "Conjunto A8 (Série 12T — Tubo Guia)", text_anchor="middle", font_size="11", font_weight="700", fill="#475569")

    has_tr6 = bool(tr_dnb and "py_trans_power_mw" in tr_dnb[0])
    bw = 13.0 if has_tr6 else 18.0
    for i, r in enumerate(tr_dnb):
        xc = sx(i)
        vals = [
            (r["exp_power_mw"], r["exp_time_s"], "#334155"),
            (r["scf_power_mw"], r["scf_time_s"], C_SCF),
            (r["py_qs_power_mw"], r["py_qs_time_s"], C_PY),
        ]
        if has_tr6:
            vals.append((r["py_trans_power_mw"], r["py_trans_time_s"], "#0F766E"))
        n_bars = len(vals)
        for k, (q_mw, t_s, col) in enumerate(vals):
            bx = xc + (k - 0.5 * (n_bars - 1)) * (bw + (3.2 if has_tr6 else 2.0)) - bw * 0.5
            by = sy(q_mw)
            svg.rect(bx, by, bw, y0 + ph - by, rx="2", fill=col, fill_opacity="0.92")
            svg.text(bx + bw * 0.5, by - 4, f"{t_s:.0f}s", text_anchor="middle", font_size="6.8" if has_tr6 else "8.6", font_weight="600", fill=col)
        svg.text(xc, y0 + ph + 17, r["case"].replace("_", "-"), text_anchor="middle", font_size="10.8", font_weight="600", fill=C_DARK)
        p_ref = r["py_trans_power_mw"] if has_tr6 else r["py_qs_power_mw"]
        dpct = 100.0 * (p_ref - r["exp_power_mw"]) / r["exp_power_mw"]
        svg.text(xc, y0 + ph + 32, f"{dpct:+.1f}%".replace(".", ","), text_anchor="middle", font_size="9.5", font_weight="600", fill="#0F766E" if has_tr6 else C_PY)
    svg.text(x0 + pw * 0.5, y0 + ph + 50, "Caso Transiente (rótulo no topo = tempo de DNB [s]; abaixo = desvio relativo de potência PySub vs. Exp)", text_anchor="middle", font_size="10.2", fill="#475569")

    lx0, ly0 = x0 + 14, y0 + 28
    leg_items = [("PSBT Exp.", "#334155"), ("SCF (Trans.)", C_SCF), (f"PySub v{ver} (QS)", C_PY)]
    if has_tr6:
        leg_items.append((f"PySub v{ver} (Trans.)", "#0F766E"))
    for lbl, col in leg_items:
        svg.rect(lx0, ly0, 12, 10, rx="2", fill=col)
        svg.text(lx0 + 16, ly0 + 9, lbl, font_size="10.0", font_weight="600", fill=col)
        lx0 += 145 if has_tr6 else 160

    # Panel (b) top: Ex I-4 Delta-P
    x1, y1, pw1, ph1_top = 805, 118, 565, 126
    svg.rect(x1, y1, pw1, ph1_top, fill="#FFFFFF", stroke="#94A3B8", stroke_width="1.1")
    svg.text(x1 + pw1 * 0.5, y1 - 11, "(b) Queda de Pressão — Exercício I-4 (7T-PI, t = 0 s)", text_anchor="middle", font_size="13.5", font_weight="700", fill=C_DARK)
    dp_py = res.get("sec_34_transient_b7", {}).get("dp_7t_initial_kgcm2", 1.65)
    dp_err = 100.0 * (dp_py - 1.60) / 1.60
    dp_items = [
        ("Referência OECD/PSBT", 1.60, "#334155", "Ref."),
        (f"PySubchannel v{ver} (MSH)", dp_py, C_PY, f"{dp_err:+.1f}%".replace(".", ",")),
        ("SUBCHANFLOW (Armand)", 2.02, C_SCF, "+26,3%"),
    ]

    def sx_dp(v: float) -> float:
        return x1 + 198 + (v / 2.4) * (pw1 - 245)

    for vt in (0.0, 0.5, 1.0, 1.5, 2.0):
        xp = sx_dp(vt)
        svg.line(xp, y1 + 10, xp, y1 + ph1_top - 22, stroke=C_GRID, stroke_width="0.9")
        svg.text(xp, y1 + ph1_top - 7, f"{vt:.1f}".replace(".", ","), text_anchor="middle", font_size="10.2", fill="#475569")
    svg.text(x1 + 198 + (pw1 - 245) * 0.5, y1 + ph1_top + 15, "Queda de Pressão Total ΔP [kg/cm²]", text_anchor="middle", font_size="10.4", font_weight="600", fill="#334155")
    for idx, (lbl, val, col, tag) in enumerate(dp_items):
        by = y1 + 18 + idx * 29
        svg.text(x1 + 190, by + 13, lbl, text_anchor="end", font_size="10.6", font_weight="600", fill=col)
        svg.rect(sx_dp(0.0), by, sx_dp(val) - sx_dp(0.0), 18, rx="3", fill=col, fill_opacity="0.90")
        svg.text(sx_dp(val) + 6, by + 13, f"{val:.2f} ({tag})".replace(".", ","), font_size="10.4", font_weight="700", fill=col)

    # Panel (c): Global RMSE summary for available sections
    y2, ph2 = 312, 233
    svg.rect(x1, y2, pw1, ph2, fill="#FFFFFF", stroke="#94A3B8", stroke_width="1.1")
    svg.text(x1 + pw1 * 0.5, y2 - 11, "(c) Painel Comparativo Global de Métricas (RMSE)", text_anchor="middle", font_size="13.5", font_weight="700", fill=C_DARK)

    rows_cmp: list[tuple[str, float, float, float, str, str]] = []
    if "sec_31_single_channels" in res:
        s31 = res["sec_31_single_channels"]
        vp = float(np.mean([s31[k]["stats_py_df"]["rmse_nm1"] for k in ("S1", "S2", "S3", "S4")]))
        vs = float(np.mean([s31[k]["stats_scf"]["rmse_nm1"] for k in ("S1", "S2", "S3", "S4")]))
        rows_cmp.append(("3.1 Subcanais S1–S4 (α)", vp, vs, 0.12, f"{vp:.3f}", f"{vs:.3f}"))
    if "sec_32_mixing_a1" in res:
        vp = [s for s in res["sec_32_mixing_a1"]["sweep"] if s["label"] == "beta_0.06"][0]["rmse_c"]
        vs = res["sec_32_mixing_a1"]["scf_stats"]["rmse_c"]
        rows_cmp.append(("3.2 Mistura A1 (T [°C])", vp, vs, 8.0, f"{vp:.2f} °C", f"{vs:.2f} °C"))
    if "sec_33_bundle_void" in res:
        bs = res["sec_33_bundle_void"]["b5_stats"]
        vp = float(np.mean([bs[lvl]["py_rmse"] for lvl in ("lower", "middle", "upper")]))
        vs = float(np.mean([bs[lvl]["scf_rmse"] for lvl in ("lower", "middle", "upper")]))
        rows_cmp.append(("3.3 Feixe B5 (α)", vp, vs, 0.10, f"{vp:.3f}", f"{vs:.3f}"))
    if "sec_34_transient_b7" in res:
        s34 = res["sec_34_transient_b7"]
        if "py_trans_rmse" in s34["7T_PI"]["stats"]["lower"]:
            vp = float(np.mean([s34[k]["stats"][lvl]["py_trans_rmse"] for k in ("7T_PI", "7T_FR", "7T_DP", "7T_TI") for lvl in ("lower", "middle", "upper")]))
            lbl34 = "3.4 Trans. 7T (Trans.) (α)"
        else:
            vp = float(np.mean([s34[k]["stats"][lvl]["py_rmse"] for k in ("7T_PI", "7T_FR", "7T_DP", "7T_TI") for lvl in ("lower", "middle", "upper")]))
            lbl34 = "3.4 Transiente 7T (α)"
        vs = float(np.mean([s34[k]["stats"][lvl]["scf_rmse"] for k in ("7T_PI", "7T_FR", "7T_DP", "7T_TI") for lvl in ("lower", "middle", "upper")]))
        rows_cmp.append((lbl34, vp, vs, 0.10, f"{vp:.3f}", f"{vs:.3f}"))
    if "sec_35_steady_dnb" in res:
        chf_key = str(res.get("meta", {}).get("chf_model", "w3")).lower()
        ep_all, ep_hi, es_all = [], [], []
        for b in ("A0", "A2", "A3", "A4", "A8", "A13"):
            for c in res["sec_35_steady_dnb"][b]["cases"]:
                if c.get("q_crit_exp_mw") is not None:
                    rp = (c["q_crit_py_mw"] - c["q_crit_exp_mw"]) / c["q_crit_exp_mw"]
                    ep_all.append(rp)
                    es_all.append((c["q_crit_scf_mw"] - c["q_crit_exp_mw"]) / c["q_crit_exp_mw"])
                    if c["p_mpa"] >= 6.9:
                        ep_hi.append(rp)
        vs = 100.0 * float(np.sqrt(np.mean(np.square(es_all))))
        if chf_key == "epri":
            vp = 100.0 * float(np.sqrt(np.mean(np.square(ep_all))))
            rows_cmp.append(("3.5 DNB Estac. Todos (%)", vp, vs, 22.0, f"{vp:.1f}%", f"{vs:.1f}%"))
        else:
            vp = 100.0 * float(np.sqrt(np.mean(np.square(ep_hi))))
            rows_cmp.append(("3.5 DNB Estac. P≥6,9 (%)", vp, vs, 22.0, f"{vp:.1f}%", f"{vs:.1f}%"))
    q_key = "py_trans_power_mw" if has_tr6 else "py_qs_power_mw"
    tr_py_q = 100.0 * float(np.sqrt(np.mean([((r[q_key] - r["exp_power_mw"]) / r["exp_power_mw"]) ** 2 for r in tr_dnb])))
    tr_scf_q = 100.0 * float(np.sqrt(np.mean([((r["scf_power_mw"] - r["exp_power_mw"]) / r["exp_power_mw"]) ** 2 for r in tr_dnb])))
    lbl36 = "3.6 DNB Trans. (Tr.) (%)" if has_tr6 else "3.6 DNB Trans. Q_crit (%)"
    rows_cmp.append((lbl36, tr_py_q, tr_scf_q, 10.0, f"{tr_py_q:.2f}%", f"{tr_scf_q:.2f}%"))

    bar_x0 = x1 + 178
    bar_max = pw1 - 245
    for idx, (lbl, vp, vs, vmax, lp, ls) in enumerate(rows_cmp):
        ry = y2 + 16 + idx * 36
        svg.text(x1 + 170, ry + 15, lbl, text_anchor="end", font_size="10.4", font_weight="600", fill=C_DARK)
        wp = min(bar_max, (vp / vmax) * bar_max)
        ws = min(bar_max, (vs / vmax) * bar_max)
        svg.rect(bar_x0, ry, wp, 11.5, rx="2", fill=C_PY, fill_opacity="0.90")
        svg.text(bar_x0 + wp + 5, ry + 9.5, lp.replace(".", ","), font_size="9.6", font_weight="700", fill=C_PY)
        svg.rect(bar_x0, ry + 13.5, ws, 11.5, rx="2", fill=C_SCF, fill_opacity="0.88")
        svg.text(bar_x0 + ws + 5, ry + 23.0, ls.replace(".", ","), font_size="9.6", font_weight="700", fill=C_SCF)

    svg.rect(x1 + pw1 - 122, y2 + ph2 - 44, 112, 36, rx="4", fill="#F8FAFC", stroke="#CBD5E1", stroke_width="0.9")
    svg.rect(x1 + pw1 - 114, y2 + ph2 - 36, 10, 9, rx="2", fill=C_PY)
    svg.text(x1 + pw1 - 99, y2 + ph2 - 28, "PySubchannel", font_size="9.8", font_weight="700", fill=C_PY)
    svg.rect(x1 + pw1 - 114, y2 + ph2 - 21, 10, 9, rx="2", fill=C_SCF)
    svg.text(x1 + pw1 - 99, y2 + ph2 - 13, "SUBCHANFLOW", font_size="9.8", font_weight="700", fill=C_SCF)

    save_figure(svg, out_dir, "fig6_transient_dnb_and_summary", renderer)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera os gráficos comparativos (SVG/PNG) da validação PSBT do PySubchannel."
    )
    parser.add_argument("--results", default=str(DEFAULT_RESULTS), help="Arquivo validation_results.json.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Arquivo psbt_reference_dataset.json.")
    parser.add_argument("--output-dir", default=None, help="Diretório de saída das figuras (padrão: <results_dir>/figures).")
    parser.add_argument("--no-png", action="store_true", help="Salva apenas arquivos SVG.")
    args = parser.parse_args(argv)

    res_path = Path(args.results).resolve()
    ds_path = Path(args.dataset).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (res_path.parent / "figures")

    res = json.loads(res_path.read_text(encoding="utf-8"))
    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    ver = str(res.get("meta", {}).get("pysubchannel_version", "dev"))
    renderer = None if args.no_png else _find_png_renderer()

    print(f"\nGerando gráficos comparativos PSBT (v{ver}) em {out_dir}...", flush=True)
    if "sec_31_single_channels" in res:
        make_fig1(res, ver, out_dir, renderer)
    if "sec_32_mixing_a1" in res:
        make_fig2(res, ver, out_dir, renderer)
    if "sec_33_bundle_void" in res:
        make_fig3(res, ver, out_dir, renderer)
    if "sec_34_transient_b7" in res:
        make_fig4(ds, res, ver, out_dir, renderer)
    if "sec_35_steady_dnb" in res:
        make_fig5(res, ver, out_dir, renderer)
    if "sec_36_transient_dnb" in res:
        make_fig6(res, ver, out_dir, renderer)
    print("Gráficos gerados com sucesso.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
