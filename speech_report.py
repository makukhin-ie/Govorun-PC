#!/usr/bin/env python3
"""
Speech Lab: графики по журналу и отметки «разобрано».

Только стандартная библиотека — работает и там, где нет numpy.

    python speech_report.py                  # открыть отчёт с живыми галочками
    python speech_report.py --static         # только записать report.html
    python speech_report.py --pending        # диктовки, которые ещё не разбирали
    python speech_report.py --mark-reviewed all
    python speech_report.py --mark-reviewed 2026-11-30/11-00-43 ...

Отчёт отдаёт маленький локальный сервер (только 127.0.0.1): так галочки
«разобрано» в таблице сразу пишутся в ~/.govorun/speech/reviewed.txt.
Из Говоруна сервер поднимается пунктом трея «Статистика речи» и живёт,
пока работает программа. Копия страницы лежит в report.html — её можно
открыть и без сервера, но галочки там только для чтения.
"""

from __future__ import annotations

import csv
import html
import json
import secrets
import statistics as st
import sys
import threading
import webbrowser
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LAB_DIR       = Path.home() / ".govorun" / "speech"
LOG_PATH      = LAB_DIR / "speech_log.csv"
REVIEWED_PATH = LAB_DIR / "reviewed.txt"
REPORT_PATH   = LAB_DIR / "report.html"
PORT          = 47822

ROLL = 7   # окно скользящей медианы, диктовок

# Короткие диктовки («ок, отправь») шумят в темпе и голосе: на графиках
# их нет, в таблице разбора — есть.
MIN_WORDS    = 25
MIN_SPEECH_S = 10.0

# Ориентиры. Только то, что подтверждено источником; ссылки — в отчёте.
REF = {
    # Ананьева А. Д. Вариативность темпа речи при чтении // Фонетический
    # лицей, вып. 8, 2023: 53 записи чтения одного текста (CoRuSS)
    "read_artic": (4.7, 8.0),     # слогов/с без пауз
    "read_total": (3.7, 6.3),     # слогов/с с паузами
    # Мороз Г. А., 2024: устные корпуса (интервью, диалектные и билингвальные
    # носители) — общая скорость с паузами, оценки корпусов 3,6–4,7, в среднем 4,1
    "oral_total": (3.6, 4.7), "oral_mean": 4.1,
    # Степанова 2011, по: Мороз Г. А. Скорость русской речи… // Состав
    # науки, 2024: средняя скорость литературной русской речи
    "ru_mean": 5.31,
    # Leung et al., J. of Voice 36(3), 2022: средняя высота в разговоре
    "f0_male": (115, 21), "f0_female": (199, 28),
    # Lennes M., Toivola M. Pitch distributions in a very large corpus of
    # spontaneous Finnish speech // Interspeech 2023, табл. 1: медиана
    # индивидуальных SD высоты — 2,7 полутона и у мужчин, и у женщин;
    # выводы: удобный диапазон — примерно от −5 до +10 полутонов от моды
    "f0_sd_st": 2.7, "comfort_st": (-5, 10),
}


# ============================================================
# Данные
# ============================================================
def read_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    with LOG_PATH.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: r.get("datetime") or "")
    return rows


def reviewed() -> dict[str, str]:
    """{сессия: когда разобрана}"""
    out = {}
    if REVIEWED_PATH.exists():
        for line in REVIEWED_PATH.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("\t")
            if parts and parts[0]:
                out[parts[0]] = parts[1] if len(parts) > 1 else ""
    return out


def _write_reviewed(done: dict[str, str]) -> None:
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    tmp = REVIEWED_PATH.with_suffix(".tmp")
    tmp.write_text("".join(f"{k}\t{v}\n" for k, v in done.items()), encoding="utf-8")
    tmp.replace(REVIEWED_PATH)


_lock = threading.Lock()


def set_reviewed(session: str, done_flag: bool) -> None:
    with _lock:
        done = reviewed()
        if done_flag:
            done.setdefault(session, datetime.now().strftime("%Y-%m-%d %H:%M"))
        else:
            done.pop(session, None)
        _write_reviewed(done)


def pending() -> list[dict]:
    done = reviewed()
    return [r for r in read_log() if r.get("session") not in done]


def mark_reviewed(sessions: list[str]) -> int:
    if sessions == ["all"]:
        sessions = [r["session"] for r in read_log()]
    with _lock:
        done = reviewed()
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        new = [s for s in sessions if s and s not in done]
        for s in new:
            done[s] = stamp
        if new:
            _write_reviewed(done)
    return len(new)


def num(r: dict, k: str) -> float | None:
    try:
        v = r.get(k, "")
        return float(v) if v not in ("", None, "None") else None
    except ValueError:
        return None


def is_full(r: dict) -> bool:
    w, sp = num(r, "words"), num(r, "speech_s")
    return (w or 0) >= MIN_WORDS and (sp or 0) >= MIN_SPEECH_S


def pct_of(r: dict, k: str, base: str) -> float | None:
    a, b = num(r, k), num(r, base)
    return (a / b - 1) * 100 if a is not None and b else None


def pitch_side(r: dict, side: str) -> float | None:
    """Полутоны вниз (down) или вверх (up) от средней высоты."""
    v = num(r, f"pitch_{side}_st")
    if v is not None:
        return v
    import math
    f, m = num(r, "pitch_p5_hz" if side == "down" else "pitch_p95_hz"), num(r, "pitch_median_hz")
    return 12 * math.log2(f / m) if f and m else None


def ts(r: dict) -> datetime | None:
    try:
        return datetime.strptime((r.get("datetime") or "")[:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


# ============================================================
# Статистика
# ============================================================
def rolling_median(vals: list[float | None], w: int = ROLL) -> list[float | None]:
    out = []
    for i in range(len(vals)):
        win = [v for v in vals[max(0, i - w + 1): i + 1] if v is not None]
        out.append(st.median(win) if len(win) >= 3 else None)
    return out


def quartiles(vals: list[float]) -> tuple[float, float]:
    if len(vals) < 4:
        return (min(vals), max(vals)) if vals else (0, 0)
    q = st.quantiles(vals, n=4)
    return q[0], q[2]


def fmt(v, d=0) -> str:
    if v is None:
        return "—"
    return f"{v:,.{d}f}".replace(",", " ").replace(".", ",")


def period_mean(rows: list[dict], key: str, days: int = 7, back: int = 0):
    now = datetime.now()
    lo, hi = now - timedelta(days=days * (back + 1)), now - timedelta(days=days * back)
    vals = [num(r, key) for r in rows if (t := ts(r)) and lo <= t < hi]
    vals = [v for v in vals if v is not None]
    return st.mean(vals) if vals else None


# ============================================================
# Графики (SVG)
# ============================================================
W, H = 760, 230
PL, PR, PT, PB = 52, 16, 16, 30


def _frame(rows, lo, hi, unit):
    n = len(rows)
    def x(i): return PL + (W - PL - PR) * (0.5 if n == 1 else i / (n - 1))
    def y(v): return PT + (H - PT - PB) * (1 - (v - lo) / (hi - lo))
    out = [f'<svg viewBox="0 0 {W} {H}" role="img">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        yy = y(v)
        out.append(f'<line class="grid" x1="{PL}" x2="{W-PR}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
        out.append(f'<text class="ax" x="{PL-6}" y="{yy+4:.1f}" text-anchor="end">{fmt(v, 0 if hi-lo > 20 else 1)}</text>')
    if unit:
        out.append(f'<text class="ax" x="{PL+4}" y="{PT-4}">{html.escape(unit)}</text>')
    last_day, last_x = None, -999.0
    one_day = len({(r.get("datetime") or "")[:10] for r in rows}) == 1
    for i, r in enumerate(rows):
        dt = r.get("datetime") or ""
        day = dt[:10]
        if one_day:
            label = dt[11:16] if x(i) - last_x > 40 else None
        else:
            label = f"{day[8:10]}.{day[5:7]}" if day != last_day and x(i) - last_x > 46 else None
        if label:
            out.append(f'<text class="ax" x="{x(i):.1f}" y="{H-8}" text-anchor="middle">{label}</text>')
            last_x = x(i)
        last_day = day
    if one_day and rows:
        d = (rows[0].get("datetime") or "")[:10]
        out.append(f'<text class="ax" x="{W-PR}" y="{PT-4}" text-anchor="end">{d[8:10]}.{d[5:7]}.{d[:4]}</text>')
    return out, x, y


def _bounds(vals, extra=()):
    allv = [v for v in vals if v is not None] + [v for v in extra if v is not None]
    if not allv:
        return None
    lo, hi = min(allv), max(allv)
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    pad = (hi - lo) * 0.08
    lo2, hi2 = lo - pad, hi + pad
    if lo >= 0 and lo2 < 0:
        lo2 = 0
    return lo2, hi2


def chart(rows: list[dict], series: list[dict], unit: str = "",
          ref: tuple[float, float, str] | None = None,
          corridor: bool = True, mean_line: bool = False,
          ref_line: tuple[float, str] | None = None) -> str:
    """Точки по диктовкам, вертикальные полоски «от и до» внутри диктовки,
    скользящая медиана, свой коридор и необязательная полоса-ориентир."""
    if not rows:
        return '<p class="empty">Пока нет данных.</p>'
    vals = []
    for s in series:
        for r in rows:
            for k in (s["key"], s.get("lo"), s.get("hi")):
                if k:
                    vals.append(num(r, k))
    b = _bounds(vals, (ref[:2] if ref else ()) + ((ref_line[0],) if ref_line else ()))
    if b is None or all(v is None for v in vals):
        return '<p class="empty">Пока нет значений — появятся со следующих диктовок.</p>'
    lo, hi = b
    out, x, y = _frame(rows, lo, hi, unit)
    legend = []
    if ref:
        out.append(f'<rect class="ref" x="{PL}" width="{W-PL-PR}" y="{y(ref[1]):.1f}" height="{max(1, y(ref[0])-y(ref[1])):.1f}"/>')
        legend.append(f'<span class="lg ref"><i></i>{html.escape(ref[2])}</span>')
    if ref_line:
        yy = y(ref_line[0])
        out.append(f'<line class="refline" x1="{PL}" x2="{W-PR}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
        legend.append(f'<span class="lg refline"><i></i>{html.escape(ref_line[1])}</span>')
    main = [v for v in (num(r, series[0]["key"]) for r in rows) if v is not None]
    if corridor and len(main) >= 4:
        q1, q3 = quartiles(main)
        out.append(f'<rect class="band" x="{PL}" width="{W-PL-PR}" y="{y(q3):.1f}" height="{max(1, y(q1)-y(q3)):.1f}"/>')
        legend.append('<span class="lg band"><i></i>ваш обычный коридор (средние 50 % диктовок)</span>')
    if mean_line and main:
        mv = st.mean(main)
        out.append(f'<line class="mean" x1="{PL}" x2="{W-PR}" y1="{y(mv):.1f}" y2="{y(mv):.1f}"/>')
        legend.append(f'<span class="lg mean"><i></i>среднее за всё время: {fmt(mv, 0)}</span>')
    for si, s in enumerate(series):
        cls = f"s{si+1}"
        sv = [num(r, s["key"]) for r in rows]
        if s.get("lo") and s.get("hi"):
            thick = " thick" if s.get("thick") else ""
            for i, r in enumerate(rows):
                a, bb = num(r, s["lo"]), num(r, s["hi"])
                if a is not None and bb is not None:
                    tip = f'{(r.get("datetime") or "")[:16]} · {s.get("range_label","от и до")}: {fmt(a,1)}–{fmt(bb,1)}'
                    out.append(f'<line class="whisk {cls}{thick}" x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(a):.1f}" y2="{y(bb):.1f}"><title>{html.escape(tip)}</title></line>')
            legend.append(f'<span class="lg bar {cls}"><i></i>{html.escape(s.get("range_label","от и до"))}</span>')
        rm = rolling_median(sv)
        pts = [f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(rm) if v is not None]
        if len(pts) >= 2:
            out.append(f'<polyline class="trend {cls}" points="{" ".join(pts)}"/>')
        for i, (r, v) in enumerate(zip(rows, sv)):
            if v is None:
                continue
            tip = f'{(r.get("datetime") or "")[:16]} · {s["label"]}: {fmt(v, 1)}'
            out.append(f'<circle class="dot {cls}" cx="{x(i):.1f}" cy="{y(v):.1f}" r="3.8"><title>{html.escape(tip)}</title></circle>')
        legend.append(f'<span class="lg {cls}"><i></i>{html.escape(s["label"])}</span>')
    if len(rows) >= 3:
        legend.append(f'<span class="lg line"><i></i>линия — медиана последних {ROLL} диктовок</span>')
    out.append("</svg>")
    return "".join(out) + f'<div class="legend">{"".join(legend)}</div>'


def spread(rows: list[dict], lo_of, hi_of, unit: str, label: str, tip_of,
           ref: tuple[float, float, str] | None = None) -> str:
    """Полоска на диктовку от lo до hi вокруг нуля (своя середина)."""
    rows = [r for r in rows if lo_of(r) is not None and hi_of(r) is not None]
    if not rows:
        return '<p class="empty">Пока нет значений — появятся со следующих диктовок.</p>'
    los, his = [lo_of(r) for r in rows], [hi_of(r) for r in rows]
    lo, hi = _bounds(los + his, (0,) + (ref[:2] if ref else ()))
    out, x, y = _frame(rows, lo, hi, unit)
    legend = []
    if ref:
        out.append(f'<rect class="ref" x="{PL}" width="{W-PL-PR}" y="{y(ref[1]):.1f}" height="{max(1, y(ref[0])-y(ref[1])):.1f}"/>')
        legend.append(f'<span class="lg ref"><i></i>{html.escape(ref[2])}</span>')
    out.append(f'<line class="zero" x1="{PL}" x2="{W-PR}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    for i, r in enumerate(rows):
        a, b = los[i], his[i]
        tip = f'{(r.get("datetime") or "")[:16]} · {tip_of(r)}'
        out.append(f'<line class="whisk s1 thick" x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(a):.1f}" y2="{y(b):.1f}"><title>{html.escape(tip)}</title></line>')
        for v in (a, b):
            out.append(f'<circle class="dot s1" cx="{x(i):.1f}" cy="{y(v):.1f}" r="3.2"><title>{html.escape(tip)}</title></circle>')
    legend.append(f'<span class="lg bar s1"><i></i>{html.escape(label)}</span>')
    for vals in (los, his):
        rm = rolling_median(vals)
        pts = [f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(rm) if v is not None]
        if len(pts) >= 2:
            out.append(f'<polyline class="trend s1" points="{" ".join(pts)}"/>')
    if len(rows) >= 3:
        legend.append(f'<span class="lg line"><i></i>линии — медиана последних {ROLL} диктовок, снизу и сверху</span>')
    out.append("</svg>")
    return "".join(out) + f'<div class="legend">{"".join(legend)}</div>'


def stacked(rows: list[dict], parts: list[tuple[str, str, str]]) -> str:
    """Столбик на диктовку, части в сумме 100 %. parts: (ключ|None, подпись, класс).
    Ключ None — остаток до 100."""
    rows = [r for r in rows if any(num(r, k) is not None for k, _, _ in parts if k)]
    if not rows:
        return '<p class="empty">Пока нет значений.</p>'
    out, x, y = _frame(rows, 0, 100, "%")
    n = len(rows)
    bw = max(4.0, min(28.0, (W - PL - PR) / max(n, 1) * 0.6))
    for i, r in enumerate(rows):
        base = 0.0
        known = sum(num(r, k) or 0 for k, _, _ in parts if k)
        for k, label, cls in parts:
            v = (num(r, k) or 0) if k else max(0.0, 100 - known)
            if v <= 0:
                continue
            tip = f'{(r.get("datetime") or "")[:16]} · {label}: {fmt(v,0)} %'
            out.append(f'<rect class="stk {cls}" x="{x(i)-bw/2:.1f}" width="{bw:.1f}" y="{y(base+v):.1f}" height="{y(base)-y(base+v):.1f}"><title>{html.escape(tip)}</title></rect>')
            base += v
    out.append("</svg>")
    legend = "".join(f'<span class="lg {c}"><i></i>{html.escape(l)}</span>' for _, l, c in parts)
    return "".join(out) + f'<div class="legend">{legend}</div>'


def stats_line(rows: list[dict], key: str, d: int = 0, unit: str = "", what: str = "Среднее") -> str:
    vals = [v for v in (num(r, key) for r in rows) if v is not None]
    if not vals:
        return ""
    q1, q3 = quartiles(vals)
    a, b = period_mean(rows, key), period_mean(rows, key, back=1)
    week = ""
    if a is not None:
        week = f" · за 7 дней {fmt(a, d)}{unit}"
        if b is not None:
            week += f" (неделей раньше {fmt(b, d)})"
    usual = f" · обычно от {fmt(q1, d)} до {fmt(q3, d)}" if len(vals) >= 4 else ""
    return f'<p class="stat">{what} {fmt(st.mean(vals), d)}{unit}{usual}{week}</p>'


# ============================================================
# Страница
# ============================================================
CSS = """
:root{--bg:#fbfaf7;--fg:#1f2328;--mute:#666b70;--grid:#e6e3dc;--card:#fff;--line:#e6e3dc;
--s1:#2f62d6;--s2:#d9772b;--s3:#9aa0a6;--band:rgba(47,98,214,.10);--ref:rgba(46,160,90,.13);--refl:#2ea05a;--mean:#8a8f94}
@media (prefers-color-scheme:dark){:root{--bg:#16181b;--fg:#e8e6e1;--mute:#9aa0a6;--grid:#2b2f34;
--card:#1e2125;--line:#2b2f34;--s1:#7ea2ff;--s2:#f0a462;--s3:#5f656b;--band:rgba(126,162,255,.14);--ref:rgba(80,200,120,.13);--refl:#5fcf8a;--mean:#9aa0a6}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:820px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:30px 0 4px}
.sub,.stat,.empty,.note,.refnote{color:var(--mute);margin:2px 0 8px}.stat{font-size:14px;color:var(--fg)}
.refnote{font-size:13px;border-left:3px solid var(--refl);padding-left:8px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin:16px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.tile b{display:block;font-size:22px}.tile>span{color:var(--mute);font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
svg{width:100%;height:auto;display:block}
.grid{stroke:var(--grid);stroke-width:1}.ax{fill:var(--mute);font-size:11px}
.band{fill:var(--band)}.ref{fill:var(--ref)}.zero{stroke:var(--mute);stroke-width:1}
.refline{stroke:var(--refl);stroke-width:1.5;stroke-dasharray:6 4}.mean{stroke:var(--mean);stroke-width:1.5;stroke-dasharray:5 4}
.dot{stroke:var(--card);stroke-width:1}.dot.s1{fill:var(--s1)}.dot.s2{fill:var(--s2)}
.whisk{stroke-width:2.5;opacity:.4;stroke-linecap:round}.whisk.thick{stroke-width:9;opacity:.28}
.whisk.s1{stroke:var(--s1)}.whisk.s2{stroke:var(--s2)}
.trend{fill:none;stroke-width:2;opacity:.8}.trend.s1{stroke:var(--s1)}.trend.s2{stroke:var(--s2)}
.stk.s1{fill:var(--s1)}.stk.s2{fill:var(--s2)}.stk.s3{fill:var(--s3);opacity:.5}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12px;color:var(--mute);margin-top:6px}
.lg i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
.lg.s1 i{background:var(--s1)}.lg.s2 i{background:var(--s2)}.lg.s3 i{background:var(--s3)}
.lg.band i{background:var(--band);border-radius:2px}.lg.ref i{background:var(--ref);border-radius:2px;outline:1px solid var(--refl)}
.lg.bar i{width:4px;height:12px;border-radius:2px;opacity:.5}.lg.bar.s1 i{background:var(--s1)}
.lg.line i{width:14px;height:2px;border-radius:0;background:var(--mute);vertical-align:3px}
.lg.refline i{width:14px;height:0;border-radius:0;border-top:2px dashed var(--refl);vertical-align:3px}
.lg.mean i{width:14px;height:0;border-radius:0;border-top:2px dashed var(--mean);vertical-align:3px}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:5px 6px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--mute);font-weight:500}
td input{width:16px;height:16px;cursor:pointer}.wrap{overflow-x:auto}
.src{font-size:12px;color:var(--mute)}.src a{color:var(--mute)}
"""

JS = """
const TOKEN = %s;
document.querySelectorAll('input[data-s]').forEach(cb => cb.addEventListener('change', async () => {
  if (!TOKEN) { cb.checked = !cb.checked; alert('Отмечать можно, когда отчёт открыт из трея Говоруна («Статистика речи»).'); return; }
  cb.disabled = true;
  try {
    const r = await fetch('/review', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({session: cb.dataset.s, done: cb.checked, token: TOKEN})});
    if (!r.ok) throw new Error(r.status);
    const j = await r.json();
    document.getElementById('pending').textContent = j.pending;
  } catch (e) { cb.checked = !cb.checked; alert('Не сохранилось: ' + e); }
  cb.disabled = false;
}));
"""


def build_html(token: str | None = None) -> str:
    all_rows = read_log()
    rows = [r for r in all_rows if is_full(r)]       # для графиков
    n_short = len(all_rows) - len(rows)
    done = reviewed()
    n_pending = sum(1 for r in all_rows if r.get("session") not in done)
    last_t = all_rows[-1].get("datetime", "")[:16] if all_rows else "—"
    speech_min = sum(num(r, "speech_s") or 0 for r in all_rows) / 60

    tiles = [
        (str(len(all_rows)), "диктовок в журнале"),
        (fmt(speech_min, 0) + " мин", "чистой речи, без пауз"),
        (fmt(period_mean(rows, "syllables_per_s"), 1), "слогов в секунду без пауз, среднее за 7 дней"),
        (fmt(period_mean(rows, "pauses_at_boundary_pct"), 0) + " %", "пауз на границе фразы, за 7 дней"),
        (f'<span id="pending">{n_pending}</span>', "ещё не разобрано — см. «Разбор» внизу"),
    ]

    # Паразиты
    agg: dict[str, int] = {}
    agg7: dict[str, int] = {}
    week_ago = datetime.now() - timedelta(days=7)
    for r in rows:
        try:
            d = json.loads(r.get("fillers") or "{}")
        except Exception:
            d = {}
        recent = (t := ts(r)) is not None and t >= week_ago
        for k, v in d.items():
            agg[k] = agg.get(k, 0) + int(v)
            if recent:
                agg7[k] = agg7.get(k, 0) + int(v)
    words_all = sum(num(r, "words") or 0 for r in rows) or 1
    top = sorted(agg.items(), key=lambda kv: -kv[1])[:15]
    ftab = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td><td>{fmt(1000*v/words_all,1)}</td><td>{agg7.get(k,0)}</td></tr>"
        for k, v in top) or '<tr><td colspan="4">Пока пусто</td></tr>'

    last = all_rows[-40:][::-1]
    ltab = "".join(
        "<tr>"
        f"<td>{html.escape((r.get('datetime') or '')[:16])}{'' if is_full(r) else ' <small>коротко</small>'}</td>"
        f"<td>{fmt(num(r,'duration_s'),0)}</td><td>{fmt(num(r,'words'),0)}</td>"
        f"<td>{fmt(num(r,'syllables_per_s'),1)}</td>"
        f"<td>{fmt(num(r,'pauses_at_boundary_pct'),0)}</td>"
        f"<td>{fmt(num(r,'pitch_p5_hz'),0)}–{fmt(num(r,'pitch_p95_hz'),0)}</td>"
        f"<td>{fmt(num(r,'fillers_per_1000'),0)}</td>"
        f"<td><input type='checkbox' data-s='{html.escape(r.get('session') or '')}'"
        f"{' checked' if r.get('session') in done else ''}></td></tr>"
        for r in last)

    ra, rt, m5 = REF["read_artic"], REF["read_total"], REF["ru_mean"]
    (fm, fsd), (ff, ffsd) = REF["f0_male"], REF["f0_female"]

    body = f"""
<main>
<h1>Speech Lab</h1>
<p class="sub">Диктовки Говоруна. Последняя диктовка: {html.escape(last_t)}.<br>
Страница собрана: {datetime.now():%d.%m.%Y %H:%M}. Наведите на точку или полоску — появятся дата и значение.
{f"<br>Коротких диктовок на графиках нет — меньше {MIN_WORDS} слов или {MIN_SPEECH_S:.0f} с речи, цифры по ним случайны. Таких сейчас: {n_short}. В таблице «Разбор» они есть с пометкой «коротко»." if n_short else ""}</p>
<div class="tiles">{''.join(f'<div class="tile"><b>{v}</b><span>{l}</span></div>' for v, l in tiles)}</div>

<h2>Темп без пауз</h2>
<p class="note">Слоги в секунду, пока вы говорите, — паузы от 0,25 с не считаются. Точка — диктовка целиком,
вертикальная полоска — как менялся темп внутри неё: от медленных мест до быстрых (окна по 3 секунды,
крайние 10 % с каждой стороны отрезаны).</p>
{stats_line(rows, 'syllables_per_s', 1, ' слога/с')}
<p class="refnote">Для ориентира: при чтении вслух без пауз — от {fmt(ra[0],1)} до {fmt(ra[1],0)} слогов в секунду
(Ананьева, 2023), средняя скорость русской речи — {fmt(m5,1)} слога в секунду (Степанова, 2011).
Раздумья сюда не входят — они в паузах, поэтому сравнивать с чтением здесь осмысленнее, чем в общем темпе.
Но это всё равно приблизительно: норму для диктовки я не нашёл.</p>
<div class="card">{chart(rows, [dict(key='syllables_per_s', lo='local_rate_p10', hi='local_rate_p90', label='слогов в секунду, диктовка', range_label='темп внутри диктовки: от медленных мест до быстрых')], 'слогов/с', ref=(ra[0], ra[1], 'чтение вслух, без пауз'))}</div>

<h2>Общий темп, с паузами</h2>
<p class="note">Те же слоги, но на всё время от первого до последнего слова.</p>
{stats_line(rows, 'syllables_per_s_total', 1, ' слога/с')}
<p class="refnote">Ориентир здесь слабый. Чтение вслух (от {fmt(rt[0],1)} до {fmt(rt[1],1)} слога в секунду, Ананьева, 2023)
не подходит: у читающего текст уже перед глазами, ему не нужно думать. Ближе устные интервью — в среднем
{fmt(REF['oral_mean'],1)}, по разным корпусам от {fmt(REF['oral_total'][0],1)} до {fmt(REF['oral_total'][1],1)}
(Мороз, 2024; это диалектные и билингвальные записи). Диктовка с раздумьями медленнее и их, поэтому главный
ориентир — ваш собственный коридор.</p>
<div class="card">{chart(rows, [dict(key='syllables_per_s_total', label='слогов в секунду с паузами')], 'слогов/с', ref=(REF['oral_total'][0], REF['oral_total'][1], 'устные интервью (Мороз, 2024)'))}</div>

<h2>Размах темпа внутри диктовки</h2>
<p class="note">Ноль — ваш обычный темп в этой диктовке (середина по 3-секундным окнам). Нижний край полоски —
насколько медленнее вы говорили в самых медленных местах, верхний — насколько быстрее в самых быстрых
(крайние 10 % окон с каждой стороны отрезаны). Длинная полоска — темп заметно меняется, короткая — идёт ровно.
Сами места с текстом — в events.json диктовки (fastest_spot, slowest_spot).</p>
{stats_line(rows, 'local_rate_cv_pct', 0, ' %', 'Разброс темпа (стандартное отклонение от среднего) в среднем')}
<p class="refnote">Нормы, насколько темп должен меняться, я не нашёл. Ориентир — ваш собственный размах: если вы
сознательно замедляете важное и ускоряете проходное, полоски станут длиннее.</p>
<div class="card">{spread(rows, lambda r: pct_of(r, 'local_rate_p10', 'local_rate_p50'), lambda r: pct_of(r, 'local_rate_p90', 'local_rate_p50'), '% от своего темпа', 'от медленных мест до быстрых', lambda r: f"медленные места {fmt(pct_of(r,'local_rate_p10','local_rate_p50'),0)} %, быстрые +{fmt(pct_of(r,'local_rate_p90','local_rate_p50'),0)} %, середина {fmt(num(r,'local_rate_p50'),1)} слога/с, разброс {fmt(num(r,'local_rate_cv_pct'),0)} %")}</div>

<h2>Где стоят паузы</h2>
<p class="note">Сколько пауз от 0,5 с стоит на границе фразы — там, где модель пунктуации поставила точку или запятую.
Остальные стоят внутри фразы.</p>
{stats_line(rows, 'pauses_at_boundary_pct', 0, ' %')}
<p class="refnote">Пауза внутри фразы бывает двух видов. Осознанная — перед важным словом, чтобы его ждали: она полезна.
Поиск слова — когда мысль ещё не готова: её стоит убирать. Скрипт их не различает — он видит только знаки препинания.
Поэтому это не оценка «чем больше, тем лучше», а подсказка, куда смотреть: самые длинные паузы со словами до и после —
в events.json диктовки, там видно, какая из них какая.</p>
<div class="card">{chart(rows, [dict(key='pauses_at_boundary_pct', label='на границе фразы, %')], '%')}</div>

<h2>Сколько пауз</h2>
<p class="note">Пауз в минуту. Где стояли самые длинные и какие слова были до и после — в events.json каждой диктовки.</p>
{stats_line(rows, 'pauses_2_per_min', 1, ' в мин')}
<p class="refnote">Надёжной нормы частоты пауз я не нашёл. Ориентир — ваш коридор и то, где паузы стоят (график выше).</p>
<div class="card">{chart(rows, [dict(key='pauses_2_per_min', label='от 2 с'), dict(key='pauses_05_per_min', label='от 0,5 с')], 'в минуту', corridor=False)}</div>

<h2>Высота и диапазон голоса</h2>
<p class="note">Точка — средняя высота. Широкая полоска — диапазон: от нижней до верхней границы,
где голос был 90 % времени (крайние 5 % сверху и снизу отрезаны — это срывы и, например, чих).</p>
{stats_line(rows, 'pitch_median_hz', 0, ' Гц', 'Средняя высота')}{stats_line(rows, 'pitch_range_st', 1, ' полутона', 'Ширина диапазона в среднем')}
<p class="refnote">Для ориентира: средняя высота в разговоре у мужчин {fm} Гц, обычно ±{fsd}; у женщин {ff} Гц, ±{ffsd}
(Leung и др., 2022). Ширина диапазона в спонтанной речи — около 9 полутонов в этой мерке: это мой пересчёт из разброса 2,7 полутона (Lennes, Toivola, 2023), если считать распределение близким к нормальному, — 2 × 1,645 × 2,7 ≈ 9.</p>
<div class="card">{chart(rows, [dict(key='pitch_median_hz', lo='pitch_p5_hz', hi='pitch_p95_hz', thick=True, label='средняя высота, Гц', range_label='диапазон голоса в диктовке')], 'Гц', corridor=False)}</div>

<h2>Вниз и вверх от средней</h2>
<p class="note">Тот же диапазон, но в полутонах от вашей средней высоты в этой диктовке: нижний край — насколько
вы опускались, верхний — насколько поднимались (крайние 5 % снизу и сверху отрезаны). Ноль — средняя высота.</p>
{stats_line(rows, 'pitch_down_st', 1, ' полутона', 'Вниз в среднем')}{stats_line(rows, 'pitch_up_st', 1, ' полутона', 'Вверх в среднем')}
<p class="refnote">Зелёная полоса — где, по Lennes и Toivola (2023), голос обычно ходит в спонтанной речи: примерно
от 5 полутонов ниже самой частой высоты до 10 выше. Вверх места больше, чем вниз, — это нормально. У них отсчёт
от самой частой высоты, здесь — от средней, поэтому совпадение приблизительное.</p>
<div class="card">{spread(rows, lambda r: pitch_side(r, 'down'), lambda r: pitch_side(r, 'up'), 'полутоны', 'от нижней границы до верхней', lambda r: f"вниз {fmt(pitch_side(r,'down'),1)}, вверх +{fmt(pitch_side(r,'up'),1)} полутона, средняя {fmt(num(r,'pitch_median_hz'),0)} Гц", ref=(REF['comfort_st'][0], REF['comfort_st'][1], 'обычная зона в спонтанной речи (Lennes, Toivola, 2023)'))}</div>

<h2>Подвижность голоса</h2>
<p class="note">Насколько ходит высота: стандартное отклонение в полутонах. Точка — диктовка целиком. Полоска — то же
по 10-секундным кускам: нижний край — самые ровные куски, верхний — самые живые (крайние 10 % отрезаны).
Чем выше, тем меньше монотонности.</p>
{stats_line(rows, 'pitch_sd_st', 1, ' полутона')}
<p class="refnote">Для ориентира: в большом корпусе спонтанной финской речи (больше 8 тысяч говорящих) у половины людей
разброс высоты меньше 2,7 полутона, у половины — больше; одинаково у мужчин и у женщин (Lennes, Toivola, 2023).
Высоту там мерили так же — Praat, в два прохода.</p>
<div class="card">{chart(rows, [dict(key='pitch_sd_st', lo='pitch_win_sd_p10', hi='pitch_win_sd_p90', label='разброс высоты за диктовку, полутоны', range_label='по 10-секундным кускам: от ровных до живых')], 'полутоны', corridor=False, ref_line=(REF['f0_sd_st'], 'середина по говорящим — 2,7 (Lennes, Toivola, 2023)'))}</div>

<h2>Слова-паразиты</h2>
<p class="note">На 1000 слов, по словарю fillers.txt. Скрипт считает все совпадения — привычка это или живая речь, решаете вы.</p>
{stats_line(rows, 'fillers_per_1000', 0, ' на 1000 слов')}
<div class="card">{chart(rows, [dict(key='fillers_per_1000', label='на 1000 слов')], 'на 1000 слов', mean_line=True)}</div>
<div class="card wrap" style="margin-top:10px"><table>
<tr><th>Слово</th><th>Всего</th><th>На 1000 слов</th><th>За 7 дней</th></tr>{ftab}</table></div>

<h2>Разбор</h2>
<p class="note">«Разобрано» значит, что вы (или ИИ) уже посмотрели диктовку: где стояли паузы, какие слова повторялись.
Так в следующий раз видно, что нового. Отметить — галочка в последней колонке; работает, когда отчёт открыт из трея
Говоруна («Статистика речи»). Отметки хранятся в reviewed.txt рядом с журналом.</p>
<div class="card wrap"><table>
<tr><th>Когда</th><th>Сек</th><th>Слов</th><th>Слогов/с</th><th>Пауз на месте, %</th><th>Голос, Гц</th><th>Паразиты /1000</th><th>Разобрано</th></tr>{ltab}</table></div>

<p class="note" style="margin-top:24px">Это только цифры. Глубже — что за ними стоит, где пауза посреди мысли, какие слова
повторяются по привычке — разберёт ИИ: покажите ему speech_log.csv и папки сессий.</p>
<p class="src">Источники ориентиров: Ананьева А. Д. Вариативность темпа речи при чтении // Фонетический лицей, вып. 8, 2023 ·
Мороз Г. А. Скорость русской речи на основе билингвальных и диалектных устных корпусов // Состав науки, 2024 (там же данные Степановой, 2011) ·
Leung Y. et al. Speaking fundamental frequencies of adult speakers of Australian English… // Journal of Voice 36(3), 2022 ·
Lennes M., Toivola M. Pitch distributions in a very large corpus of spontaneous Finnish speech // Interspeech 2023.</p>
</main>"""

    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Speech Lab</title><style>{CSS}</style></head><body>{body}
<script>{JS % json.dumps(token)}</script></body></html>"""


def build_report(open_browser: bool = False) -> Path:
    """Статическая копия: галочки только для чтения."""
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_html(None), encoding="utf-8")
    if open_browser:
        webbrowser.open(REPORT_PATH.as_uri())
    return REPORT_PATH


# ============================================================
# Локальный сервер: страница + галочки
# ============================================================
_server: ThreadingHTTPServer | None = None
_token = secrets.token_urlsafe(16)


class _Handler(BaseHTTPRequestHandler):
    def _host_ok(self) -> bool:
        # Защита от подмены адреса: принимаем только обращения к самому себе
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1", "localhost")

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._send(403, b"forbidden", "text/plain")
        if self.path.split("?")[0] in ("/", "/index.html"):
            return self._send(200, build_html(_token).encode("utf-8"), "text/html; charset=utf-8")
        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if not self._host_ok() or self.path != "/review":
            return self._send(403, b"forbidden", "text/plain")
        try:
            n = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(min(n, 10_000)) or b"{}")
        except Exception:
            return self._send(400, b"bad request", "text/plain")
        if data.get("token") != _token or not isinstance(data.get("session"), str):
            return self._send(403, b"forbidden", "text/plain")
        set_reviewed(data["session"], bool(data.get("done")))
        body = json.dumps({"ok": True, "pending": len(pending())}).encode()
        self._send(200, body, "application/json")

    def log_message(self, *args) -> None:
        pass


def serve(open_browser: bool = True) -> str:
    """Поднять сервер (один раз за запуск) и открыть отчёт. Возвращает адрес."""
    global _server
    if _server is None:
        try:
            _server = ThreadingHTTPServer(("127.0.0.1", PORT), _Handler)
        except OSError:
            _server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=_server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{_server.server_address[1]}/"
    try:
        build_report(open_browser=False)
    except Exception:
        pass
    if open_browser:
        webbrowser.open(url)
    return url


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Speech Lab: отчёт и отметки «разобрано»")
    ap.add_argument("--static", action="store_true", help="только записать report.html")
    ap.add_argument("--no-open", action="store_true", help="не открывать браузер")
    ap.add_argument("--pending", action="store_true", help="неразобранные диктовки (JSON-строки)")
    ap.add_argument("--mark-reviewed", nargs="+", metavar="SESSION", help="отметить разобранными; all — все")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.pending:
        for r in pending():
            print(json.dumps(r, ensure_ascii=False))
    elif a.mark_reviewed:
        print(f"Отмечено: {mark_reviewed(a.mark_reviewed)}")
    elif a.static:
        print(build_report(open_browser=not a.no_open))
    else:
        print(f"Отчёт: {serve(open_browser=not a.no_open)}  (Ctrl+C — выход)")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
