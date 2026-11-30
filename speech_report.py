#!/usr/bin/env python3
"""
Speech Lab: графики по журналу и отметки «разобрано».

Только стандартная библиотека — работает и там, где нет numpy.

    python speech_report.py                  # собрать отчёт и открыть в браузере
    python speech_report.py --no-open        # только собрать
    python speech_report.py --pending        # диктовки, которые ещё не разбирали
    python speech_report.py --mark-reviewed all
    python speech_report.py --mark-reviewed 2026-11-30/11-00-43 ...

Отчёт — один файл ~/.govorun/speech/report.html, без интернета.
Отметки «разобрано» — ~/.govorun/speech/reviewed.txt: одна сессия на строку.
Их ставит тот, кто разбирал записи (вы или ИИ), чтобы в следующий раз
смотреть только новое.
"""

from __future__ import annotations

import csv
import html
import json
import statistics as st
import sys
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path

LAB_DIR       = Path.home() / ".govorun" / "speech"
LOG_PATH      = LAB_DIR / "speech_log.csv"
REVIEWED_PATH = LAB_DIR / "reviewed.txt"
REPORT_PATH   = LAB_DIR / "report.html"

ROLL = 7   # окно скользящей медианы, диктовок


# ============================================================
# Данные
# ============================================================
def read_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    with LOG_PATH.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def reviewed() -> dict[str, str]:
    """{сессия: когда разобрана}"""
    out = {}
    if REVIEWED_PATH.exists():
        for line in REVIEWED_PATH.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("\t")
            if parts and parts[0]:
                out[parts[0]] = parts[1] if len(parts) > 1 else ""
    return out


def pending() -> list[dict]:
    done = reviewed()
    return [r for r in read_log() if r.get("session") not in done]


def mark_reviewed(sessions: list[str]) -> int:
    done = reviewed()
    if sessions == ["all"]:
        sessions = [r["session"] for r in read_log()]
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    new = [s for s in sessions if s and s not in done]
    if new:
        LAB_DIR.mkdir(parents=True, exist_ok=True)
        with REVIEWED_PATH.open("a", encoding="utf-8") as f:
            for s in new:
                f.write(f"{s}\t{stamp}\n")
    return len(new)


def num(r: dict, k: str) -> float | None:
    try:
        v = r.get(k, "")
        return float(v) if v not in ("", None, "None") else None
    except ValueError:
        return None


# ============================================================
# Статистика
# ============================================================
def rolling_median(vals: list[float | None], w: int = ROLL) -> list[float | None]:
    out = []
    for i in range(len(vals)):
        win = [v for v in vals[max(0, i - w + 1): i + 1] if v is not None]
        out.append(st.median(win) if len(win) >= min(3, w) else None)
    return out


def quartiles(vals: list[float]) -> tuple[float, float]:
    if len(vals) < 4:
        return (min(vals), max(vals)) if vals else (0, 0)
    q = st.quantiles(vals, n=4)
    return q[0], q[2]


def fmt(v, d=0) -> str:
    if v is None:
        return "—"
    s = f"{v:,.{d}f}".replace(",", " ")
    return s.replace(".", ",")


def period_means(rows: list[dict], key: str, days: int = 7):
    """Среднее за последние N дней и за N дней до них."""
    now = datetime.now()
    a, b = [], []
    for r in rows:
        try:
            t = datetime.strptime(r["datetime"][:19], "%Y-%m-%d %H:%M:%S")
        except Exception:
            continue
        v = num(r, key)
        if v is None:
            continue
        if t >= now - timedelta(days=days):
            a.append(v)
        elif t >= now - timedelta(days=2 * days):
            b.append(v)
    return (st.mean(a) if a else None, st.mean(b) if b else None, len(a))


# ============================================================
# SVG
# ============================================================
W, H = 760, 230
PL, PR, PT, PB = 52, 16, 14, 30


def chart(rows: list[dict], series: list[dict], unit: str = "",
          band_key: str | None = None) -> str:
    """Точки по диктовкам слева направо, усы (мин–макс внутри диктовки),
    скользящая медиана и серая полоса «обычного коридора» (25–75 %)."""
    n = len(rows)
    if n == 0:
        return '<p class="empty">Пока нет данных.</p>'
    allv = []
    for s in series:
        for r in rows:
            for k in (s["key"], s.get("lo"), s.get("hi")):
                if k:
                    v = num(r, k)
                    if v is not None:
                        allv.append(v)
    if not allv:
        return '<p class="empty">Нет значений.</p>'
    lo, hi = min(allv), max(allv)
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad
    if min(allv) >= 0 and lo < 0:
        lo = 0

    def x(i): return PL + (W - PL - PR) * (0.5 if n == 1 else i / (n - 1))
    def y(v): return PT + (H - PT - PB) * (1 - (v - lo) / (hi - lo))

    out = [f'<svg viewBox="0 0 {W} {H}" role="img">']
    # сетка и подписи оси Y
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        yy = y(v)
        out.append(f'<line class="grid" x1="{PL}" x2="{W-PR}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
        out.append(f'<text class="ax" x="{PL-6}" y="{yy+4:.1f}" text-anchor="end">{fmt(v, 0 if hi-lo > 20 else 1)}</text>')
    if unit:
        out.append(f'<text class="ax" x="{PL}" y="{PT-2}">{html.escape(unit)}</text>')
    # подписи дат по оси X — там, где начинается новый день
    last_day, last_x = None, -999
    for i, r in enumerate(rows):
        day = (r.get("datetime") or "")[:10]
        if day != last_day and x(i) - last_x > 46:
            out.append(f'<text class="ax" x="{x(i):.1f}" y="{H-8}" text-anchor="middle">{day[8:10]}.{day[5:7]}</text>')
            last_x = x(i)
        last_day = day
    # коридор 25–75 % первой серии
    if band_key:
        vals = [v for v in (num(r, band_key) for r in rows) if v is not None]
        if len(vals) >= 4:
            q1, q3 = quartiles(vals)
            out.append(f'<rect class="band" x="{PL}" width="{W-PL-PR}" y="{y(q3):.1f}" height="{max(1, y(q1)-y(q3)):.1f}"/>')
    for si, s in enumerate(series):
        cls = f"s{si+1}"
        vals = [num(r, s["key"]) for r in rows]
        # усы
        if s.get("lo") and s.get("hi"):
            for i, r in enumerate(rows):
                a, b = num(r, s["lo"]), num(r, s["hi"])
                if a is not None and b is not None:
                    out.append(f'<line class="whisk {cls}" x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(a):.1f}" y2="{y(b):.1f}"/>')
        # скользящая медиана
        rm = rolling_median(vals)
        pts = [f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(rm) if v is not None]
        if len(pts) >= 2:
            out.append(f'<polyline class="trend {cls}" points="{" ".join(pts)}"/>')
        # точки
        for i, (r, v) in enumerate(zip(rows, vals)):
            if v is None:
                continue
            tip = f'{r.get("datetime","")[:16]} · {s["label"]}: {fmt(v, 1)}'
            out.append(f'<circle class="dot {cls}" cx="{x(i):.1f}" cy="{y(v):.1f}" r="3.6"><title>{html.escape(tip)}</title></circle>')
    out.append("</svg>")
    legend = "".join(f'<span class="lg s{i+1}"><i></i>{html.escape(s["label"])}</span>'
                     for i, s in enumerate(series))
    return "".join(out) + f'<div class="legend">{legend}<span class="lg band"><i></i>обычный коридор (25–75 %)</span></div>' \
        if band_key else "".join(out) + f'<div class="legend">{legend}</div>'


def stats_line(rows: list[dict], key: str, d: int = 0, unit: str = "") -> str:
    vals = [v for v in (num(r, key) for r in rows) if v is not None]
    if not vals:
        return ""
    q1, q3 = quartiles(vals)
    a, b, n7 = period_means(rows, key)
    delta = ""
    if a is not None and b is not None:
        delta = f" · 7 дней: {fmt(a, d)} (неделей раньше {fmt(b, d)})"
    elif a is not None:
        delta = f" · 7 дней: {fmt(a, d)}"
    return (f'<p class="stat">Среднее {fmt(st.mean(vals), d)}{unit} · обычно от {fmt(q1, d)} '
            f'до {fmt(q3, d)}{unit}{delta}</p>')


# ============================================================
# Отчёт
# ============================================================
CSS = """
:root{--bg:#fbfaf7;--fg:#1f2328;--mute:#6b7075;--grid:#e6e3dc;--card:#fff;--line:#e6e3dc;
--s1:#2f62d6;--s2:#d9772b;--band:rgba(47,98,214,.10)}
@media (prefers-color-scheme:dark){:root{--bg:#16181b;--fg:#e8e6e1;--mute:#9aa0a6;--grid:#2b2f34;
--card:#1e2125;--line:#2b2f34;--s1:#7ea2ff;--s2:#f0a462;--band:rgba(126,162,255,.14)}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:820px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 4px}
.sub,.stat,.empty,.note{color:var(--mute);margin:2px 0 8px}.stat{font-size:14px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:16px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.tile b{display:block;font-size:22px}.tile span{color:var(--mute);font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
svg{width:100%;height:auto;display:block}
.grid{stroke:var(--grid);stroke-width:1}.ax{fill:var(--mute);font-size:11px}
.band{fill:var(--band)}.dot{stroke:var(--card);stroke-width:1}
.dot.s1{fill:var(--s1)}.dot.s2{fill:var(--s2)}
.whisk{stroke-width:2;opacity:.35}.whisk.s1{stroke:var(--s1)}.whisk.s2{stroke:var(--s2)}
.trend{fill:none;stroke-width:2;opacity:.8}.trend.s1{stroke:var(--s1)}.trend.s2{stroke:var(--s2)}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--mute);margin-top:4px}
.lg i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
.lg.s1 i{background:var(--s1)}.lg.s2 i{background:var(--s2)}.lg.band i{background:var(--band);border-radius:2px}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:5px 6px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--mute);font-weight:500}
.wrap{overflow-x:auto}
"""


def build_report(open_browser: bool = True) -> Path:
    rows = read_log()
    rows.sort(key=lambda r: r.get("datetime") or "")
    done = reviewed()

    total_speech = sum(num(r, "speech_s") or 0 for r in rows) / 60
    n_pending = sum(1 for r in rows if r.get("session") not in done)
    tiles = [
        (str(len(rows)), "диктовок"),
        (fmt(total_speech, 0) + " мин", "чистой речи"),
        (fmt(period_means(rows, "wpm_speech")[0], 0), "сл/мин без пауз, 7 дней"),
        (fmt(period_means(rows, "pauses_2_per_min")[0], 1), "пауз ≥2 с в минуту, 7 дней"),
        (str(n_pending), "ещё не разобрано"),
    ]

    # Паразиты по всем диктовкам
    agg: dict[str, int] = {}
    agg7: dict[str, int] = {}
    week_ago = datetime.now() - timedelta(days=7)
    for r in rows:
        try:
            d = json.loads(r.get("fillers") or "{}")
        except Exception:
            d = {}
        try:
            recent = datetime.strptime(r["datetime"][:19], "%Y-%m-%d %H:%M:%S") >= week_ago
        except Exception:
            recent = False
        for k, v in d.items():
            agg[k] = agg.get(k, 0) + int(v)
            if recent:
                agg7[k] = agg7.get(k, 0) + int(v)
    words_all = sum(num(r, "words") or 0 for r in rows) or 1
    top = sorted(agg.items(), key=lambda kv: -kv[1])[:15]
    ftab = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td><td>{fmt(1000*v/words_all,1)}</td><td>{agg7.get(k,0)}</td></tr>"
        for k, v in top) or '<tr><td colspan="4">Пока пусто</td></tr>'

    last = rows[-30:][::-1]
    ltab = "".join(
        "<tr>"
        f"<td>{html.escape((r.get('datetime') or '')[:16])}</td>"
        f"<td>{fmt(num(r,'duration_s'),0)}</td><td>{fmt(num(r,'words'),0)}</td>"
        f"<td>{fmt(num(r,'wpm_speech'),0)}</td><td>{fmt(num(r,'pauses_2_per_min'),1)}</td>"
        f"<td>{fmt(num(r,'pitch_range_st'),1)}</td><td>{fmt(num(r,'fillers_per_1000'),0)}</td>"
        f"<td>{'✓' if r.get('session') in done else ''}</td></tr>"
        for r in last)

    body = f"""
<main>
<h1>Speech Lab</h1>
<p class="sub">Диктовки Говоруна · обновлено {datetime.now():%d.%m.%Y %H:%M}. Точка — одна диктовка,
линия — медиана последних {ROLL}, наведите на точку, чтобы увидеть дату и значение.</p>
<div class="tiles">{''.join(f'<div class="tile"><b>{v}</b><span>{l}</span></div>' for v, l in tiles)}</div>

<h2>Темп без пауз</h2>
<p class="note">Слова в минуту чистой речи. Ус — от самого медленного до самого быстрого куска внутри диктовки.</p>
{stats_line(rows, 'wpm_speech', 0, ' сл/мин')}
<div class="card">{chart(rows, [dict(key='wpm_speech', lo='segment_wpm_min', hi='segment_wpm_max', label='сл/мин без пауз')], 'сл/мин', 'wpm_speech')}</div>

<h2>Выходы из своего темпа</h2>
<p class="note">Доля кусков диктовки, которые быстрее или медленнее её собственной медианы больше чем на четверть.</p>
<div class="card">{chart(rows, [dict(key='segments_fast_pct', label='быстрее, %'), dict(key='segments_slow_pct', label='медленнее, %')], '%')}</div>

<h2>Паузы</h2>
<p class="note">Сколько пауз в минуту. Где именно они стоят — в events.json каждой диктовки.</p>
{stats_line(rows, 'pauses_2_per_min', 1, '/мин')}
<div class="card">{chart(rows, [dict(key='pauses_2_per_min', label='≥ 2 с'), dict(key='pauses_05_per_min', label='≥ 0,5 с')], 'в минуту')}</div>

<h2>Высота голоса</h2>
<p class="note">Средняя высота в Гц. Ус — от 5-го до 95-го процента: в этих пределах голос ходит почти всё время.</p>
{stats_line(rows, 'pitch_median_hz', 0, ' Гц')}
<div class="card">{chart(rows, [dict(key='pitch_median_hz', lo='pitch_p5_hz', hi='pitch_p95_hz', label='средняя, Гц')], 'Гц', 'pitch_median_hz')}</div>

<h2>Диапазон голоса</h2>
<p class="note">Ширина диапазона в полутонах, без крайних 5 % сверху и снизу.</p>
{stats_line(rows, 'pitch_range_st', 1, ' полутона')}
<div class="card">{chart(rows, [dict(key='pitch_range_st', label='полутонов')], 'полутоны', 'pitch_range_st')}</div>

<h2>Живые и монотонные участки</h2>
<p class="note">Доля 10-секундных окон, где высота почти не меняется (монотонно) или заметно ходит (живо).</p>
<div class="card">{chart(rows, [dict(key='lively_pct', label='живо, %'), dict(key='monotone_pct', label='монотонно, %')], '%')}</div>

<h2>Слова-паразиты</h2>
<p class="note">По словарю fillers.txt. Скрипт считает все совпадения — привычка это или живая речь, решаете вы.</p>
{stats_line(rows, 'fillers_per_1000', 0, ' на 1000 слов')}
<div class="card">{chart(rows, [dict(key='fillers_per_1000', label='на 1000 слов')], 'на 1000 слов', 'fillers_per_1000')}</div>
<div class="card wrap" style="margin-top:10px"><table>
<tr><th>Слово</th><th>Всего</th><th>На 1000 слов</th><th>За 7 дней</th></tr>{ftab}</table></div>

<h2>Последние диктовки</h2>
<div class="card wrap"><table>
<tr><th>Когда</th><th>Сек</th><th>Слов</th><th>Сл/мин</th><th>Паузы ≥2 с</th><th>Диапазон</th><th>Паразиты /1000</th><th>Разобрано</th></tr>{ltab}</table></div>

<p class="note" style="margin-top:24px">Это только цифры. Разобрать, что за ними стоит — где пауза посреди мысли,
какие слова повторяются по привычке, — можно с ИИ: покажите ему speech_log.csv и папки сессий.</p>
</main>"""

    page = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Speech Lab</title><style>{CSS}</style></head><body>{body}</body></html>"""
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(page, encoding="utf-8")
    if open_browser:
        webbrowser.open(REPORT_PATH.as_uri())
    return REPORT_PATH


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Speech Lab: отчёт и отметки «разобрано»")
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
    else:
        print(build_report(open_browser=not a.no_open))
