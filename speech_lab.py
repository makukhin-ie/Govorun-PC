#!/usr/bin/env python3
"""
Speech Lab — дневник речи для Говоруна. Включается в трее:
«Тренировка речи: сохранять записи».

После каждой диктовки складывает в ~/.govorun/speech/:

    sessions/2026-11-30/14-05-12/
        audio.ogg       звук (Opus, ~0,2 МБ за минуту)
        raw.txt         что услышала модель — до пунктуации, чисел и замен
        final.txt       что вставилось
        segments.json   куски по паузам: начало, конец, текст
        metrics.json    все цифры этой диктовки
        events.json     выбросы: самые быстрые и медленные куски, длинные
                        паузы, пики и провалы высоты голоса, повторы слов
    speech_log.csv      одна строка на диктовку — для трендов, не чистится

Скрипт только считает. Толковать цифры — дело человека или ИИ, которому
вы их покажете. Папки сессий старше SPEECH_LAB_DAYS дней удаляются,
журнал speech_log.csv остаётся.

Высота голоса считается через praat-parselmouth. Не установлен — эти
поля будут пустыми, остальное посчитается.

Отдельно от Говоруна:
    python speech_lab.py --analyze запись.wav      # цифры по любому файлу
    python speech_lab.py --rebuild                 # пересчитать все сессии
                                                   # (после правки fillers.txt)
Графики и отметки «разобрано» — в speech_report.py.
"""

from __future__ import annotations

import csv
import difflib
import json
import re
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

SCRIPT_DIR   = Path(__file__).resolve().parent
LAB_DIR      = Path.home() / ".govorun" / "speech"
SESSIONS_DIR = LAB_DIR / "sessions"
LOG_PATH     = LAB_DIR / "speech_log.csv"
FILLERS_PATH = SCRIPT_DIR / "fillers.txt"

FRAME_MS        = 20      # окно анализа громкости
MICRO_GAP_SEC   = 0.25    # провалы короче — ещё речь (стыки слов, смычки)
PAUSE_SHORT_SEC = 0.5     # пауза, которую слышно
PAUSE_LONG_SEC  = 2.0     # длинная пауза
PITCH_WIN_SEC   = 10.0    # окно для «монотонно / живо»
MONOTONE_ST     = 1.5     # разброс высоты в окне меньше — монотонно
LIVELY_ST       = 3.0     # больше — живо
SEG_MIN_SEC     = 3.0     # куски короче не участвуют в рейтинге темпа
SEG_MIN_WORDS   = 5
LOCAL_WIN_SEC   = 3.0     # окно для темпа внутри диктовки
LOCAL_STEP_SEC  = 0.5
LOCAL_MIN_SPEECH = 1.5    # в окне должно быть хотя бы столько речи

_WORD   = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
_VOWELS = re.compile(r"[аеёиоуыэюя]", re.IGNORECASE)

FILLERS_TEMPLATE = r"""
# Словарь слов-паразитов для Speech Lab
#
# Скрипт считает всё, что здесь записано. Решает, что из этого привычка,
# а что живая речь, человек — или ИИ, которому вы покажете цифры.
# Лингвисты (М. Кронгауз) напоминают: лишних слов в языке нет, слово
# становится паразитом, когда превращается в привычку. Поэтому смотрите
# на частоту и на место (в конце фразы, подряд, вместо паузы), а не на
# сам факт.
#
# Группы — по словарю «Прагматические маркеры русской повседневной речи»
# (СПбГУ, под ред. Н. В. Богдановой-Бегларян, 2021). Самые типичные для
# любой устной речи, по этому словарю: вот, там, как бы, так, да.
#
# Формат:  название = регулярное выражение
# Ищется в тексте модели (raw.txt): строчные буквы, без пунктуации.
# Префикс final: — поиск в итоговом тексте с пунктуацией (так ловятся
# «вот.» на месте точки и «да,» посреди фразы).
# Строки с # и пустые игнорируются. Правьте под себя: закомментируйте
# лишнее, добавьте своё в раздел «Личное». После правки старые сессии
# пересчитываются командой  python speech_lab.py --rebuild

# --- Звуки-заполнители (модель пишет их не всегда) ---
э / эм / м-м / а-а = \b(?:э+|эм+|м{2,}|а-а+|хм+)\b

# --- Заполнители паузы, пока ищется слово ---
это самое = \bэто самое\b
как его / её / их = \bкак (?:его|её|ее|их)\b
или там = \bили там\b
там (вставка) = \bтам\b
такой / такая (вставка) = final:,\s*так(?:ой|ая|ое|ие),

# --- Начало и конец фразы, смена темы ---
вот = \bвот\b
вот. (в конце фразы) = final:\bвот[.!?…](?=\s|$)
ну = \bну\b
значит = \bзначит\b
короче / короче говоря = \bкороче(?: говоря)?\b
так вот / ну так = \b(?:так вот|ну так)\b
в общем / в целом = \bв (?:общем|целом)(?: то)?\b
кстати = \bкстати\b
да (посреди фразы) = final:\w,\s*да,
окей / ок = \b(?:окей|ок)\b
и так далее / и всё такое = \b(?:и так далее|и всё такое|и все такое|и тому подобное)\b

# --- Самоправка ---
то есть = \bто есть\b
в смысле = \bв смысле\b
иначе говоря / другими словами = \b(?:иначе говоря|другими словами)\b

# --- Обращения к собеседнику ---
знаешь / знаете = \bзнаеш?ь\b|\bзнаете\b
понимаешь / понимаете = \bпонимаешь\b|\bпонимаете\b
слушай / смотри = \b(?:слушай|слушайте|смотри|смотрите)\b

# --- Смягчение и неуверенность ---
как бы = \bкак бы\b(?! (?:ни|не)\b)
типа / типа того = \bтипа(?: того)?\b
скажем / допустим / условно = \b(?:скажем|допустим|условно)\b
так сказать / как говорится = \b(?:так сказать|как говорится)\b
грубо говоря = \bгрубо говоря\b
какой-то / что-то = \b(?:как(?:ой|ая|ое|ие|ого|ую|им|их)|что|чем)[- ]то\b
я не знаю = \bя не знаю\b
плюс-минус = \bплюс[- ]минус\b
в принципе = \bв принципе\b
на самом деле = \bна самом деле\b
собственно = \bсобственно(?: говоря)?\b
вообще = \bвообще(?: то)?\b
по сути / по факту = \bпо (?:сути|факту)\b
практически / фактически = \b(?:практически|фактически)\b
получается = \bполучается\b
соответственно = \bсоответственно\b
просто = \bпросто\b
честно говоря / по правде говоря = \b(?:честно|по правде) говоря\b
опять же = \bопять же\b

# --- Разговорное (в рабочей речи обычно лишнее) ---
реально / конкретно / чисто = \b(?:реально|конкретно|чисто)\b
походу / по ходу = \bпо ?ходу\b
блин = \bблин\b

# --- Личное ---
# сюда — свои слова, которые заметили за собой
"""


# ============================================================
# Словарь паразитов
# ============================================================
def load_fillers() -> list[tuple[str, str, re.Pattern]]:
    """[(название, 'raw'|'final', шаблон)]. Нет файла — создаём шаблон."""
    if not FILLERS_PATH.exists():
        try:
            FILLERS_PATH.write_text(FILLERS_TEMPLATE, encoding="utf-8")
        except Exception as e:
            print(f"[!] Speech Lab: не удалось создать {FILLERS_PATH.name}: {e}")
    try:
        lines = FILLERS_PATH.read_text(encoding="utf-8").splitlines()
    except Exception:
        lines = FILLERS_TEMPLATE.splitlines()

    out = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, rx = (s.strip() for s in line.split("=", 1))
        where = "raw"
        if rx.startswith("final:"):
            where, rx = "final", rx[len("final:"):]
        try:
            out.append((name, where, re.compile(rx, re.IGNORECASE)))
        except re.error as e:
            print(f"[!] Speech Lab: плохое выражение для «{name}»: {e}")
    return out


# ============================================================
# Паузы и громкость
# ============================================================
def _voice_mask(audio: np.ndarray, sr: int):
    """Громкость по кадрам 20 мс и маска «говорит / молчит».
    Порог — тот же, что у нарезки Говоруна: от шума комнаты вверх."""
    frame = int(sr * FRAME_MS / 1000)
    n = audio.size // frame
    if n == 0:
        return np.zeros(0), np.zeros(0, dtype=bool), frame
    frames = audio[: n * frame].reshape(n, frame).astype(np.float64)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    floor = float(np.quantile(rms, 0.05))
    top   = float(np.quantile(rms, 0.90))
    if top <= floor * 2:
        voiced = np.ones(n, dtype=bool)
    else:
        voiced = rms >= floor + (top - floor) * 0.12
    return rms, voiced, frame


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Отрезки подряд идущих True: [(начало, конец)) в кадрах."""
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


# ============================================================
# Высота голоса
# ============================================================
def _pitch(audio: np.ndarray, sr: int):
    """(время, Гц) только для звонких кадров, шаг 10 мс. None — нет parselmouth."""
    try:
        import parselmouth
    except ImportError:
        return None
    snd = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=sr)
    # Два прохода: первый широкий, второй — в границах этого голоса
    # (от 0,75 нижней четверти до 1,5 верхней). С одним широким проходом
    # трекер то и дело «проваливается» на октаву вниз на концах слов,
    # и диапазон раздувается на 5–7 полутонов
    p = snd.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=500.0)
    f0 = p.selected_array["frequency"]
    voiced = f0[f0 > 0]
    if voiced.size >= 50:
        q1, q3 = np.quantile(voiced, [0.25, 0.75])
        p = snd.to_pitch(time_step=0.01, pitch_floor=max(50.0, 0.75 * q1),
                         pitch_ceiling=1.5 * q3)
        f0 = p.selected_array["frequency"]
    t  = p.xs()
    keep = f0 > 0
    return t[keep], f0[keep]


def _st(f: np.ndarray, ref: float) -> np.ndarray:
    return 12.0 * np.log2(f / ref)


# ============================================================
# Подсчёт
# ============================================================
def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def _segment_at(segments: list[dict], t: float) -> int | None:
    for i, s in enumerate(segments):
        if s["start"] <= t <= s["end"]:
            return i
    return None


def _ctx(segments: list[dict], t: float, before: bool = True) -> str:
    """Текст куска, в котором (или рядом с которым) лежит момент t."""
    i = _segment_at(segments, t)
    if i is None:
        cands = [k for k, s in enumerate(segments)
                 if (s["end"] <= t if before else s["start"] >= t)]
        if not cands:
            return ""
        i = cands[-1] if before else cands[0]
    return segments[i]["text"]


def _said(segments: list[dict], t: float, voiced: np.ndarray, fsec: float) -> int:
    """Сколько слов сказано к моменту t. Время слов модель не отдаёт, поэтому
    место внутри куска оцениваем по звучащему времени: если до t прозвучала
    треть речи куска — значит, сказана треть его слов. Тишина в счёт не идёт,
    иначе пауза в конце куска «съезжала» бы на середину текста."""
    said = 0.0
    for s in segments:
        a, b = int(s["start"] / fsec), int(s["end"] / fsec)
        cut = min(max(int(t / fsec), a), b)
        total = float(voiced[a:b].sum())
        if total > 0:
            said += len(s["text"].split()) * float(voiced[a:cut].sum()) / total
    return int(round(said))


def _around(segments: list[dict], t: float, voiced: np.ndarray, fsec: float,
            n: int = 8) -> tuple[str, str]:
    """Слова до и после момента t."""
    flat = [w for s in segments for w in s["text"].split()]
    k = _said(segments, t, voiced, fsec)
    return " ".join(flat[max(0, k - n):k]), " ".join(flat[k:k + n])


def _boundary_flags(raw_words: list[str], final_text: str) -> list[bool | None] | None:
    """Для каждого слова модели: стоит ли после него знак препинания в итоговом
    тексте (. , ! ? ; : … —). Слова сопоставляются по совпадению, а не по
    номеру: числа и словарь замен меняют их количество. None — пунктуации
    в тексте нет вовсе (выключена), судить не по чему."""
    toks = re.findall(r"[0-9A-Za-zА-Яа-яЁё-]+[^\sA-Za-zА-Яа-яЁё0-9]*", final_text)
    if not toks or not re.search(r"[.,!?;:…]", final_text):
        return None
    fw = [re.sub(r"[^0-9a-zа-яё-]", "", t.lower()) for t in toks]
    ends = [bool(re.search(r"[.,!?;:…—]$", t)) for t in toks]
    flags: list[bool | None] = [None] * len(raw_words)
    sm = difflib.SequenceMatcher(None, raw_words, fw, autojunk=False)
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            flags[a + k] = ends[b + k]
    return flags


def _nuclei(audio: np.ndarray, sr: int) -> np.ndarray | None:
    """Моменты слогов по звуку: пики громкости гласных, между соседними —
    провал хотя бы на 1,5 дБ, не ближе 80 мс. Текст не нужен — поэтому так
    видно, где внутри куска речь шла быстрее, а где медленнее.
    На записях Ивана считает 0,9–1,05 слога на каждую гласную текста."""
    try:
        import parselmouth
    except ImportError:
        return None
    snd = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=sr)
    inten = snd.to_intensity(minimum_pitch=120.0, time_step=0.005)
    iv, t = inten.values[0], inten.xs()
    if iv.size < 10:
        return np.array([])
    thr = float(np.quantile(iv, 0.99)) - 25.0
    half = 8                                       # ±40 мс — локальный максимум
    cand = [i for i in range(half, iv.size - half)
            if iv[i] >= thr and iv[i] == iv[i - half:i + half + 1].max()]
    kept: list[int] = []
    for i in cand:
        if kept:
            j = kept[-1]
            dip = min(iv[j], iv[i]) - float(iv[j:i + 1].min())
            if t[i] - t[j] < 0.08 or dip < 1.5:
                if iv[i] > iv[j]:
                    kept[-1] = i                   # оставляем более громкий
                continue
        kept.append(i)
    return t[kept]


def compute(audio: np.ndarray, sr: int, segments: list[dict],
            raw_text: str, final_text: str) -> tuple[dict, dict]:
    """Все цифры по одной диктовке. Возвращает (метрики, выбросы)."""
    m: dict = {}
    ev: dict = {}
    dur = audio.size / sr
    m["duration_s"] = round(dur, 2)

    # --- Паузы ---
    rms, voiced, frame = _voice_mask(audio, sr)
    fsec = frame / sr
    vruns = _runs(voiced)
    if vruns:
        first, last = vruns[0][0], vruns[-1][1]
        active = (last - first) * fsec
        gaps = [((b0 - a1) * fsec, a1 * fsec)                 # (длина, начало)
                for (a0, a1), (b0, b1) in zip(vruns, vruns[1:])]
        # Провалы короче MICRO_GAP_SEC — стыки слов и смычки согласных, это
        # ещё речь. Иначе время речи занижается, а темп артикуляции завышается
        speech = active - sum(g for g, _ in gaps if g >= MICRO_GAP_SEC)
        # Маска речи: звук плюс короткие провалы внутри неё
        sp = np.zeros_like(voiced)
        sp[first:last] = True
        for g, st0 in gaps:
            if g >= MICRO_GAP_SEC:
                a0 = int(round(st0 / fsec))
                sp[a0:a0 + int(round(g / fsec))] = False
    else:
        active = speech = 0.0
        gaps = []
        sp = voiced
    m["active_s"] = round(active, 2)
    m["speech_s"] = round(speech, 2)
    m["speech_share"] = round(speech / active, 3) if active else None
    mins = active / 60 if active else 0
    short = [g for g in gaps if g[0] >= PAUSE_SHORT_SEC]
    long_ = [g for g in gaps if g[0] >= PAUSE_LONG_SEC]
    m["pauses_05_per_min"] = round(len(short) / mins, 2) if mins else None
    m["pauses_2_per_min"]  = round(len(long_) / mins, 2) if mins else None
    m["longest_pause_s"]   = round(max((g[0] for g in gaps), default=0.0), 2)
    # Где стоят паузы: на границе фразы (после точки или запятой по версии
    # модели пунктуации) или посреди неё
    raw_words = _words(raw_text)
    flags = _boundary_flags(raw_words, final_text)
    def at_boundary(t: float) -> bool | None:
        if flags is None:
            return None
        k = _said(segments, t, voiced, fsec)
        return flags[k - 1] if 0 < k <= len(flags) else None
    marks = [at_boundary(st0) for _, st0 in short]
    known = [x for x in marks if x is not None]
    m["pauses_at_boundary_pct"] = round(100 * sum(known) / len(known)) if known else None
    ev["longest_pauses"] = [
        dict(zip(("at_s", "length_s", "before", "after", "at_boundary"),
                 (round(s, 2), round(l, 2), *_around(segments, s, voiced, fsec),
                  at_boundary(s))))
        for l, s in sorted(short, reverse=True)[:3]
    ]

    # --- Громкость: разброс по звучащим кадрам ---
    if voiced.any():
        db = 20 * np.log10(rms[voiced] + 1e-9)
        m["loudness_range_db"] = round(float(np.quantile(db, 0.95) - np.quantile(db, 0.05)), 1)
    else:
        m["loudness_range_db"] = None

    # --- Темп ---
    words = raw_words
    m["words"] = len(words)
    m["wpm"] = round(len(words) / mins, 1) if mins else None
    m["wpm_speech"] = round(len(words) / (speech / 60), 1) if speech else None
    syl = len(_VOWELS.findall(raw_text))
    m["syllables_per_s"] = round(syl / speech, 2) if speech else None
    m["syllables_per_s_total"] = round(syl / active, 2) if active else None

    # Темп по кускам — тоже без пауз внутри куска, чтобы сравнивался
    # с общим темпом без пауз
    seg_rates, seg_syl = [], []
    for i, s in enumerate(segments):
        n = len(_words(s["text"]))
        a, b = int(s["start"] / fsec), int(s["end"] / fsec)
        d = float(sp[a:b].sum()) * fsec
        if d >= SEG_MIN_SEC * 0.5 and n >= SEG_MIN_WORDS:
            seg_rates.append((n / d * 60, i))
            seg_syl.append(len(_VOWELS.findall(s["text"])) / d)
    if seg_rates:
        hi = max(seg_rates); lo = min(seg_rates)
        m["segment_wpm_max"] = round(hi[0], 1)
        m["segment_wpm_min"] = round(lo[0], 1)
        m["segment_syl_max"] = round(max(seg_syl), 2)
        m["segment_syl_min"] = round(min(seg_syl), 2)
        # Как часто выходишь из своего темпа в этой диктовке: доля кусков
        # быстрее и медленнее собственной медианы на четверть
        med_rate = float(np.median([r for r, _ in seg_rates]))
        m["segments_fast_pct"] = round(100 * sum(r > med_rate * 1.25 for r, _ in seg_rates) / len(seg_rates))
        m["segments_slow_pct"] = round(100 * sum(r < med_rate * 0.75 for r, _ in seg_rates) / len(seg_rates))
        for key, (rate, i) in (("fastest_segment", hi), ("slowest_segment", lo)):
            s = segments[i]
            ev[key] = {"start_s": s["start"], "end_s": s["end"],
                       "wpm": round(rate, 1), "text": s["text"]}
    else:
        m["segment_wpm_max"] = m["segment_wpm_min"] = None
        m["segment_syl_max"] = m["segment_syl_min"] = None
        m["segments_fast_pct"] = m["segments_slow_pct"] = None

    # --- Темп внутри диктовки: окна по 3 с со сдвигом 0,5 с ---
    # Слоги считаем по звуку, а масштаб берём из текста: число пиков
    # подгоняется под число гласных, чтобы уровень совпадал с «слогов/с»
    nuc = _nuclei(audio, sr) if speech else None
    local = []
    if nuc is not None and nuc.size >= 10 and syl:
        scale = min(2.0, max(0.5, syl / nuc.size))
        w0 = first * fsec
        while w0 + LOCAL_WIN_SEC <= last * fsec + 1e-6:
            a0, b0 = int(w0 / fsec), int((w0 + LOCAL_WIN_SEC) / fsec)
            sp_s = float(sp[a0:b0].sum()) * fsec
            if sp_s >= LOCAL_MIN_SPEECH:
                n = int(((nuc >= w0) & (nuc < w0 + LOCAL_WIN_SEC)).sum())
                local.append((n * scale / sp_s, w0))
            w0 += LOCAL_STEP_SEC
    if len(local) >= 5:
        rates = np.array([r for r, _ in local])
        med = float(np.median(rates))
        m["local_rate_p10"], m["local_rate_p90"] = (round(float(x), 2) for x in np.quantile(rates, [0.1, 0.9]))
        m["local_rate_p50"] = round(med, 2)
        m["local_rate_cv_pct"] = round(float(np.std(rates) / np.mean(rates) * 100))
        m["local_fast_pct"] = round(100 * float((rates > med * 1.25).mean()))
        m["local_slow_pct"] = round(100 * float((rates < med * 0.75).mean()))
        def spot(rate, w0):
            k0 = _said(segments, w0, voiced, fsec)
            k1 = _said(segments, w0 + LOCAL_WIN_SEC, voiced, fsec)
            return {"start_s": round(w0, 2), "end_s": round(w0 + LOCAL_WIN_SEC, 2),
                    "syl_per_s": round(rate, 2),
                    "text": " ".join(raw_words[k0:max(k1, k0 + 1)])}
        ev["fastest_spot"] = spot(*max(local))
        ev["slowest_spot"] = spot(*min(local))
    else:
        for k in ("local_rate_p10", "local_rate_p50", "local_rate_p90", "local_rate_cv_pct",
                  "local_fast_pct", "local_slow_pct"):
            m[k] = None

    # --- Повторы слов подряд: «я я», «в том в том» ---
    reps = []
    for k in (1, 2):
        for i in range(len(words) - 2 * k + 1):
            a, b = words[i:i + k], words[i + k:i + 2 * k]
            if a == b and not (k == 1 and a[0] in {"так", "да", "нет", "ну"}):
                reps.append(" ".join(a + b))
    m["repeats"] = len(reps)
    ev["repeats"] = reps[:20]

    # --- Паразиты ---
    counts = {}
    for name, where, rx in load_fillers():
        text = final_text if where == "final" else raw_text.lower()
        n = len(rx.findall(text))
        if n:
            counts[name] = n
    m["fillers_total"] = sum(v for k, v in counts.items()
                             if not k.startswith("вот. "))   # «вот.» уже внутри «вот»
    m["fillers_per_1000"] = (round(1000 * m["fillers_total"] / len(words), 1)
                             if words else None)
    m["fillers"] = counts

    # --- Высота голоса ---
    pt = _pitch(audio, sr) if speech else None
    if pt is None or pt[1].size < 50:
        for k in ("pitch_median_hz", "pitch_p5_hz", "pitch_p95_hz",
                  "pitch_range_st", "pitch_down_st", "pitch_up_st", "pitch_sd_st",
                  "pitch_win_sd_p10", "pitch_win_sd_p90", "monotone_pct", "lively_pct"):
            m[k] = None
    else:
        t, f0 = pt
        med = float(np.median(f0))
        st = _st(f0, med)
        p5, p95 = np.quantile(f0, [0.05, 0.95])
        m["pitch_median_hz"] = round(med, 1)
        m["pitch_p5_hz"], m["pitch_p95_hz"] = round(float(p5), 1), round(float(p95), 1)
        m["pitch_range_st"] = round(float(12 * np.log2(p95 / p5)), 1)
        # сколько полутонов вниз и вверх от средней (той же p5 / p95)
        m["pitch_down_st"] = round(float(12 * np.log2(p5 / med)), 1)
        m["pitch_up_st"] = round(float(12 * np.log2(p95 / med)), 1)
        m["pitch_sd_st"] = round(float(np.std(st)), 2)
        mono = live = total = 0
        win_sd = []
        w0 = 0.0
        while w0 < dur:
            sel = (t >= w0) & (t < w0 + PITCH_WIN_SEC)
            if sel.sum() >= 100:              # хотя бы секунда звонкой речи
                sd = float(np.std(st[sel]))
                win_sd.append(sd)
                total += 1
                mono += sd < MONOTONE_ST
                live += sd >= LIVELY_ST
            w0 += PITCH_WIN_SEC
        m["monotone_pct"] = round(100 * mono / total) if total else None
        m["lively_pct"]   = round(100 * live / total) if total else None
        if len(win_sd) >= 2:
            a, b = np.quantile(win_sd, [0.1, 0.9])
            m["pitch_win_sd_p10"], m["pitch_win_sd_p90"] = round(float(a), 2), round(float(b), 2)
        else:
            m["pitch_win_sd_p10"] = m["pitch_win_sd_p90"] = None
        # Пик и провал: сглаживаем по полсекунды, чтобы не ловить срывы трекера
        if f0.size >= 50:
            k = 50
            smooth = np.convolve(st, np.ones(k) / k, mode="valid")
            for key, idx in (("pitch_peak", int(np.argmax(smooth))),
                             ("pitch_low", int(np.argmin(smooth)))):
                at = float(t[idx + k // 2])
                ev[key] = {"at_s": round(at, 2),
                           "hz": round(float(med * 2 ** (smooth[idx] / 12)), 1),
                           "st_from_median": round(float(smooth[idx]), 1),
                           "text": _ctx(segments, at)}
    return m, ev


# ============================================================
# Сохранение
# ============================================================
LOG_FIELDS = [
    "datetime", "session", "duration_s", "active_s", "speech_s", "speech_share",
    "words", "wpm", "wpm_speech", "syllables_per_s", "syllables_per_s_total",
    "segment_wpm_max", "segment_wpm_min", "segment_syl_max", "segment_syl_min",
    "segments_fast_pct", "segments_slow_pct",
    "local_rate_p10", "local_rate_p50", "local_rate_p90", "local_rate_cv_pct", "local_fast_pct", "local_slow_pct",
    "pauses_05_per_min", "pauses_2_per_min", "longest_pause_s", "pauses_at_boundary_pct",
    "pitch_median_hz", "pitch_p5_hz", "pitch_p95_hz", "pitch_range_st",
    "pitch_down_st", "pitch_up_st", "pitch_sd_st", "pitch_win_sd_p10", "pitch_win_sd_p90",
    "monotone_pct", "lively_pct", "loudness_range_db",
    "repeats", "fillers_total", "fillers_per_1000", "fillers",
    "engine", "pasted",
]


def _write_audio(path_noext: Path, audio: np.ndarray, sr: int) -> Path:
    """Opus в OGG; если soundfile нет или не умеет — обычный WAV."""
    try:
        import soundfile as sf
        p = path_noext.with_suffix(".ogg")
        sf.write(str(p), audio, sr, format="OGG", subtype="OPUS")
        return p
    except Exception:
        import wave
        p = path_noext.with_suffix(".wav")
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
            w.writeframes(pcm.tobytes())
        return p


def _read_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    with LOG_PATH.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _write_log(rows: list[dict]) -> None:
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    tmp = LOG_PATH.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(LOG_PATH)


def _append_log(row: dict) -> None:
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    # Набор колонок поменялся в новой версии — переписываем журнал под новую
    # шапку, иначе новые строки съедут относительно старых
    if LOG_PATH.exists():
        with LOG_PATH.open(newline="", encoding="utf-8-sig") as f:
            header = next(csv.reader(f), [])
        if header != LOG_FIELDS:
            _write_log(_read_log())
    new = not LOG_PATH.exists()
    # utf-8-sig — чтобы Excel открыл кириллицу без плясок
    with LOG_PATH.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def save_session(audio: np.ndarray, sr: int, segments: list[dict],
                 raw_text: str, final_text: str,
                 engine: str = "", pasted: bool = True,
                 keep_days: float = 30) -> Path | None:
    """Главная точка входа. Вызывать в фоновом потоке после вставки текста."""
    try:
        now = datetime.now()
        d = SESSIONS_DIR / now.strftime("%Y-%m-%d") / now.strftime("%H-%M-%S")
        d.mkdir(parents=True, exist_ok=True)
        _write_audio(d / "audio", audio, sr)
        (d / "raw.txt").write_text(raw_text, encoding="utf-8")
        (d / "final.txt").write_text(final_text, encoding="utf-8")
        (d / "segments.json").write_text(
            json.dumps(segments, ensure_ascii=False, indent=1), encoding="utf-8")

        m, ev = compute(audio, sr, segments, raw_text, final_text)
        (d / "metrics.json").write_text(
            json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        (d / "events.json").write_text(
            json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")

        row = dict(m)
        row["datetime"] = now.strftime("%Y-%m-%d %H:%M:%S")
        row["session"] = f"{d.parent.name}/{d.name}"
        row["fillers"] = json.dumps(m["fillers"], ensure_ascii=False)
        row["engine"], row["pasted"] = engine, int(pasted)
        _append_log(row)
        print(f"🔬 Speech Lab: {m['words']} сл., {m['wpm']} сл/мин, "
              f"паузы ≥2 с: {m['pauses_2_per_min']}/мин, "
              f"паразиты: {m['fillers_total']} → {d}")
        cleanup(keep_days)
        return d
    except Exception as e:
        print(f"[!] Speech Lab: не удалось сохранить сессию: {e}")
        return None


def cleanup(keep_days: float) -> int:
    """Удалить папки дней старше keep_days. Журнал не трогаем. 0 — хранить всё."""
    if keep_days <= 0 or not SESSIONS_DIR.exists():
        return 0
    border = (datetime.now() - timedelta(days=keep_days)).date()
    removed = 0
    for day in SESSIONS_DIR.iterdir():
        try:
            if day.is_dir() and datetime.strptime(day.name, "%Y-%m-%d").date() < border:
                shutil.rmtree(day, ignore_errors=True)
                removed += 1
        except ValueError:
            continue
    return removed


# ============================================================
# Запуск отдельно
# ============================================================
def _load_audio(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr


def _rebuild() -> None:
    """Пересчитать метрики сохранённых сессий. Строки журнала по сессиям,
    которые уже удалены по сроку, остаются как были."""
    if not SESSIONS_DIR.exists():
        print("Сессий нет.")
        return
    if LOG_PATH.exists():
        shutil.copy2(LOG_PATH, LOG_PATH.with_suffix(".csv.bak"))
    old = {r.get("session"): r for r in _read_log()}
    n = 0
    for d in sorted(p for p in SESSIONS_DIR.glob("*/*") if p.is_dir()):
        audio_p = next(iter(sorted(d.glob("audio.*"))), None)
        if not audio_p:
            continue
        audio, sr = _load_audio(audio_p)
        segs = json.loads((d / "segments.json").read_text(encoding="utf-8"))
        raw = (d / "raw.txt").read_text(encoding="utf-8")
        fin = (d / "final.txt").read_text(encoding="utf-8")
        m, ev = compute(audio, sr, segs, raw, fin)
        (d / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        (d / "events.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
        sid = f"{d.parent.name}/{d.name}"
        prev = old.get(sid, {})
        row = dict(m)
        row["datetime"] = prev.get("datetime") or f"{d.parent.name} {d.name.replace('-', ':')}"
        row["session"] = sid
        row["fillers"] = json.dumps(m["fillers"], ensure_ascii=False)
        row["engine"], row["pasted"] = prev.get("engine", ""), prev.get("pasted", "")
        old[sid] = row
        n += 1
    _write_log(sorted(old.values(), key=lambda r: r.get("datetime") or ""))
    print(f"Пересчитано сессий: {n}. Журнал: {LOG_PATH}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Speech Lab для Говоруна")
    ap.add_argument("--analyze", type=Path, help="аудиофайл: посчитать цифры")
    ap.add_argument("--text", type=Path, help="текст к нему (необязательно)")
    ap.add_argument("--rebuild", action="store_true", help="пересчитать все сессии")
    a = ap.parse_args()
    if a.rebuild:
        _rebuild()
    elif a.analyze:
        audio, sr = _load_audio(a.analyze)
        text = a.text.read_text(encoding="utf-8") if a.text else ""
        segs = [{"start": 0.0, "end": round(audio.size / sr, 2), "text": text}]
        m, ev = compute(audio, sr, segs, text, text)
        print(json.dumps({"metrics": m, "events": ev}, ensure_ascii=False, indent=1))
    else:
        ap.print_help()
