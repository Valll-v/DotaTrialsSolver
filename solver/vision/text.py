"""Чтение слов с экрана: шаблоны знаков, разбор строки, привязка к словарю.

Продолжение [T-19](../../docs/tasks/T-19-score-reading.md), где так же читались
цифры циферблата, но с одним отличием, которое меняет всю схему разбора.

**Знаки этого шрифта слипаются.** `FROSTBITE` даёт то семь связных компонент,
то восемь, то девять — в зависимости от того, коснулись ли соседние буквы. У
цифр счёта такого не было, и там хватало разрезания по компонентам связности.
Здесь оно даёт верное число знаков лишь на четверти строк, так что резать
строку нельзя — её надо **разбирать целиком**: вести по строке скользящее
окно и искать последовательность шаблонов, которая покрывает строку от края
до края с наименьшей невязкой. Слипшиеся буквы при этом разбираются наравне с
раздельными, потому что окно не зависит от промежутков.

Второе отличие — в пользу читателя: **слова берутся из конечного словаря**.
Число «1 000» без первого знака превращается в правдоподобные «000», и в T-19
отказ был честнее догадки. Слово же восстанавливается по остальным буквам,
поэтому здесь допустима привязка к словарю на расстоянии в одну правку.

Требования: FR-VIS-1..6.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from solver.config import Rect

log = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).parent / "templates"
LETTERS_FILE = TEMPLATES_DIR / "automaton_letters.png"
WORDS_FILE = TEMPLATES_DIR / "automaton_words.txt"

# Лента шаблонов: знаки склеены по горизонтали, каждый прижат к верху.
# Порядок меток обязан совпадать с лентой и размерами — все три порождает
# один скрипт сборки, менять врозь нельзя.
#
# На букву приходится несколько шаблонов: от сглаживания ширина знака гуляет
# на пиксель, и одного размера мало — так же, как у цифр в T-19, где на
# десять классов пришлось 27 шаблонов.
LETTERS = "AAABBCCCDDDEEEFFFGGGHHHIIIJJKKKLLLMMMNNNOOOPPPRRRSSSTTTUUUVVVWWYYYZ"
LETTER_SIZES: tuple[tuple[int, int], ...] = (
    (15, 15), (15, 16), (14, 15), (9, 15), (9, 16), (13, 15), (12, 16),
    (13, 16), (12, 15), (12, 16), (13, 15), (8, 15), (7, 15), (8, 16), (8,
    15), (8, 16), (7, 15), (14, 16), (14, 15), (13, 15), (12, 15), (12,
    16), (11, 15), (3, 15), (3, 16), (3, 14), (5, 18), (5, 19), (11, 15),
    (12, 15), (11, 16), (8, 15), (8, 16), (7, 15), (17, 15), (17, 16),
    (16, 15), (14, 15), (14, 16), (15, 15), (16, 16), (15, 15), (15, 16),
    (9, 15), (9, 16), (10, 15), (10, 15), (10, 16), (11, 15), (8, 16), (8,
    15), (9, 15), (11, 15), (11, 16), (12, 15), (11, 15), (11, 16), (12,
    15), (14, 15), (13, 15), (14, 16), (18, 15), (18, 16), (11, 15), (11,
    16), (10, 15), (11, 15),
)

# Q и X в записях не встретились: слов с ними за две партии не выпало.
# Отсутствие шаблона — не молчаливая дыра: разбор такого слова не сойдётся и
# честно вернёт None либо будет отвергнут словарём.
#
# «H» и «Z» пришлось добирать отдельно: они чаще прочих слипаются с соседями,
# и обычный сбор по компонентам дал 11 примеров «H» и ни одного «Z». Обе
# собраны принудительным выравниванием по известному слову — шаблоны соседей
# держат разметку, а искомая буква берётся тем, что осталось.
MISSING_LETTERS = "QX"

# Промежуток между соседними знаками, столбцов. Ноль — буквы касаются, это
# штатный случай и ровно та причина, по которой строка не режется.
GAP_RANGE = (0, 4)

# Промежуток, который считается пробелом. Слова вроде «MYSTIC STAFF» — одна
# цель, а не две: игре пробел не набирается, но при разборе он нужен, иначе
# фраза распадётся надвое и наберётся только первая половина.
SPACE_RANGE = (5, 14)

# Потолок средней невязки на пиксель строки. В отличие от T-19 это не
# критерий приёмки, а граница перебора: решает не он, а словарь — слово, до
# которого не дотянуться одной правкой, отвергается независимо от невязки.
DECODE_THRESHOLD = 0.12

# Цена лишней буквы, в долях высоты строки. Без неё разбор дробит широкие
# знаки на узкие: «U» разбирается как «LI» дешевле, чем как «U», потому что
# две невязки поменьше в сумме меньше одной. Каждая буква обязана окупить
# своё появление.
#
# Подобрана перебором по 644 размеченным строкам двух записей: 0.12 даёт
# 86.8% верных чтений, 0.45 — 89.0%, дальше разбор начинает не сходиться
# вовсе (0.8 — 85.4%, 1.1 — 70.2%), потому что цена съедает весь потолок
# перебора.
LETTER_PENALTY = 0.45

# Чернила между знаками идут в счёт по полной цене. Скидка на них выглядела
# разумной — соседние буквы связывает сглаживание, и разбор объясняет эту
# перемычку лишней узкой «I». Но проверка по 644 строкам показала обратное:
# 1.0 даёт 89.0% верных чтений, 0.6 — 87.4%, 0.25 — 77.5%. Дешёвый промежуток
# позволяет разбору бросать необъяснённым уже не мостик, а полбуквы.

# Люфт по краям строки, столбцов: ширина знака гуляет на пиксель от
# сглаживания, и требовать точного попадания в правый край нельзя.
EDGE_SLACK = 3


@dataclass(frozen=True, slots=True)
class TextLine:
    """Найденная строка текста и её место в кадре."""

    rect: Rect
    text: str
    cost: float          # средняя невязка на знак: чем меньше, тем увереннее
    snapped: bool        # слово поправлено словарём


@cache
def _templates() -> tuple[np.ndarray, ...]:
    """Шаблоны знаков в 0..1, каждый своего размера."""
    strip = cv2.imread(str(LETTERS_FILE), cv2.IMREAD_GRAYSCALE)
    if strip is None:
        raise FileNotFoundError(f"нет файла шаблонов: {LETTERS_FILE.name}")
    if len(LETTERS) != len(LETTER_SIZES):
        raise ValueError("LETTERS и LETTER_SIZES разошлись")
    total = sum(w for w, _ in LETTER_SIZES)
    if strip.shape[1] != total:
        raise ValueError(
            f"{LETTERS_FILE.name}: ширина {strip.shape[1]}, ожидалась {total}; "
            f"лента и LETTER_SIZES разошлись"
        )
    out = []
    x = 0
    for width, height in LETTER_SIZES:
        out.append(strip[0:height, x:x + width].astype(np.float32) / 255.0)
        x += width
    return tuple(out)


@cache
def dictionary() -> tuple[str, ...]:
    """Слова, встреченные в игре. Пополняется по мере прогонов."""
    if not WORDS_FILE.exists():
        return ()
    words = [line.strip().upper() for line in WORDS_FILE.read_text(encoding="utf-8").splitlines()]
    return tuple(w for w in words if w and not w.startswith("#"))


def text_mask(rgb: np.ndarray, *, hue: tuple[int, int] = (68, 90),
              saturation: tuple[int, int] = (50, 240),
              value: tuple[int, int] = (95, 255)) -> np.ndarray:
    """Маска текста по тону.

    Опора именно на тон, а не на яркость: слово проявляется и гаснет, и в эти
    моменты насыщенность с яркостью падают вдвое при том же оттенке. Маска,
    снятая по яркому слову, теряет его ровно в момент появления — то есть
    тогда, когда набирать его выгоднее всего.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return cv2.inRange(hsv, (hue[0], saturation[0], value[0]),
                       (hue[1], saturation[1], value[1]))


def _glyph_boxes(mask: np.ndarray, rect: Rect) -> list[tuple[int, int, int, int]]:
    sub = mask[rect.top:rect.bottom, rect.left:rect.right]
    contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    if not boxes:
        return []
    tallest = max(b[3] for b in boxes)
    kept = [b for b in boxes if b[3] >= tallest * 0.45 and b[2] >= 2]
    return sorted(kept, key=lambda b: b[0])


def find_lines(mask: np.ndarray, *, min_width: int = 40,
               height: tuple[int, int] = (11, 24),
               min_glyphs: int = 3) -> list[Rect]:
    """Строки текста: несколько знаков схожей высоты на общей базовой линии.

    Одного цвета мало: автоматоны того же оттенка, и их обломки проходят любую
    цветовую проверку. Отличает текст не цвет, а строй — знаки одинаковой
    высоты, стоящие на одной линии.
    """
    merge = cv2.getStructuringElement(cv2.MORPH_RECT, (16, 3))
    count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, merge), 8)
    lines: list[Rect] = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i][:5])
        if w < min_width or not height[0] <= h <= height[1] or area < 250:
            continue
        rect = Rect(x, y, x + w, y + h)
        glyphs = _glyph_boxes(mask, rect)
        if len(glyphs) < min_glyphs:
            continue
        heights = [b[3] for b in glyphs]
        bottoms = [b[1] + b[3] for b in glyphs]
        if max(heights) - min(heights) > 6 or max(bottoms) - min(bottoms) > 4:
            continue
        # Рамка пришла с раздутой маски и шире чернил на половину ядра с
        # каждой стороны. Разбору нужна рамка ровно по тексту: он обязан
        # покрыть строку целиком, а покрыть пустое поле нечем.
        left = min(b[0] for b in glyphs)
        top = min(b[1] for b in glyphs)
        right = max(b[0] + b[2] for b in glyphs)
        bottom = max(b[1] + b[3] for b in glyphs)
        lines.append(Rect(x + left, y + top, x + right, y + bottom))
    return sorted(lines, key=lambda r: (r.top, r.left))


def _costs(strip: np.ndarray) -> list[np.ndarray]:
    """Невязка каждого шаблона в каждой позиции по X, по всей высоте строки.

    Шаблон дополняется пустотой до высоты строки и примеряется на всех
    вертикальных сдвигах. Считать невязку только внутри шаблона нельзя: тогда
    чернила выше и ниже него бесплатны, и узкая «I» дёшево садится на стойку
    любой широкой буквы.
    """
    height, width = strip.shape
    out = []
    for template in _templates():
        th, tw = template.shape
        if height < th or width < tw:
            out.append(np.full(max(width - tw + 1, 0), np.inf, np.float32))
            continue
        best = None
        for dy in range(height - th + 1):
            full = np.zeros((height, tw), np.float32)
            full[dy:dy + th] = template
            response = cv2.matchTemplate(strip, full, cv2.TM_SQDIFF)[0]
            best = response if best is None else np.minimum(best, response)
        out.append(best)
    return out


def decode_line(mask: np.ndarray, rect: Rect) -> tuple[str, float] | None:
    """Разобрать строку в текст. None — последовательность не сошлась.

    Динамическое программирование по столбцам: стоимость дойти до столбца x —
    минимум по всем шаблонам и промежуткам. Ответ обязан покрыть строку
    целиком, поэтому одиночная удачная буква посреди мусора решением не
    станет.
    """
    strip = mask[rect.top:rect.bottom, rect.left:rect.right].astype(np.float32) / 255.0
    if strip.size == 0 or strip.shape[0] < 8:
        return None
    height, width = strip.shape

    # Матрица стоимостей (шаблон, столбец) собирается один раз: пересборка
    # столбца на каждом шаге разбора стоила больше, чем сам разбор.
    columns = _costs(strip)
    costs = np.full((len(LETTERS), width), np.inf)
    for index, response in enumerate(columns):
        if len(response):
            costs[index, :len(response)] = response
    widths = np.array([w for w, _ in LETTER_SIZES], np.int32)
    # Чернила в промежутках между знаками тоже идут в счёт: там должно быть
    # пусто. Без этого разбор оставляет часть строки необъяснённой и всё
    # равно считается удачным.
    gaps = np.concatenate([[0.0], np.cumsum((strip ** 2).sum(axis=0))]).astype(np.float64)

    limit = DECODE_THRESHOLD * height * width
    penalty = LETTER_PENALTY * height

    # push[e] — лучшая стоимость «знак кончился на столбце e», уже без
    # промежутка после него. Промежуток добавляется при снятии, поэтому его
    # длина перебирается не на каждом знаке, а один раз на столбец: иначе
    # разбор стоит десятки миллисекунд вместо единиц.
    push_val = np.full(width + 1, np.inf)
    push_src = np.full(width + 1, -1, np.int32)
    push_chr = np.full(width + 1, -1, np.int32)

    best = np.full(width + 1, np.inf)
    back: list[tuple[int, str] | None] = [None] * (width + 1)

    for x in range(width + 1):
        if x <= EDGE_SLACK:
            start_cost = float(gaps[x])
            if start_cost < best[x]:
                best[x] = start_cost
                back[x] = None
        for lo, hi, space in ((GAP_RANGE[0], GAP_RANGE[1], False),
                              (SPACE_RANGE[0], SPACE_RANGE[1], True)):
            for gap in range(lo, hi + 1):
                e = x - gap
                if e < 0:
                    break
                if not np.isfinite(push_val[e]):
                    continue
                total = push_val[e] + float(gaps[x])
                if total < best[x]:
                    best[x] = total
                    back[x] = (int(push_src[e]),
                               LETTERS[int(push_chr[e])] + (" " if space else ""))
        if x == width or not np.isfinite(best[x]) or best[x] > limit:
            continue

        candidate = best[x] + costs[:, x] + penalty
        ends = x + widths
        for index in np.nonzero((ends <= width) & (candidate <= limit))[0]:
            e = int(ends[index])
            value = float(candidate[index]) - float(gaps[e])
            if value < push_val[e]:
                push_val[e] = value
                push_src[e] = x
                push_chr[e] = index

    finish, finish_cost = None, np.inf
    for e in range(max(width - EDGE_SLACK, 0), width + 1):
        if not np.isfinite(best[e]):
            continue
        total = best[e] + float(gaps[width] - gaps[e])
        if total < finish_cost:
            finish, finish_cost = e, total
    if finish is None:
        return None

    chars: list[str] = []
    node = finish
    while node is not None and back[node] is not None:
        prev, char = back[node]
        chars.append(char)
        node = prev
    if node is None or node > EDGE_SLACK:
        return None
    text = "".join(reversed(chars)).strip()
    if not text.replace(" ", ""):
        return None
    return text, float(finish_cost) / (height * width)


def _edit_distance(a: str, b: str, limit: int = 2) -> int:
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def snap(text: str, words: tuple[str, ...] | None = None) -> tuple[str, bool]:
    """Привязать прочитанное к словарю. Возвращает (слово, поправлено ли).

    Одна правка — предел: словарь обязан чинить одиночный промах знака, но не
    угадывать слово по трети букв. Если ближайших слов два, не поправляем
    вовсе: молча выбрать одно из двух — это ошибка, которая выглядит как ответ.
    """
    words = dictionary() if words is None else words
    if not words or text in words:
        return text, False
    # Сравниваем без пробелов. Пробел в игре не набирается, а разбор путает
    # его с узкой буквой: «MYSTIC STAFF» читается как «MYSTIC S IAFF», и по
    # буквам это одна правка, а с пробелами — две, то есть уже не чинится.
    stripped = text.replace(" ", "")
    best: list[str] = []
    best_distance = 2
    for candidate in words:
        distance = _edit_distance(stripped, candidate.replace(" ", ""), best_distance)
        if distance < best_distance:
            best, best_distance = [candidate], distance
        elif distance == best_distance:
            best.append(candidate)
    if best_distance >= 2 or len(best) != 1:
        return text, False
    return best[0], True


def read_lines(rgb: np.ndarray, *, words: tuple[str, ...] | None = None,
               threshold: float = DECODE_THRESHOLD) -> list[TextLine]:
    """Все читаемые строки кадра, сверху вниз."""
    mask = text_mask(rgb)
    out: list[TextLine] = []
    for rect in find_lines(mask):
        decoded = decode_line(mask, rect)
        if decoded is None:
            continue
        text, cost = decoded
        if cost > threshold:
            continue
        snapped_text, changed = snap(text, words)
        out.append(TextLine(rect=rect, text=snapped_text, cost=cost, snapped=changed))
    return out
