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
from typing import Callable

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
LETTERS = "AAABBCCCDDDEEEFFFGGGHHHIIIJJKKKLLLMMMNNNOOOPPPQRRRSSSTTTUUUVVVWWXYYYZZZ"
LETTER_SIZES: tuple[tuple[int, int], ...] = (
    (14, 15), (14, 16), (15, 16), (9, 15), (9, 16), (13, 16), (13, 15),
    (12, 16), (12, 15), (12, 16), (13, 15), (8, 15), (8, 16), (7, 15), (8,
    15), (8, 16), (7, 15), (14, 16), (13, 15), (14, 15), (11, 15), (12,
    15), (12, 16), (3, 15), (3, 16), (3, 14), (5, 18), (5, 19), (11, 15),
    (11, 16), (12, 15), (8, 15), (8, 16), (7, 15), (17, 15), (16, 15),
    (16, 16), (14, 15), (14, 16), (15, 15), (15, 15), (15, 16), (16, 16),
    (9, 15), (9, 16), (10, 15), (13, 18), (10, 15), (10, 16), (11, 15),
    (8, 16), (8, 15), (9, 15), (11, 15), (11, 16), (12, 15), (11, 15),
    (11, 16), (12, 15), (13, 15), (13, 16), (14, 16), (18, 15), (18, 16),
    (10, 15), (10, 15), (11, 16), (11, 15), (11, 15), (10, 15), (11, 16),
)

# Алфавит собран полностью. Дошло до этого в три захода: сперва по строкам,
# где число связных компонент совпало с длиной слова (так «H» набралась 11
# раз, а «Z» — ни разу), потом принудительным выравниванием по словам,
# размеченным вручную, и наконец — по пяти записям с **автоматической**
# разметкой: словарь стал достаточно велик, чтобы размечать самому по
# большинству чтений траектории. Так нашлись «X» и «Q», которых за первые две
# партии не выпало ни разу.
MISSING_LETTERS = ""

# Промежуток между соседними знаками, столбцов. Ноль — буквы касаются, это
# штатный случай и ровно та причина, по которой строка не режется.
#
# Отрицательный край — не небрежность, а кернинг: перекладина «T» нависает
# над соседней буквой, и её рамка заходит на чужую. Пока наложение было
# запрещено, шаблон «T» не вставал на место вовсе, и разбор предпочитал ему
# голую стойку «I» — отсюда «SAIANIC» вместо «SATANIC» и «DEAFH PROPHET»
# вместо «DEATH PROPHET». На спорной строке допуск в два столбца меняет
# расклад решительно: 0.026 у верного чтения против 0.043 у ошибочного.
#
# Допуск ровно в один столбец. Два уже вредят: узкая «I» тогда прячется почти
# целиком под соседом и вставляется даром — точность падает с 88.5% до 80.2%.
GAP_RANGE = (-1, 4)

# Промежуток, который считается пробелом. Слова вроде «MYSTIC STAFF» — одна
# цель, а не две: игре пробел не набирается, но при разборе он нужен, иначе
# фраза распадётся надвое и наберётся только первая половина.
SPACE_RANGE = (5, 14)

# Промежуток, за которым это уже не пробел внутри названия, а разные слова
# на разных автоматонах. Верхняя граница пробела — 14 столбцов (SPACE_RANGE),
# поэтому режем заметно дальше неё.
WORD_GAP = 20

# Потолок средней невязки на пиксель строки. В отличие от T-19 это не
# критерий приёмки, а граница перебора: решает не он, а словарь — слово, до
# которого не дотянуться одной правкой, отвергается независимо от невязки.
DECODE_THRESHOLD = 0.12

# Цена лишней буквы, в долях высоты строки. Без неё разбор дробит широкие
# знаки на узкие: «U» разбирается как «LI» дешевле, чем как «U», потому что
# две невязки поменьше в сумме меньше одной. Каждая буква обязана окупить
# своё появление.
#
# Подобрана перебором по размеченным строкам двух записей. Сперва без
# наложения: 0.12 давало 86.8% верных чтений, 0.45 — 89.0%, дальше разбор
# переставал сходиться вовсе. После того как разрешили кернинг, оптимум
# сместился: наложение −1 с ценой 0.45 даёт 88.5%, с ценой 0.6 — **91.7%**.
# Разрешённое наложение удешевляет лишнюю букву, и цена за неё должна вырасти.
LETTER_PENALTY = 0.6

# Чернила между знаками идут в счёт по полной цене. Скидка на них выглядела
# разумной — соседние буквы связывает сглаживание, и разбор объясняет эту
# перемычку лишней узкой «I». Но проверка по 644 строкам показала обратное:
# 1.0 даёт 89.0% верных чтений, 0.6 — 87.4%, 0.25 — 77.5%. Дешёвый промежуток
# позволяет разбору бросать необъяснённым уже не мостик, а полбуквы.

# Сдвиг шаблона по вертикали, пикселей.
Y_SLACK = 1

# Насколько словарное слово должно лечь лучше прочитанного, чтобы его
# заменить. Ноль означал бы «верить словарю при любом перевесе», а перевес в
# сотые доли — это шум порога, а не довод.
FIT_MARGIN = 0.004

# С какой длины слово считается длинным и получает право на две правки.
# Перебор по 96 словам двух записей: 8 даёт 94 прочитанных, 7 — 95, 6 — те же
# 95. Берём 7: то же качество при меньшем праве на догадку.
LONG_WORD = 7

# Высота знака в шаблонах. Игра ужимает длинные фразы, чтобы они влезли в
# арену: «WOMEN AND CHILDREN AND KUNKKA FIRST» за 250 очков нарисована
# строкой в 7 пикселей против обычных 15–16. Такую строку прежние пороги
# высоты отбрасывали до всякого разбора — игрок видел это как «на самых
# дорогих фразах ввода нет совсем». Строку иного размера приводим к
# шаблонному, а не заводим второй набор шаблонов.
TEMPLATE_HEIGHT = 15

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


def remember_word(word: str) -> bool:
    """Дописать слово в словарь. True — слово новое и записано.

    Нужно ручному вводу ([T-26](../../docs/tasks/T-26-automaton-attack-solver.md)):
    слово, набранное человеком через окошко подстраховки, — верифицированная
    истина, и терять её нельзя. Насмешки повторяются, так что одно ручное
    вмешательство навсегда чинит все будущие встречи этого слова.
    """
    cleaned = " ".join(word.upper().split())
    if not cleaned or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ " for c in cleaned):
        return False
    if cleaned in dictionary():
        return False
    lines = WORDS_FILE.read_text(encoding="utf-8").splitlines() if WORDS_FILE.exists() else []
    head = [line for line in lines if line.startswith("#")]
    body = sorted({line for line in lines if line and not line.startswith("#")} | {cleaned})
    WORDS_FILE.write_text("\n".join(head + body) + "\n", encoding="utf-8", newline="\n")
    # Словарь закэширован, и без сброса новое слово не увидят ни привязка,
    # ни индекс по длине.
    dictionary.cache_clear()
    _by_length.cache_clear()
    _candidates_cached.cache_clear()
    return True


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


def text_ink(rgb: np.ndarray, *, hue: tuple[int, int] = (68, 90),
             saturation_floor: int = 35,
             value: tuple[int, int] = (55, 170)) -> np.ndarray:
    """Мягкая маска текста: не «есть или нет», а насколько ярко.

    Порог по яркости отрезает сглаженную кромку: в полосе нужного тона под
    него не проходит треть пикселей. Вместе с кромкой пропадают самые тонкие
    штрихи — перекладина «T», засечка «I», диагональ «Z», — и разбор путает
    буквы, которые только ими и различаются. На записях это давало 24 подмены
    «T» на «I» и такие слова, как «SAIANIC» вместо «SATANIC».

    Здесь тон по-прежнему решает, текст ли это, а яркость переводится в
    непрерывную величину 0..1. Тонкий штрих перестаёт быть невидимым: он
    просто бледнее.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    band = ((hsv[:, :, 0] >= hue[0]) & (hsv[:, :, 0] <= hue[1])
            & (hsv[:, :, 1] >= saturation_floor))
    ink = (hsv[:, :, 2].astype(np.float32) - value[0]) / float(value[1] - value[0])
    return np.clip(ink, 0.0, 1.0) * band


def _glyph_boxes(mask: np.ndarray, rect: Rect) -> list[tuple[int, int, int, int]]:
    sub = mask[rect.top:rect.bottom, rect.left:rect.right]
    contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    if not boxes:
        return []
    tallest = max(b[3] for b in boxes)
    kept = [b for b in boxes if b[3] >= tallest * 0.45 and b[2] >= 2]
    return sorted(kept, key=lambda b: b[0])


def _split_at_wide_gaps(glyphs: list[tuple[int, int, int, int]],
                        limit: int = WORD_GAP) -> list[list[tuple[int, int, int, int]]]:
    """Разрезать строку там, где промежуток шире любого пробела внутри слова."""
    parts: list[list[tuple[int, int, int, int]]] = [[glyphs[0]]]
    for previous, current in zip(glyphs, glyphs[1:]):
        if current[0] - (previous[0] + previous[2]) > limit:
            parts.append([current])
        else:
            parts[-1].append(current)
    return parts


def find_lines(mask: np.ndarray, *, min_width: int = 14,
               height: tuple[int, int] = (6, 26),
               min_glyphs: int = 2,
               min_ink_height: int = 6) -> list[Rect]:
    """Строки текста: несколько знаков схожей высоты на общей базовой линии.

    Одного цвета мало: автоматоны того же оттенка, и их обломки проходят любую
    цветовую проверку. Отличает текст не цвет, а строй — знаки одинаковой
    высоты, стоящие на одной линии.

    Порог в три знака и 40 столбцов, снятый с длинных названий, отсекал
    короткие слова целиком: «IO» — два знака, «AXE» уже 38 столбцов. Игрок
    видел это как «перестал брать короткие слова». Теперь берутся и пары, но
    к ним строже требование строя: у двух знаков совпадение высот и базовой
    линии — единственное, что отличает их от пары обломков.
    """
    merge = cv2.getStructuringElement(cv2.MORPH_RECT, (16, 3))
    count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, merge), 8)
    lines: list[Rect] = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i][:5])
        if w < min_width or not height[0] <= h <= height[1] or area < 90:
            continue
        rect = Rect(x, y, x + w, y + h)
        glyphs = _glyph_boxes(mask, rect)
        if len(glyphs) < min_glyphs:
            continue
        heights = [b[3] for b in glyphs]
        bottoms = [b[1] + b[3] for b in glyphs]
        slack = 6 if len(glyphs) >= 3 else 2
        if (max(heights) - min(heights) > slack
                or max(bottoms) - min(bottoms) > (4 if len(glyphs) >= 3 else 2)):
            continue
        # Раздутая маска склеивает и соседние слова, если они оказались рядом:
        # «GLEIPNIR» и «EAGLESONG» приезжали одной строкой «GLEIPNIREAGLESONG».
        # Режем по промежутку, который шире любого внутрисловного пробела.
        for part in _split_at_wide_gaps(glyphs):
            left = min(b[0] for b in part)
            top = min(b[1] for b in part)
            right = max(b[0] + b[2] for b in part)
            bottom = max(b[1] + b[3] for b in part)
            if right - left < min_width or len(part) < min_glyphs:
                continue
            if bottom - top < min_ink_height:
                continue
            # Мелкий кегль бывает только у ужатых фраз, а ужимают лишь
            # длинные — иначе ужимать нечего. Всё мелкое и короткое (цена
            # слова, обломок автоматона) отсеивается здесь же: без этого
            # разбор тратит миллисекунды на мусор, и кадр дорожает вдвое.
            if bottom - top < 12 and (right - left) < 150:
                continue
            lines.append(Rect(x + left, y + top, x + right, y + bottom))
    return sorted(lines, key=lambda r: (r.top, r.left))


def _to_template_scale(strip: np.ndarray) -> np.ndarray | None:
    """Привести строку к высоте шаблонов.

    Шрифт в игре одного размера, кроме длинных фраз: их ужимают, чтобы они
    влезли в арену. Заводить второй набор шаблонов не нужно — достаточно
    растянуть строку обратно, ширина при этом тянется тем же множителем, и
    буквы снова той же формы.
    """
    if strip.size == 0 or strip.shape[0] < 5:
        return None
    height = strip.shape[0]
    if abs(height - TEMPLATE_HEIGHT) <= 2:
        return strip
    scale = TEMPLATE_HEIGHT / height
    width = max(int(round(strip.shape[1] * scale)), 1)
    return cv2.resize(strip, (width, TEMPLATE_HEIGHT), interpolation=cv2.INTER_LINEAR)


def _costs(strip: np.ndarray) -> list[np.ndarray]:
    """Невязка каждого шаблона в каждой позиции по X, по всей высоте строки.

    Шаблон дополняется пустотой до высоты строки. Считать невязку только
    внутри шаблона нельзя: тогда чернила выше и ниже него бесплатны, и узкая
    «I» дёшево садится на стойку любой широкой буквы.

    Сдвигов по вертикали хватает двух. Все знаки здесь заглавные и стоят на
    общей верхней линии, так что шаблон прижимается к верху строки; запас в
    пиксель добирает дрожание порога. Строка становится выше только из-за
    выносного элемента «J», и остальные буквы в ней всё равно прижаты к верху.
    """
    height, width = strip.shape
    out = []
    for template in _templates():
        th, tw = template.shape
        if height < th or width < tw:
            out.append(np.full(max(width - tw + 1, 0), np.inf, np.float32))
            continue
        best = None
        for dy in range(min(Y_SLACK, height - th) + 1):
            full = np.zeros((height, tw), np.float32)
            full[dy:dy + th] = template
            response = cv2.matchTemplate(strip, full, cv2.TM_SQDIFF)[0]
            best = response if best is None else np.minimum(best, response)
        out.append(best)
    return out


def decode_line(mask: np.ndarray, rect: Rect, *,
                ink: np.ndarray | None = None) -> tuple[str, float] | None:
    """Разобрать строку в текст. None — последовательность не сошлась.

    Динамическое программирование по столбцам: стоимость дойти до столбца x —
    минимум по всем шаблонам и промежуткам. Ответ обязан покрыть строку
    целиком, поэтому одиночная удачная буква посреди мусора решением не
    станет.
    """
    source = mask.astype(np.float32) / 255.0 if ink is None else ink
    strip = _to_template_scale(source[rect.top:rect.bottom, rect.left:rect.right])
    if strip is None:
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

    # push[e] — лучшая стоимость «знак кончился на столбце e». Промежуток
    # добавляется при снятии, поэтому его длина перебирается не на каждом
    # знаке, а один раз на столбец: иначе разбор стоит десятки миллисекунд
    # вместо единиц.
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
                if e > width:
                    # Отрицательный промежуток — наложение соседних знаков
                    # (кернинг), и конец знака может оказаться правее текущего
                    # столбца. За правым краем строки его быть не может.
                    continue
                if e < 0:
                    break
                if not np.isfinite(push_val[e]):
                    continue
                # Чернила между знаками идут в счёт, наложение — нет: в
                # перекрытии пиксели уже оплачены обоими шаблонами.
                total = push_val[e] + max(0.0, float(gaps[x] - gaps[e]))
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
            value = float(candidate[index])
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


@cache
def _by_length(words: tuple[str, ...]) -> dict[int, tuple[tuple[str, str], ...]]:
    """Словарь, разложенный по длине без пробелов.

    Слово длины n не может отличаться от слова длины m больше чем на |n-m|
    правок, так что перебирать весь словарь незачем. При 272 словах это
    экономит на каждом чтении больше, чем сам разбор строки.
    """
    buckets: dict[int, list[tuple[str, str]]] = {}
    for word in words:
        stripped = word.replace(" ", "")
        buckets.setdefault(len(stripped), []).append((word, stripped))
    return {length: tuple(items) for length, items in buckets.items()}


@cache
def _candidates_cached(text: str, words: tuple[str, ...]) -> tuple[str, ...]:
    if text in words:
        return (text,)
    stripped = text.replace(" ", "")
    limit = 2 if len(stripped) >= LONG_WORD else 1
    buckets = _by_length(words)
    best: list[str] = []
    best_distance = limit + 1
    for length in range(len(stripped) - limit, len(stripped) + limit + 1):
        for word, candidate in buckets.get(length, ()):
            distance = _edit_distance(stripped, candidate, best_distance)
            if distance < best_distance:
                best, best_distance = [word], distance
            elif distance == best_distance:
                best.append(word)
    return tuple(best) if best_distance <= limit else ()


def candidates(text: str, words: tuple[str, ...] | None = None) -> list[str]:
    """Словарные слова, ближайшие к прочитанному. Пусто — ничего похожего.

    Возвращает всех равноудалённых: выбрать одного из них по расстоянию
    нельзя, это решается примеркой к картинке (`best_fit`).
    """
    words = dictionary() if words is None else words
    if not words:
        return []
    return list(_candidates_cached(text, words))


def snap(text: str, words: tuple[str, ...] | None = None) -> tuple[str, bool]:
    """Привязать прочитанное к словарю. Возвращает (слово, поправлено ли).

    Одна правка — предел: словарь обязан чинить одиночный промах знака, но не
    угадывать слово по трети букв. Если ближайших слов два, не поправляем
    вовсе: молча выбрать одно из двух — это ошибка, которая выглядит как ответ.
    """
    words = dictionary() if words is None else words
    if not words or text in words:
        return text, False
    # Длинному слову разрешаем две правки, короткому — одну. Чем длиннее
    # слово, тем меньше шанс, что два разных названия окажутся рядом, и тем
    # выше цена отказа: «OUARTERSIAFF» — это «QUARTERSTAFF» с двумя промахами
    # знака, и без послабления оно не чинится вовсе.
    limit = 2 if len(text.replace(" ", "")) >= LONG_WORD else 1
    # Сравниваем без пробелов. Пробел в игре не набирается, а разбор путает
    # его с узкой буквой: «MYSTIC STAFF» читается как «MYSTIC S IAFF», и по
    # буквам это одна правка, а с пробелами — две, то есть уже не чинится.
    near = candidates(text, words)
    if len(near) != 1:
        return text, False
    return near[0], near[0] != text


def align_cost(mask: np.ndarray, rect: Rect, word: str, *,
               ink: np.ndarray | None = None) -> float | None:
    """Насколько хорошо заданное слово ложится на строку.

    В отличие от `decode_line`, последовательность букв здесь задана, и ищется
    только их расстановка. Нужно для разбора спорных пар: «LINA» и «LUNA»
    отличаются одной буквой, и словарь по расстоянию между ними выбрать не
    может — а картинка может.

    Шкала та же, что у `decode_line`, так что числа сравнимы.
    """
    source = mask.astype(np.float32) / 255.0 if ink is None else ink
    strip = _to_template_scale(source[rect.top:rect.bottom, rect.left:rect.right])
    if strip is None:
        return None
    height, width = strip.shape
    columns = _costs(strip)
    gaps = np.concatenate([[0.0], np.cumsum((strip ** 2).sum(axis=0))]).astype(np.float64)

    by_letter: dict[str, list[int]] = {}
    for index, char in enumerate(LETTERS):
        by_letter.setdefault(char, []).append(index)

    letters = list(word)
    best = np.full((len(letters) + 1, width + 1), np.inf)
    for start in range(min(EDGE_SLACK, width) + 1):
        best[0, start] = float(gaps[start])

    for step, char in enumerate(letters):
        for x in range(width):
            if not np.isfinite(best[step, x]):
                continue
            if char == " ":
                for gap in range(SPACE_RANGE[0], SPACE_RANGE[1] + 1):
                    nxt = x + gap
                    if nxt > width:
                        break
                    total = best[step, x] + float(gaps[nxt] - gaps[x])
                    if total < best[step + 1, nxt]:
                        best[step + 1, nxt] = total
                continue
            for index in by_letter.get(char, ()):
                response = columns[index]
                if x >= len(response) or not np.isfinite(response[x]):
                    continue
                end = x + LETTER_SIZES[index][0]
                if end > width:
                    continue
                total = best[step, x] + float(response[x])
                for gap in range(GAP_RANGE[0], GAP_RANGE[1] + 1):
                    nxt = end + gap
                    if nxt > width:
                        break
                    with_gap = total + float(gaps[nxt] - gaps[end])
                    if with_gap < best[step + 1, nxt]:
                        best[step + 1, nxt] = with_gap

    finish = np.inf
    for end in range(max(width - EDGE_SLACK, 0), width + 1):
        if np.isfinite(best[len(letters), end]):
            finish = min(finish, best[len(letters), end] + float(gaps[width] - gaps[end]))
    if not np.isfinite(finish):
        return None
    return float(finish) / (height * width)


def best_fit(mask: np.ndarray, rect: Rect, words: list[str], *,
             ink: np.ndarray | None = None) -> str | None:
    """Какое из слов лучше ложится на строку. None — ни одно не легло.

    Сравнивать так можно только **словарные слова между собой**. С сырым
    разбором сравнивать бессмысленно: он по построению и есть самая
    дешёвая последовательность шаблонов, поэтому выигрывает у любого другого
    слова всегда — включая верное.
    """
    best, best_cost = None, np.inf
    for word in words:
        cost = align_cost(mask, rect, word, ink=ink)
        if cost is not None and cost < best_cost:
            best, best_cost = word, cost
    return best


def read_lines(rgb: np.ndarray, *, words: tuple[str, ...] | None = None,
               threshold: float = DECODE_THRESHOLD,
               limit: int | None = None,
               skip: Callable[[Rect], bool] | None = None) -> list[TextLine]:
    """Читаемые строки кадра, сверху вниз.

    `limit` ограничивает число разбираемых строк, считая снизу: разбор стоит
    миллисекунды, и платить за строки, которые вызывающему не нужны, незачем.
    `skip` отсеивает области до разбора — например, полосу интерфейса.
    """
    mask = text_mask(rgb)
    rects = find_lines(mask)
    if skip is not None:
        rects = [rect for rect in rects if not skip(rect)]
    if limit is not None:
        rects = sorted(rects, key=lambda r: -r.bottom)[:limit]
    out: list[TextLine] = []
    for rect in rects:
        decoded = decode_line(mask, rect)
        if decoded is None:
            continue
        text, cost = decoded
        if cost > threshold:
            continue
        snapped_text, changed = snap(text, words)
        out.append(TextLine(rect=rect, text=snapped_text, cost=cost, snapped=changed))
    return out
