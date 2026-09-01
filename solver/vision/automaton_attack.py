"""Детектор «Атаки автоматонов»: слова на экране и их срочность.

Поверх общего чтения текста ([T-24](../../docs/tasks/T-24-text-reading.md))
здесь добавлено только то, что относится к самой игре.

**Полоса интерфейса отсекается.** Счёт, таймер и рекорд набраны тем же цветом
и тем же шрифтом, что слова, и без отсечения «СЧЁТ» становится полноправной
целью для набора.

**Срочность берётся из положения слова.** Слово едет вниз вместе со своим
автоматоном, так что чем оно ниже, тем ближе прилёт. Порядок по Y —
наблюдаемый признак: он не требует помнить, какое слово появилось раньше, и
потому не ломается ни на пропущенных кадрах, ни на перезапуске.

Требования: FR-VIS-1..6.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from solver.capture.base import Frame
from solver.vision.base import Observation
from solver.config import Rect
from solver.vision.text import (
    DECODE_THRESHOLD,
    best_fit,
    candidates,
    decode_line,
    find_lines,
    snap,
    text_mask,
)

log = logging.getLogger(__name__)

# Сколько слов разбирать за кадр, считая от самого нижнего. Набирается всегда
# самое срочное, поэтому читать все — значит платить за то, что не нужно:
# разбор строки стоит 4-8 мс. Но при пяти словах на экране двух не хватало —
# игрок видел, как одно теряется, — поэтому три.
MAX_WORDS = 3

# Длинные названия игра переносит на вторую строку: «THEY WILL FALL BEFORE ME»
# приходит двумя строками и без склейки читается как два разных слова, из
# которых набирается не то. Строки считаются одной фразой, если стоят друг под
# другом и пересекаются по горизонтали.
# Перенос строки в названии свёрстан плотно и по центру. Разные слова на
# разных автоматонах оказываются друг под другом случайно, и склейка их в одну
# фразу давала «DROW RANGER SHADOW DEMON» — набор, который не совпадёт ни с
# чем. Поэтому к переносу два требования сразу: тесное расстояние по
# вертикали и совпадение середин.
LINE_GAP_RATIO = 0.8
CENTRE_RATIO = 0.3

# Доля высоты кадра, занятая интерфейсом. Замерено по записям: счёт, «ВРЕМЯ»
# и «РЕКОРД» лежат на 20..75 пикселях кадра 808 в высоту, слова начинаются
# с 93-го.
HUD_FRACTION = 0.105


@dataclass(frozen=True, slots=True)
class Word:
    """Слово на экране: что написано и насколько это срочно."""

    text: str
    x: int
    y: int                # низ строки: чем больше, тем ближе автоматон
    cost: float
    snapped: bool

    @property
    def letters(self) -> str:
        """То, что набирается. Пробел внутри фразы игре не отправляется."""
        return self.text.replace(" ", "")


@dataclass(frozen=True, slots=True, kw_only=True)
class AutomatonObservation(Observation):
    """Наблюдение: все прочитанные слова кадра, самое срочное первым."""

    words: tuple[Word, ...] = field(default_factory=tuple)

    @property
    def target(self) -> Word | None:
        return self.words[0] if self.words else None


class AutomatonAttackDetector:
    """Читает слова кадра и раскладывает их по срочности."""

    name = "automaton-attack"

    def __init__(self, *, hud_fraction: float = HUD_FRACTION,
                 max_cost: float | None = None,
                 max_words: int = MAX_WORDS) -> None:
        self.hud_fraction = hud_fraction
        self.max_cost = max_cost
        self.max_words = max_words
        self.frames = 0
        self.with_words = 0

    def detect(self, frame: Frame) -> AutomatonObservation | None:
        image = np.asarray(frame.image)
        self.frames += 1
        hud = int(image.shape[0] * self.hud_fraction)
        mask = text_mask(image)
        rects = [rect for rect in find_lines(mask) if rect.top >= hud]
        groups = _phrases(rects)
        groups.sort(key=lambda group: -max(rect.bottom for rect in group))

        words: list[Word] = []
        for group in groups[:self.max_words]:
            parts: list[str] = []
            costs: list[float] = []
            for rect in group:
                decoded = decode_line(mask, rect)
                if decoded is None:
                    continue
                text, cost = decoded
                if cost > DECODE_THRESHOLD:
                    continue
                parts.append(text)
                costs.append(cost)
            if not parts:
                continue
            joined = " ".join(parts)
            near = candidates(joined)
            if len(near) > 1 and len(group) == 1:
                # Равноудалённых словарных слов несколько, и расстоянием их не
                # различить: «LINA» и «LUNA» отличаются одной буквой. Спор
                # решает примерка к картинке.
                text = best_fit(mask, group[0], near) or joined
            elif len(near) == 1:
                text = near[0]
            else:
                text = joined
            changed = text != joined
            cost = max(costs)
            if self.max_cost is not None and cost > self.max_cost:
                continue
            words.append(Word(text=text, x=min(r.left for r in group),
                              y=max(r.bottom for r in group),
                              cost=cost, snapped=changed))
        if not words:
            # Пустой кадр — штатный путь, а не отказ: между автоматонами слов
            # на экране нет вовсе.
            return AutomatonObservation(t=frame.t, words=())
        self.with_words += 1
        words.sort(key=lambda word: -word.y)
        return AutomatonObservation(t=frame.t, words=tuple(words))

    def annotate(self, frame: Frame, observation: Observation | None) -> np.ndarray:
        """Кадр с рамками найденных слов и их расшифровкой (FR-VIS-1)."""
        import cv2

        canvas = np.asarray(frame.image).copy()
        if not isinstance(observation, AutomatonObservation):
            return canvas
        for index, word in enumerate(observation.words):
            colour = (0, 255, 0) if index == 0 else (0, 180, 255)
            cv2.rectangle(canvas, (word.x - 2, word.y - 20), (word.x + 8 * len(word.text), word.y + 2),
                          colour, 1)
            cv2.putText(canvas, f"{word.text} {word.cost:.3f}", (word.x, word.y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
        return canvas

    def stats(self) -> str:
        if not self.frames:
            return "кадров не было"
        return (f"слова найдены на {self.with_words / self.frames:.0%} кадров "
                f"({self.with_words} из {self.frames})")


def _phrases(rects: list[Rect]) -> list[list[Rect]]:
    """Сгруппировать строки в фразы: перенос — не два слова, а одно.

    Признак переноса — строки стоят друг под другом и пересекаются по
    горизонтали. Названия в игре центрированы, поэтому пересечение у них
    почти полное, а у разных слов на разных автоматонах его нет вовсе.
    """
    groups: list[list[Rect]] = []
    for rect in sorted(rects, key=lambda r: r.top):
        for group in groups:
            last = group[-1]
            gap = rect.top - last.bottom
            centre = abs((rect.left + rect.right) - (last.left + last.right)) / 2
            if (0 <= gap <= last.height * LINE_GAP_RATIO
                    and centre <= CENTRE_RATIO * max(rect.width, last.width)):
                group.append(rect)
                break
        else:
            groups.append([rect])
    return groups


def observe(image: np.ndarray, *, t: float | None = None,
            hud_fraction: float = HUD_FRACTION,
            max_words: int = MAX_WORDS) -> AutomatonObservation:
    """Разовое чтение кадра — для тестов и разбора записей."""
    detector = AutomatonAttackDetector(hud_fraction=hud_fraction, max_words=max_words)
    frame = Frame(image=image, t=t if t is not None else time.perf_counter(), index=0)
    return detector.detect(frame)
