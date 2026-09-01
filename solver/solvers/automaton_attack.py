"""Решатель «Атаки автоматонов»: что набирать и в каком порядке.

Предсказания здесь нет вовсе. Нет движущейся цели, нет окна попадания, и
компенсировать нечего: сквозная задержка 32 мс на слове, которое живёт
секунды, не значит ничего. Самое дорогое в стенде — планировщик и
калибровка латентности — в этой миниигре не участвует.

Всё содержание — в **порядке**. Слов на экране бывает несколько, у каждого
свой срок, и упущенное слово сбрасывает множитель, то есть половину счёта.
Срочность видна прямо в кадре: слово едет вниз со своим автоматоном, поэтому
самое нижнее прилетит первым.

Вторая опора — то, что **игра игнорирует неверную букву**. Из этого следует
больше, чем кажется:

- набирать надо лучшую догадку всегда, даже если слова нет в словаре:
  пропуск и опечатка стоят одного множителя, но опечатку можно доиграть, а
  пропуск уже не отменить;
- прогресс копится. Если по догадке «BOOTH» игра приняла «BOOT», повторный
  набор допишет только «S» — остальные нажатия она пропустит сама.

Поэтому повтор набора по живому слову не ошибка, а штатный способ дожать.

Требования: FR-SLV-1, FR-SLV-6.
"""

from __future__ import annotations

import logging

from solver.solvers.base import Action
from solver.vision.automaton_attack import AutomatonObservation, Word
from solver.vision.base import Observation

log = logging.getLogger(__name__)

# Сколько раз подряд слово должно прочитаться одинаково, прежде чем его
# набирать. При 95 к/с это стоит около 10 мс против 400 мс на сам набор —
# защита от разбора, дрогнувшего на одном кадре, обходится даром.
MIN_SIGHTINGS = 2

# Сколько ждать, прежде чем набирать то же слово заново. Набранное игра
# показывает не мгновенно, и без паузы солвер лупит по одному слову очередями.
#
# Порядок величины задаёт не набор, а поток кадров: игра отдаёт около двадцати
# уникальных кадров в секунду, и раньше чем через два-три кадра узнать о
# судьбе набранного всё равно неоткуда.
RETRY_S = 0.15

# Насколько разными должны быть чтения, чтобы считаться разными словами.
# На живом прогоне «PARASMA» и «FAPASMA» чередовались от кадра к кадру, и
# память по точному тексту принимала каждое дрожание за новое слово: одно
# слово было набрано 27 раз за свою жизнь.
#
# Но послабление стоит давать только длинным. У коротких слов расстояние в
# одну правку — это уже другое слово: «TUSK» и «DUSK», «LINA» и «LUNA»,
# «KEZ» и «HEX». Пока порог был общим, солвер, набрав одно, принимал соседнее
# за повтор первого и блокировал его — и пропускал обычные слова пачками.
# Дрожание разбора на коротких словах и не возникает: они читаются одинаково
# кадр за кадром, потому что коротки.
SAME_WORD_EDITS = 2
SAME_WORD_MIN_LENGTH = 7

# Нижняя граница паузы между любыми двумя наборами — страховка от очереди
# наборов, если чтения разойдутся сильнее порога выше.
#
# Была 0.25 с, когда знак стоил 40 мс и слово набиралось за 200–800 мс. На
# стенде выяснилось, что игра принимает знаки и при паузе 1 мс: набор упал до
# 10–60 мс, и страховка стала занимать 80–95% цикла — то есть сама
# превратилась в потолок темпа. Два кадра игры (около 100 мс) — это столько,
# сколько нужно, чтобы вообще увидеть результат прошлого набора.
MIN_GAP_S = 0.08

# Сколько раз подряд дожимать одно слово. Если игра не приняла его и с
# четвёртого раза, дело не в недожатии, и место в очереди дороже.
MAX_ATTEMPTS = 4

# Слово, не набранное ни разу, но и не исчезнувшее дольше этого времени, —
# признак того, что набор до игры не доходит. Пишем в лог: молчаливое
# бездействие выглядит как «солвер тупит», а не как отказ.
STUCK_S = 3.0


class AutomatonAttackSolver:
    """Набирает самое срочное слово на экране."""

    def __init__(self, *, min_sightings: int = MIN_SIGHTINGS,
                 retry_s: float = RETRY_S,
                 min_gap_s: float = MIN_GAP_S,
                 max_attempts: int = MAX_ATTEMPTS,
                 type_unknown: bool = True) -> None:
        self.min_sightings = min_sightings
        self.retry_s = retry_s
        self.min_gap_s = min_gap_s
        self.max_attempts = max_attempts
        # Набирать ли слово, которого нет в словаре. По умолчанию да: игра
        # игнорирует неверную букву, поэтому догадка ничего не стоит, а
        # пропуск стоит множителя.
        self.type_unknown = type_unknown
        self.reset()

    def reset(self) -> None:
        """Забыть историю: началась новая партия."""
        self._sightings: dict[str, int] = {}
        self._first_seen: dict[str, float] = {}
        self._last_text: str | None = None
        self._last_typed_at: float | None = None
        self._attempts = 0
        self.typed = 0
        self.retries = 0
        self.skipped_unstable = 0

    def on_observation(self, observation: Observation | None) -> Action | None:
        if not isinstance(observation, AutomatonObservation):
            return None
        now = observation.t
        visible = {word.text for word in observation.words}

        # Слово исчезло — набрано либо истекло; помнить о нём больше нечего,
        # а то же слово скоро прилетит на новом автоматоне.
        #
        # Сравнение нестрогое, и это существенно. Счётчик, привязанный к
        # точному тексту, у длинной фразы не набирался никогда: чтение слегка
        # гуляет от кадра к кадру («VERYMUCH» / «VERYMUCI»), варианты сбивали
        # счётчики друг другу, порог в два наблюдения не достигался, и набор
        # не начинался вовсе. Игрок видел это как «на длинных фразах ввода
        # нет совсем» — и терял с ними множитель и 250 очков разом.
        for text in list(self._sightings):
            if not any(_same_word(text, seen) for seen in visible):
                self._sightings.pop(text, None)
                self._first_seen.pop(text, None)
        if self._last_text is not None and not any(
            _same_word(self._last_text, text) for text in visible
        ):
            self._last_text = None
            self._last_typed_at = None
            self._attempts = 0

        for word in observation.words:
            key = self._key_for(word.text)
            self._sightings[key] = self._sightings.get(key, 0) + 1
            self._first_seen.setdefault(key, now)

        for word in observation.words:          # уже по убыванию срочности
            action = self._consider(word, now)
            if action is not None:
                return action
        return None

    def note_typed(self, text: str, t: float) -> None:
        """Учесть набор, сделанный мимо солвера — например, руками через
        окошко подстраховки. Без этого солвер тут же начал бы дожимать то же
        слово по своему расписанию, споря с человеком."""
        self._last_text = text
        self._last_typed_at = t
        self._attempts = self.max_attempts

    def _key_for(self, text: str) -> str:
        """Под каким ключом помнить это чтение.

        Дрожание разбора не должно плодить новые записи: одно и то же слово,
        прочитанное чуть по-разному, обязано копить наблюдения в один счётчик.
        """
        for key in self._sightings:
            if _same_word(key, text):
                return key
        return text

    def _consider(self, word: Word, now: float) -> Action | None:
        if not word.letters:
            return None
        if not self.type_unknown and not word.snapped and not _known(word):
            return None
        if self._sightings.get(self._key_for(word.text), 0) < self.min_sightings:
            self.skipped_unstable += 1
            return None

        # Дрожание разбора не делает слово новым: «PARASMA» и «FAPASMA» — одно
        # и то же слово, прочитанное дважды по-разному.
        again = self._last_text is not None and _same_word(self._last_text, word.text)
        if self._last_typed_at is not None:
            since = now - self._last_typed_at
            if since < self.min_gap_s:
                return None
            if again and since < self.retry_s:
                return None
        if again and self._attempts >= self.max_attempts:
            return None

        waited = now - self._first_seen.get(self._key_for(word.text), now)
        if again and waited > STUCK_S:
            log.warning("слово %r висит %.1f с после набора — нажатия не доходят?",
                        word.text, waited)

        self._attempts = self._attempts + 1 if again else 1
        self._last_text = word.text
        self._last_typed_at = now
        self.typed += 1
        self.retries += again
        return Action(
            at=now,
            kind="type",
            reason=(f"{'дожимаю' if again else 'набираю'} {word.text!r}, "
                    f"низ на {word.y}, невязка {word.cost:.3f}"
                    f"{', поправлено словарём' if word.snapped else ''}"),
            detail={"text": word.letters, "word": word.text,
                    "y": word.y, "retry": again},
        )


def _same_word(left: str, right: str) -> bool:
    """Одно ли это слово, прочитанное с дрожанием разбора."""
    from solver.vision.text import _edit_distance

    a, b = left.replace(" ", ""), right.replace(" ", "")
    if a == b:
        return True
    if min(len(a), len(b)) < SAME_WORD_MIN_LENGTH:
        return False
    return _edit_distance(a, b, SAME_WORD_EDITS) <= SAME_WORD_EDITS


def _known(word: Word) -> bool:
    from solver.vision.text import dictionary

    return word.text in dictionary()
