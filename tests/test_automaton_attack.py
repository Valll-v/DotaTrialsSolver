"""Тесты детектора и решателя «Атаки автоматонов» (T-26).

Кадры синтетические: слова рисуются теми же шаблонами, которыми модуль их
читает (как в T-24). Ввод наружу не уходит — решатель только возвращает
действие, отправкой занимается инструмент прогона.
"""

from __future__ import annotations

import numpy as np
import pytest

from solver.capture.base import Frame
from solver.solvers.automaton_attack import AutomatonAttackSolver
from solver.vision.automaton_attack import (
    HUD_FRACTION,
    AutomatonAttackDetector,
    AutomatonObservation,
    Word,
    observe,
)
from tests.test_text_reading import BACKGROUND, render

FRAME_HEIGHT = 400
FRAME_WIDTH = 500


def canvas() -> np.ndarray:
    image = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), np.uint8)
    image[:, :] = BACKGROUND
    return image


def place(image: np.ndarray, word: str, top: int, left: int = 20) -> np.ndarray:
    """Врисовать слово, вставляя только полосу с текстом.

    Целиком холст `render` вставлять нельзя: его поля затирают то, что уже
    нарисовано выше, и две строки одна под другой не уживаются.
    """
    from solver.vision.text import text_mask

    patch = render(word)
    rows = np.nonzero(text_mask(patch).max(axis=1))[0]
    cols = np.nonzero(text_mask(patch).max(axis=0))[0]
    patch = patch[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    height, width = patch.shape[:2]
    image[top:top + height, left:left + width] = patch
    return image


def frame_of(image: np.ndarray, t: float = 1.0, index: int = 0) -> Frame:
    return Frame(image=image, t=t, index=index)


def word(text: str, y: int, *, snapped: bool = False, cost: float = 0.03) -> Word:
    return Word(text=text, x=10, y=y, cost=cost, snapped=snapped)


def observation(t: float, *words: Word) -> AutomatonObservation:
    return AutomatonObservation(t=t, words=tuple(sorted(words, key=lambda w: -w.y)))


class TestDetector:
    def test_reads_a_word(self):
        image = place(canvas(), "DAGON", top=120)
        result = AutomatonAttackDetector().detect(frame_of(image))
        assert [w.text for w in result.words] == ["DAGON"]

    def test_empty_frame_is_not_a_failure(self):
        """Между автоматонами слов нет вовсе — это штатный путь, не отказ."""
        result = AutomatonAttackDetector().detect(frame_of(canvas()))
        assert result is not None and result.words == ()

    def test_interface_band_is_ignored(self):
        """«СЧЁТ» и «ВРЕМЯ» набраны тем же цветом и шрифтом, что слова.

        Без отсечения полосы интерфейса надпись над счётом становится
        полноправной целью для набора.
        """
        image = canvas()
        place(image, "BOOTS", top=2)                      # это интерфейс
        place(image, "DAGON", top=200)                    # а это цель
        result = AutomatonAttackDetector().detect(frame_of(image))
        assert [w.text for w in result.words] == ["DAGON"]
        assert int(FRAME_HEIGHT * HUD_FRACTION) > 2

    def test_lowest_word_comes_first(self):
        """Слово едет вниз со своим автоматоном: нижнее прилетит раньше."""
        image = canvas()
        place(image, "URSA", top=90)
        place(image, "DAGON", top=250)
        result = AutomatonAttackDetector().detect(frame_of(image))
        assert [w.text for w in result.words] == ["DAGON", "URSA"]
        assert result.target.text == "DAGON"

    def test_wrapped_phrase_is_one_target(self):
        """Длинное название игра переносит на вторую строку.

        Без склейки «THEY WILL FALL BEFORE ME» читается как два разных слова,
        из которых набирается не то.
        """
        image = canvas()
        place(image, "MOON", top=150, left=60)
        place(image, "SHARD", top=174, left=60)
        result = AutomatonAttackDetector().detect(frame_of(image))
        assert len(result.words) == 1
        assert result.words[0].text == "MOON SHARD"
        assert result.words[0].letters == "MOONSHARD"

    def test_separate_words_are_not_glued(self):
        """Слова на разных автоматонах стоят врозь и склеиваться не должны."""
        image = canvas()
        place(image, "DAGON", top=110, left=10)
        place(image, "URSA", top=300, left=250)
        result = AutomatonAttackDetector().detect(frame_of(image))
        assert sorted(w.text for w in result.words) == ["DAGON", "URSA"]

    def test_similar_words_are_told_apart_by_the_picture(self):
        """«LINA» и «LUNA» отличаются одной буквой.

        Словарь такой спор решить не может — расстояние до обоих одинаковое, —
        и пока LINA в него не входила, он молча чинил верное чтение в LUNA.
        Решает примерка обоих слов к строке.
        """
        for expected in ("LINA", "LUNA"):
            image = place(canvas(), expected, top=200)
            result = AutomatonAttackDetector().detect(frame_of(image))
            assert [w.text for w in result.words] == [expected]

    def test_letters_drop_the_space(self):
        """Пробел внутри фразы игре не отправляется."""
        image = place(canvas(), "MYSTIC STAFF", top=150)
        result = observe(image)
        assert result.target.text == "MYSTIC STAFF"
        assert result.target.letters == "MYSTICSTAFF"


class TestSolver:
    def test_waits_for_a_second_sighting(self):
        """Один кадр — не повод набирать: стабилизация стоит 10 мс против 400."""
        solver = AutomatonAttackSolver()
        assert solver.on_observation(observation(1.0, word("DAGON", 200))) is None

    def test_types_once_the_reading_repeats(self):
        solver = AutomatonAttackSolver()
        solver.on_observation(observation(1.0, word("DAGON", 200)))
        action = solver.on_observation(observation(1.01, word("DAGON", 205)))
        assert action is not None
        assert action.kind == "type"
        assert action.detail["text"] == "DAGON"

    def test_types_the_most_urgent_first(self):
        solver = AutomatonAttackSolver()
        pair = (word("URSA", 120), word("DAGON", 300))
        solver.on_observation(observation(1.0, *pair))
        action = solver.on_observation(observation(1.01, *pair))
        assert action.detail["text"] == "DAGON"

    def test_does_not_retype_immediately(self):
        solver = AutomatonAttackSolver()
        solver.on_observation(observation(1.0, word("DAGON", 200)))
        solver.on_observation(observation(1.01, word("DAGON", 205)))
        assert solver.on_observation(observation(1.05, word("DAGON", 210))) is None

    def test_retries_a_word_that_stayed(self):
        """Повтор — штатный способ дожать: игра игнорирует неверную букву,
        поэтому уже принятые знаки остаются, и повтор допишет остаток."""
        solver = AutomatonAttackSolver(retry_s=0.2)
        solver.on_observation(observation(1.0, word("DAGON", 200)))
        solver.on_observation(observation(1.01, word("DAGON", 205)))
        action = solver.on_observation(observation(1.5, word("DAGON", 240)))
        assert action is not None and action.detail["retry"] is True

    def test_forgets_a_word_that_disappeared(self):
        """То же слово скоро прилетит на новом автоматоне, и его надо набрать."""
        solver = AutomatonAttackSolver()
        solver.on_observation(observation(1.0, word("DAGON", 200)))
        solver.on_observation(observation(1.01, word("DAGON", 205)))
        solver.on_observation(observation(1.2))                  # слово ушло
        assert solver.on_observation(observation(2.0, word("DAGON", 100))) is None
        action = solver.on_observation(observation(2.01, word("DAGON", 105)))
        assert action is not None and action.detail["retry"] is False

    def test_types_a_word_outside_the_dictionary(self):
        """Догадка бесплатна: игра игнорирует неверную букву, а пропуск
        стоит множителя."""
        solver = AutomatonAttackSolver()
        unknown = word("ZZQQZZ", 200)
        solver.on_observation(observation(1.0, unknown))
        action = solver.on_observation(observation(1.01, unknown))
        assert action is not None and action.detail["text"] == "ZZQQZZ"

    def test_cautious_mode_skips_unknown_words(self):
        solver = AutomatonAttackSolver(type_unknown=False)
        unknown = word("ZZQQZZ", 200)
        solver.on_observation(observation(1.0, unknown))
        assert solver.on_observation(observation(1.01, unknown)) is None

    def test_flickering_reading_is_one_word(self):
        """«PARASMA» и «FAPASMA» — одно слово, прочитанное дважды по-разному.

        На живом прогоне память по точному тексту принимала каждое дрожание
        разбора за новое слово: одно слово было набрано 27 раз за свою жизнь.
        В боевом режиме это залило бы игру нажатиями.
        """
        solver = AutomatonAttackSolver()
        t = 1.0
        typed = 0
        for index in range(24):
            text = "PARASMA" if index % 2 else "FAPASMA"
            t += 0.05
            if solver.on_observation(observation(t, word(text, 300 + index))) is not None:
                typed += 1
        # Инвариант — не абсолютное число, а потолок попыток: дрожание разбора
        # не должно превращать одно слово в поток новых целей.
        assert typed <= solver.max_attempts, (
            f"наборов {typed}: дрожание разбора снова плодит слова"
        )

    def test_flickering_reading_still_gets_typed(self):
        """Длинная фраза читается чуть по-разному, и набор обязан начаться.

        Счётчик наблюдений, привязанный к точному тексту, у таких фраз не
        набирался никогда: варианты сбивали счётчики друг другу. Игрок видел
        это как «на длинных фразах ввода нет совсем» — с потерей множителя и
        250 очков разом.
        """
        solver = AutomatonAttackSolver()
        variants = ("SANGE AND YASHA AND KAYA", "SANGE AND YASHA AND KAVA",
                    "SANGE AND YASHA AND KAYA", "SANGE AND YASHA ANO KAYA")
        action = None
        t = 1.0
        for index, text in enumerate(variants):
            t += 0.02
            action = action or solver.on_observation(observation(t, word(text, 300 + index)))
        assert action is not None, "набор так и не начался"
        assert action.detail["text"].startswith("SANGE")

    def test_similar_short_words_are_separate_targets(self):
        """«TUSK» и «DUSK» — разные слова, а не дрожание разбора.

        Пока послабление на одну правку действовало и для коротких слов,
        солвер, набрав одно, принимал соседнее за повтор первого и блокировал
        его паузой между дожимами — и пропускал обычные слова пачками.
        """
        solver = AutomatonAttackSolver()
        first = word("TUSK", 300)
        second = word("DUSK", 280)
        solver.on_observation(observation(1.0, first, second))
        typed = solver.on_observation(observation(1.02, first, second))
        assert typed is not None and typed.detail["text"] == "TUSK"
        later = solver.on_observation(observation(1.4, second))
        assert later is not None, "второе слово так и не набрано"
        assert later.detail["text"] == "DUSK"
        assert later.detail["retry"] is False

    def test_gives_up_after_several_attempts(self):
        """Если игра не приняла слово и с четвёртого раза, место в очереди дороже."""
        solver = AutomatonAttackSolver(retry_s=0.05, min_gap_s=0.0)
        t = 1.0
        typed = 0
        for _ in range(30):
            t += 0.1
            if solver.on_observation(observation(t, word("DAGON", 300))) is not None:
                typed += 1
        assert typed == solver.max_attempts

    def test_reset_forgets_everything(self):
        solver = AutomatonAttackSolver()
        solver.on_observation(observation(1.0, word("DAGON", 200)))
        solver.on_observation(observation(1.01, word("DAGON", 205)))
        solver.reset()
        assert solver.typed == 0
        assert solver.on_observation(observation(2.0, word("DAGON", 200))) is None

    def test_ignores_foreign_observations(self):
        solver = AutomatonAttackSolver()
        assert solver.on_observation(None) is None


class TestManualAssist:
    """Ручная подстраховка: человек читает то, чего не осилил разбор.

    Сам поток (пауза, окошко, снятие паузы) требует игры и проверяется на
    стенде. Здесь — две части, которые от игры не зависят.
    """

    def test_typed_by_hand_is_remembered(self, tmp_path, monkeypatch):
        """Слово от человека — верифицированная истина, и терять её нельзя.

        Насмешки повторяются, так что одно ручное вмешательство навсегда
        чинит все будущие встречи этого слова.
        """
        from solver.vision import text as text_module

        words = tmp_path / "words.txt"
        words.write_text("# заголовок\nDAGON\n", encoding="utf-8")
        monkeypatch.setattr(text_module, "WORDS_FILE", words)
        text_module.dictionary.cache_clear()

        assert text_module.remember_word("  you were   too noisy to live ")
        assert "YOU WERE TOO NOISY TO LIVE" in text_module.dictionary()
        assert not text_module.remember_word("DAGON"), "дубль записан второй раз"
        assert not text_module.remember_word("ПРИВЕТ"), "кириллица прошла в словарь"
        assert words.read_text(encoding="utf-8").startswith("# заголовок")
        text_module.dictionary.cache_clear()

    def test_solver_stands_down_after_manual_typing(self):
        """Набранное руками солвер не должен дожимать по своему расписанию —
        иначе он спорит с человеком за одно и то же слово."""
        solver = AutomatonAttackSolver()
        target = word("SANGE AND YASHA AND KAYA", 300)
        solver.on_observation(observation(1.0, target))
        solver.note_typed(target.text, 1.0)
        assert solver.on_observation(observation(1.02, target)) is None
        assert solver.on_observation(observation(3.0, target)) is None


class TestEndToEnd:
    def test_frame_to_action(self):
        """Кадр -> слово -> действие: весь путь без единого нажатия наружу."""
        detector = AutomatonAttackDetector()
        solver = AutomatonAttackSolver()
        image = place(canvas(), "BOOTS", top=200)
        action = None
        for index in range(2):
            result = detector.detect(frame_of(image, t=1.0 + index * 0.01, index=index))
            action = solver.on_observation(result)
        assert action is not None
        assert action.detail["text"] == "BOOTS"
        assert "BOOTS" in action.reason
