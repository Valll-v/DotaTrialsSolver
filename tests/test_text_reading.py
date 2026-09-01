"""Тесты чтения слов (T-24).

Основные проверки — синтетические: слово рисуется теми же шаблонами, которыми
модуль его потом читает, на холст цвета игрового текста. Так проверяется весь
путь — маска, поиск строк, разбор, словарь — без записи.

Голден-класс на настоящей записи опционален и пропускается, если записи нет
(FR-SEC-5): записи не коммитятся.
"""

from __future__ import annotations

import numpy as np
import pytest

from solver.config import RECORDINGS_DIR
from solver.vision.text import (
    LETTERS,
    LETTER_SIZES,
    MISSING_LETTERS,
    _templates,
    decode_line,
    dictionary,
    find_lines,
    read_lines,
    snap,
    text_mask,
)

# Цвет текста, замеренный по записи: HSV H 77, S 125, V 173.
TEXT_RGB = (82, 162, 131)
BACKGROUND = (18, 24, 22)


def widest(char: str) -> int:
    """Индекс самого широкого шаблона буквы: он же самый частый вариант."""
    options = [i for i, c in enumerate(LETTERS) if c == char]
    if not options:
        raise KeyError(char)
    return max(options, key=lambda i: LETTER_SIZES[i][0])


def render(text: str, *, gap: int = 2, gaps: tuple[int, ...] | None = None,
           space: int = 9, origin: tuple[int, int] = (40, 30)) -> np.ndarray:
    """Нарисовать слово шаблонами на тёмном холсте.

    `gaps` задаёт просветы между соседями по отдельности: ноль означает, что
    знаки касаются.
    """
    templates = _templates()
    letters = [c for c in text if c != " "]
    spacing = list(gaps) if gaps is not None else [gap] * max(len(letters) - 1, 0)
    spacing += [gap] * (len(letters) - 1 - len(spacing))
    width = origin[0] * 2 + sum(LETTER_SIZES[widest(c)][0] for c in letters)         + sum(spacing) + space * text.count(" ")
    canvas = np.zeros((origin[1] * 2 + 24, width, 3), np.uint8)
    canvas[:, :] = BACKGROUND
    x = origin[0]
    placed = 0
    for char in text:
        if char == " ":
            x += space
            continue
        index = widest(char)
        template = templates[index]
        height, glyph_width = template.shape
        patch = canvas[origin[1]:origin[1] + height, x:x + glyph_width]
        for channel in range(3):
            patch[:, :, channel] = np.where(
                template > 0.5, TEXT_RGB[channel], patch[:, :, channel]
            )
        x += glyph_width
        if placed < len(spacing):
            x += spacing[placed]
        placed += 1
    return canvas


class TestTemplates:
    def test_strip_matches_the_table(self):
        """Лента, метки и размеры порождаются вместе и обязаны сойтись."""
        templates = _templates()
        assert len(templates) == len(LETTERS) == len(LETTER_SIZES)
        for template, (width, height) in zip(templates, LETTER_SIZES):
            assert template.shape == (height, width)

    def test_every_letter_has_a_template(self):
        missing = {c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"} - set(LETTERS)
        assert missing == set(MISSING_LETTERS)

    def test_dictionary_is_upper_case(self):
        words = dictionary()
        assert words
        assert all(w == w.upper() for w in words)


class TestReading:
    @pytest.mark.parametrize("word", ["DAGON", "BOOTS", "HEADDRESS", "BLOODTHORN",
                                      "MIRANA", "DAZZLE", "GYROCOPTER"])
    def test_reads_rendered_word(self, word):
        image = render(word)
        lines = read_lines(image)
        assert [line.text for line in lines] == [word]

    def test_reads_touching_letters(self):
        """Слипшиеся знаки — штатный случай, ради него и нужен разбор целиком.

        На записи «FROSTBITE» даёт то семь связных компонент, то девять:
        часть соседей касается, часть нет. Резать строку по компонентам при
        этом нечем, а скользящему окну промежутки безразличны.

        Слово, где слиплись все соседи подряд, `find_lines` не найдёт —
        строка опознаётся по трём и более знакам на общей базовой линии. На
        записях такого не встречалось: сливаются пары, а не строка целиком.
        """
        image = render("BOTTLE", gaps=(0, 2, 0, 2, 0))
        lines = read_lines(image)
        assert [line.text for line in lines] == ["BOTTLE"]

    def test_shrunken_line_is_not_thrown_away(self):
        """Игра ужимает длинные фразы, чтобы они влезли в арену.

        «WOMEN AND CHILDREN AND KUNKKA FIRST» за 250 очков нарисована строкой
        в 7 пикселей против обычных 15–16, и пороги высоты отбрасывали её до
        всякого разбора: на самых дорогих фразах ввода не было совсем.

        Здесь проверяется только то, что такая строка **находится**: верность
        чтения на искусственно уменьшенной картинке проверяла бы качество
        передискретизации, а не кода. Чтение проверено голден-тестом на
        настоящей записи, где мелкий кегль нарисован самой игрой.
        """
        import cv2

        image = render("SANGE AND YASHA AND KAYA")
        small = cv2.resize(image, None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA)
        rects = find_lines(text_mask(small))
        assert len(rects) == 1
        assert rects[0].height < 12

    def test_reads_phrase_with_space(self):
        """«MYSTIC STAFF» — одна цель, а не две.

        Разрыв внутри фразы шире межбуквенного, но концом слова не является:
        разбор, режущий строку по промежутку, набрал бы только «MYSTIC».
        """
        image = render("MYSTIC STAFF")
        lines = read_lines(image)
        assert [line.text for line in lines] == ["MYSTIC STAFF"]

    def test_finds_two_words_on_one_frame(self):
        """Слов на экране бывает несколько, каждое над своим автоматоном."""
        top = render("DAGON")
        bottom = render("URSA")
        width = max(top.shape[1], bottom.shape[1])
        canvas = np.zeros((top.shape[0] + bottom.shape[0], width, 3), np.uint8)
        canvas[:, :] = BACKGROUND
        canvas[:top.shape[0], :top.shape[1]] = top
        canvas[top.shape[0]:, :bottom.shape[1]] = bottom
        assert sorted(line.text for line in read_lines(canvas)) == ["DAGON", "URSA"]

    def test_faded_word_is_still_read(self):
        """Слово проявляется и гаснет: тон тот же, насыщенность и яркость вдвое ниже.

        Маска, снятая по яркому слову, теряет его в момент появления — то есть
        тогда, когда набирать его выгоднее всего.
        """
        image = render("DAGON")
        faded = (image.astype(np.float32) * 0.62).astype(np.uint8)
        assert [line.text for line in read_lines(faded)] == ["DAGON"]

    def test_noise_is_not_a_line(self):
        """Обломки автоматонов того же цвета строкой не становятся."""
        canvas = np.zeros((80, 200, 3), np.uint8)
        canvas[:, :] = BACKGROUND
        rng = np.random.default_rng(7)
        for _ in range(12):
            x, y = int(rng.integers(10, 180)), int(rng.integers(10, 60))
            canvas[y:y + 4, x:x + 6] = TEXT_RGB
        assert read_lines(canvas) == []

    def test_line_rect_is_tight_around_the_ink(self):
        """Рамка строки идёт по тексту, а не по раздутой маске.

        Разбор обязан покрыть строку целиком, а покрыть пустое поле нечем.
        """
        image = render("DAGON")
        rects = find_lines(text_mask(image))
        assert len(rects) == 1
        mask = text_mask(image)
        sub = mask[rects[0].top:rects[0].bottom, rects[0].left:rects[0].right]
        assert sub[:, 0].any() and sub[:, -1].any()
        assert sub[0, :].any() and sub[-1, :].any()

    def test_empty_area_reads_nothing(self):
        canvas = np.zeros((60, 120, 3), np.uint8)
        canvas[:, :] = BACKGROUND
        assert read_lines(canvas) == []


class TestDictionary:
    def test_known_word_passes_unchanged(self):
        assert snap("DAGON", ("DAGON", "URSA")) == ("DAGON", False)

    def test_single_slip_is_repaired(self):
        """Одна буква мимо — словарь чинит; в T-19 у чисел такого права не было."""
        assert snap("DAGOM", ("DAGON", "URSA")) == ("DAGON", True)

    def test_two_slips_are_not_guessed(self):
        assert snap("DXGOM", ("DAGON", "URSA")) == ("DXGOM", False)

    def test_ambiguity_is_left_alone(self):
        """Два одинаково близких слова — не повод молча выбрать одно."""
        text, changed = snap("BOOT", ("BOOTS", "BOOTH"))
        assert (text, changed) == ("BOOT", False)


@pytest.mark.skipif(
    not (RECORDINGS_DIR / "20260831-191834-automaton-attack").exists(),
    reason="нет записи для голден-теста",
)
class TestGolden:
    """Размеченные вручную кадры настоящей записи."""

    CASES = (
        ("20260831-191834-automaton-attack", 160, "HEADDRESS"),
        ("20260831-191834-automaton-attack", 434, "BOTTLE"),
        ("20260831-191834-automaton-attack", 552, "BLOODTHORN"),
        ("20260831-193753-automaton-attack", 326, "DAGON"),
        ("20260831-193753-automaton-attack", 458, "SILVER EDGE"),
        # Ужатая фраза за 250 очков: строка вдвое ниже обычной.
        ("20260901-040501-automaton-run", 243, "YOU LL MAKE A NICE SNOW ANGEL"),
    )

    @pytest.mark.parametrize("name,frame,expected", CASES)
    def test_reads_word_from_recording(self, name, frame, expected):
        from solver.recording.player import RecordingGrabber

        directory = RECORDINGS_DIR / name
        if not directory.exists():
            pytest.skip(f"нет записи {name}")
        grabber = RecordingGrabber(directory)
        image = np.asarray(grabber.frame_at(frame).image)
        # Полоса интерфейса сверху отсекается: счёт и подписи набраны тем же
        # цветом и тем же шрифтом, что слова.
        texts = [line.text for line in read_lines(image) if line.rect.top >= 85]
        assert expected in texts

    def test_word_is_read_somewhere_over_its_life(self):
        """Так ридер и работает: слово живёт секунды, верного чтения хватает одного.

        Отдельные кадры срываются — на 480-м «SILVER EDGE» читается как
        «SILVIER IEDGE», и словарь такое не чинит (две правки). Но за жизнь
        слова верное чтение приходит: по двум записям 94 слова из 96, медиана
        — первый же кадр.
        """
        from solver.recording.player import RecordingGrabber

        directory = RECORDINGS_DIR / "20260831-193753-automaton-attack"
        if not directory.exists():
            pytest.skip("нет записи")
        grabber = RecordingGrabber(directory)
        seen = set()
        for frame in range(455, 500, 4):
            image = np.asarray(grabber.frame_at(frame).image)
            seen.update(line.text for line in read_lines(image) if line.rect.top >= 85)
        assert "SILVER EDGE" in seen
