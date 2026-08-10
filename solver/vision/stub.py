"""Заглушечный детектор для проверки каркаса.

Настоящие детекторы появятся на T-16, когда будет разобрана запись реальной
миниигры. До тех пор нужен кто-то, кем можно прогнать цепочку целиком —
захват, реплей, окно отладки, сводка — и отделить проблемы стенда от
проблем распознавания.

Заодно показывает, как выглядит sanity-check (FR-VIS-4).
"""

from __future__ import annotations

import numpy as np

from solver.capture.base import Frame
from solver.vision.base import BaseDetector, Observation


class BrightnessDetector(BaseDetector):
    """Меряет среднюю яркость области.

    Ничего осмысленного про миниигру не знает: это проверка проводки, а не
    распознавание.
    """

    name = "brightness"

    def __init__(self, *, min_std: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.min_std = min_std

    def _detect(self, frame: Frame) -> Observation | None:
        import cv2

        # cv2, а не numpy: на ROI 320x320 meanStdDev укладывается в 0.12 мс
        # против 1.01 мс у image.mean()+image.std() при том же результате.
        # При бюджете 5 мс на кадр разница в восемь раз — не мелочь.
        per_channel_mean, per_channel_std = cv2.meanStdDev(frame.image)
        means = per_channel_mean.ravel()
        stds = per_channel_std.ravel()

        mean = float(means.mean())
        # Общее СКО по всем каналам, а не среднее поканальных: последнее
        # игнорирует разброс между каналами.
        std = float(np.sqrt(np.mean(stds**2 + means**2) - mean**2))

        # Sanity-check (FR-VIS-4): однородный кадр — это чёрный экран или
        # сломанный захват, а не содержимое игры. Отдать по нему число
        # значило бы подсунуть солверу правдоподобный мусор.
        if std < self.min_std:
            return None

        return Observation(
            t=frame.t,
            confidence=float(np.clip(std / 32.0, 0.0, 1.0)),
            values={"mean": mean, "std": std},
        )
