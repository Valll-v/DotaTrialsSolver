"""Решатель «Сапожного сноса»: держать тележку под сапогом.

**Прицел — в текущий X сапога, а не в точку встречи.** Прогноз был написан и
**отвергнут замером**: по боевой записи он промахивался мимо места падения на
67 px против 49 у наивного прицела, а доля попаданий в ширину тележки падала
с 57% до 44%. Причины две — скорость по двум засечкам слишком шумная, а сапог
ещё и отскакивает от кирпичей посреди полёта, обнуляя всякую экстраполяцию.

Код прогноза оставлен в `_aim` неподключённым: он понадобится, если сапог
разгонится настолько, что тележка перестанет успевать, — но тогда сперва
придётся сделать честную оценку скорости по нескольким засечкам, а не по двум.

Опасность здесь не в точности, а в **тупике**. Со слов игрока: сапог
разгоняется в пределах уровня, а сбросить разгон можно лишь пройдя уровень
или потеряв сапог. Если на поле остались одни неуязвимые кирпичи, уровень не
пройти — и партия медленно проигрывается сама. Лечится это не точностью, а
сменой цели, поэтому солвер такую ситуацию **распознаёт и говорит о ней**, а
управление в ней забирает человек.

Требования: FR-SLV-1, FR-SLV-6.
"""

from __future__ import annotations

import logging

from solver.solvers.base import Action
from solver.vision.base import Observation
from solver.vision.boot_breaker import BootObservation

log = logging.getLogger(__name__)

# Мёртвая зона, пиксели. Тележка проходит около 32 px за кадр при 43 к/с, и с
# зоной меньше этого шага она заколеблется вокруг цели, дёргая клавиши каждый
# кадр. Ширина тележки 114 px, так что промах в 30 px её середина покрывает.
#
# Была поднята до 40 по симулятору и **возвращена обратно по живому прогону**:
# симулятор обещал 44 пойманных из 46 против 42, а в игре промахи выросли с
# 9% до 13%. Симулятор врёт по устройству: сапог в нём берётся из старой
# записи, где тележка стояла в других местах, — а траектория зависит от того,
# куда пришёлся удар. После первого же касания смоделированный мир расходится
# с настоящим, и всё, что дальше, — вымысел. Оговорку об этом я написал в самом
# симуляторе и сам же ею пренебрёг.
DEADBAND = 30.0

# Сколько держать последнюю известную цель, когда сапог не виден. Он теряется
# на каждом шестом кадре, и бросать руль на это время хуже, чем доехать до
# места, где его видели: он всё равно летит по прямой.
MEMORY_S = 0.4

# Быстрее этого сапог не летает: по записи 490 px/с, берём с запасом втрое.
# Кандидат, до которого от прошлого положения пришлось бы лететь быстрее, —
# не сапог, а другое тёплое пятно.
MAX_BOOT_SPEED = 1500.0

# Через сколько без единой засечки считать, что след потерян и выбирать
# кандидата заново, без оглядки на прошлое.
TRACK_MEMORY_S = 0.5

# Сколько след может простоять на месте, прежде чем признать его чужим.
# Сапог не стоит никогда: он либо летит, либо его нет. Без этой проверки
# слежение залипает на неподвижном тёплом пятне арки и паркует тележку под
# ним — со стороны это выглядит как «бот замер и ничего не делает».
STILL_S = 0.6
STILL_RADIUS = 12.0

# Упреждение на сквозную задержку, секунды. Ноль — целиться в текущее
# положение сапога.
LEAD_S = 0.0

# Сколько засечек назад смотреть, оценивая скорость. Две — минимум, по
# которому вообще можно провести прямую; больше не нужно, потому что после
# каждого удара скорость меняется скачком, и длинное окно её только смажет.
VELOCITY_SPAN_S = 0.12

# Сколько кирпичам стоять нетронутыми, прежде чем счесть уровень тупиком.
# Признак — не цвет, а неподвижность: цветом неуязвимость не выдаётся (на
# четвёртом уровне всё поле блёклое и прекрасно сносится). А вот если площадь
# кирпичей не убывает, значит сапог по ним попасть не может, уровень не
# пройти, и разгон уже не сбросить.
STUCK_S = 12.0

# Насколько площадь кирпичей должна убыть, чтобы считать, что дело идёт.
# Меньше — это мигание кирпича в момент удара, а не снос.
PROGRESS_PIXELS = 400

# Сколько ждать сапога, прежде чем решить, что игра ждёт выстрела. Между
# уровнями и после потери сапога игра просит «выбрать позицию» и ждёт мыши —
# а мышь по уговору за игроком. Возить тележку в это время бессмысленно.
LAUNCH_WAIT_S = 3.0


class BootBreakerSolver:
    """Ведёт тележку под сапог. Возвращает действие только при смене курса."""

    def __init__(self, *, deadband: float = DEADBAND, memory_s: float = MEMORY_S,
                 stuck_s: float = STUCK_S, lead_s: float = LEAD_S) -> None:
        self.deadband = deadband
        self.memory_s = memory_s
        self.stuck_s = stuck_s
        self.lead_s = lead_s
        self.reset()

    def reset(self) -> None:
        """Забыть историю: началась новая партия."""
        self._direction = 0
        self._boot: tuple[float, float] | None = None
        self._boot_at: float | None = None
        self._previous: tuple[tuple[float, float], float] | None = None
        self._moved_at: float | None = None
        self._target: float | None = None
        self._target_at: float | None = None
        self._stuck_since: float | None = None
        self._bricks: int | None = None
        self._bricks_at: float | None = None
        self._seen_at: float | None = None
        self.stuck = False
        self.waiting = False
        self.changes = 0

    def on_observation(self, observation: Observation | None) -> Action | None:
        if not isinstance(observation, BootObservation):
            return None
        now = observation.t
        self._note_stuck(observation, now)
        self._note_waiting(observation, now)

        boot = self._pick(observation, now)
        if boot is not None:
            self._previous = (self._boot, self._boot_at) if self._boot_at else None
            if (self._boot is None
                    or abs(boot[0] - self._boot[0]) > STILL_RADIUS
                    or abs(boot[1] - self._boot[1]) > STILL_RADIUS):
                self._moved_at = now
            self._boot, self._boot_at = boot, now
            self._target = self._lead(boot, now)
            self._target_at = now
        elif self._target_at is not None and now - self._target_at > self.memory_s:
            # Сапога давно не видно: он либо потерян, либо мы смотрим не туда.
            # Ехать по памяти дальше нечестно — останавливаемся.
            self._target = None

        direction = self._steer(observation)
        if direction == self._direction:
            return None
        previous = self._direction
        self._direction = direction
        self.changes += 1
        return Action(
            at=now,
            kind="steer",
            reason=self._reason(observation, previous, direction),
            detail={"direction": direction, "cart": observation.cart,
                    "target": self._target},
        )

    def _pick(self, observation: BootObservation,
              now: float) -> tuple[float, float] | None:
        """Выбрать сапог из тёплых кандидатов кадра.

        Детектор отдаёт всё тёплое, потому что отсев по движению стоил бы ему
        трёх четвертей засечек. Отличить сапог от прочего тепла умеет только
        тот, кто помнит прошлый кадр, — то есть солвер.
        """
        candidates = observation.candidates or (
            ((*observation.boot, False),) if observation.boot else ())
        if not candidates:
            return None

        # След, простоявший на месте, — не сапог: сапог не стоит никогда.
        frozen = (self._moved_at is not None and now - self._moved_at > STILL_S)
        stale = (self._boot_at is None or now - self._boot_at > TRACK_MEMORY_S
                 or frozen)
        if frozen:
            # След не просто устарел — он оказался чужим. Забываем его целиком,
            # иначе следующий же кадр подхватит то же неподвижное пятно.
            self._boot = None
            self._boot_at = None
            self._moved_at = now
        if not stale and self._boot is not None:
            elapsed = max(now - self._boot_at, 1e-3)
            reach = MAX_BOOT_SPEED * elapsed
            near = [(abs(x - self._boot[0]) + abs(y - self._boot[1]), x, y, moved)
                    for x, y, moved in candidates
                    if abs(x - self._boot[0]) <= reach and abs(y - self._boot[1]) <= reach]
            if near:
                # Среди близких предпочитаем того, кто двигался: сапог
                # движется всегда, неподвижное тепло — это фон.
                near.sort(key=lambda item: (not item[3], item[0]))
                return (near[0][1], near[0][2])
            return None          # всё слишком далеко: это не наш сапог

        # Следа нет — начать его можно только с движущегося кандидата.
        # Брать «самое крупное тёплое» нельзя: самые крупные пятна как раз
        # неподвижные, это арка и край тележки, и слежение залипало на них,
        # паркуя тележку под фоном.
        for x, y, moved in candidates:
            if moved:
                return (x, y)
        return None

    def _lead(self, boot: tuple[float, float], now: float) -> float:
        """Куда ехать с поправкой на задержку.

        Полный прогноз до линии тележки замером отвергнут: скорость по двум
        засечкам слишком шумная, а сапог отскакивает от кирпичей. Но короткое
        упреждение — другое дело: чем короче горизонт, тем меньше цена ошибки
        в скорости, а компенсирует оно ровно то, что съедает попадания.

        По симулятору на боевой записи задержка стоит дорого: 0 мс — 39 из 40
        пойманных, 100 мс — 31, 200 мс — 19. Ни мёртвая зона, ни скорость
        тележки на этом фоне не значат почти ничего.
        """
        if self.lead_s <= 0 or self._previous is None or self._boot_at is None:
            return boot[0]
        (px, _), pt = self._previous
        span = self._boot_at - pt
        if span <= 0 or span > VELOCITY_SPAN_S:
            return boot[0]
        return boot[0] + (boot[0] - px) / span * self.lead_s

    def _aim(self, observation: BootObservation, now: float) -> float | None:
        """Куда ехать: точка встречи сапога с линией тележки.

        Отражения от боковых стен — складывание координаты: продолжаем прямую
        и зеркалим X относительно границ столько раз, сколько нужно. Это одна
        формула вместо цикла по кадрам, и она не копит ошибку.
        """
        if self._boot is None:
            return None
        x, y = self._boot
        if self._previous is None or observation.cart_line <= 0:
            return x
        (px, py), pt = self._previous
        span = now - pt
        if span <= 0 or span > VELOCITY_SPAN_S:
            return x
        vy = (y - py) / span
        if vy <= 1.0:
            # Летит вверх или завис: где он окажется, пока неизвестно —
            # держимся под ним, дальше будет видно.
            return x
        fall = (observation.cart_line - y) / vy
        if fall <= 0:
            return x
        target = x + (x - px) / span * fall

        left, _, right, _ = observation.field
        width = right - left
        if width <= 0:
            return target
        # Складывание: путь длиной в два поля возвращает точку на место.
        shifted = (target - left) % (2 * width)
        if shifted < 0:
            shifted += 2 * width
        if shifted > width:
            shifted = 2 * width - shifted
        return left + shifted

    def _steer(self, observation: BootObservation) -> int:
        if self._target is None or observation.cart is None:
            return 0
        error = self._target - observation.cart
        if abs(error) <= self.deadband:
            return 0
        return 1 if error > 0 else -1

    def _note_stuck(self, observation: BootObservation, now: float) -> None:
        """Тупик — это когда кирпичей не убавляется, а не когда они серые."""
        bricks = observation.bricks
        if self._bricks is None or bricks <= self._bricks - PROGRESS_PIXELS:
            self._bricks, self._bricks_at = bricks, now
            if self.stuck:
                self.stuck = False
                log.info("кирпичи снова сносятся")
            return
        if bricks > self._bricks + PROGRESS_PIXELS:
            # Кирпичей стало больше — начался новый уровень.
            self._bricks, self._bricks_at = bricks, now
            self.stuck = False
            return
        if (self._bricks_at is not None and not self.stuck
                and now - self._bricks_at >= self.stuck_s):
            self.stuck = True
            log.warning("кирпичей не убавляется %.0f с — похоже, сапогу до них "
                        "не достать: уровень не пройти, разгон не сбросить",
                        now - self._bricks_at)

    def _note_waiting(self, observation: BootObservation, now: float) -> None:
        """Игра ждёт выстрела: сапога нет, а тележка на месте."""
        if observation.boot is not None or observation.candidates:
            self._seen_at = now
            if self.waiting:
                self.waiting = False
            return
        if self._seen_at is None:
            self._seen_at = now
            return
        if not self.waiting and now - self._seen_at >= LAUNCH_WAIT_S:
            self.waiting = True
            log.info("сапога нет %.0f с — игра ждёт выстрела мышью",
                     now - self._seen_at)

    def _reason(self, observation: BootObservation, was: int, now: int) -> str:
        names = {-1: "влево", 0: "стоп", 1: "вправо"}
        if self._target is None or observation.cart is None:
            return f"{names[now]}: цели не вижу"
        return (f"{names[now]}: сапог на {self._target:.0f}, "
                f"тележка на {observation.cart:.0f}, "
                f"промах {self._target - observation.cart:+.0f}")
