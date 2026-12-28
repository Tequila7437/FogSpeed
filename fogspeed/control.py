"""SI units throughout. V denotes the two-percent contrast visibility in metres."""

import math
from dataclasses import dataclass
from typing import Optional


def _number(value: float) -> float:
    if not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite, nonnegative value")
    return value


def _visibility(value: float) -> float:
    if _number(value) == 0:
        raise ValueError("Visibility must be positive")
    return value


def braking_distance(speed: float, deceleration: float = 3.0) -> float:
    """Distance travelled after braking begins, with constant deceleration."""
    if _number(deceleration) == 0:
        raise ValueError("Deceleration must be positive")
    return _number(speed) ** 2 / (2 * deceleration)


def _limit(distance: float, delay: float) -> float:
    # Solve delay * v + v^2 / (2a) = distance for v >= 0, a = 3 m/s².
    return 3.0 * (-delay + math.sqrt(delay**2 + 2.0 * max(distance, 0.0) / 3.0))


def safe_speed(visibility: float) -> float:
    """Evaluation threshold shared by all policies, in m/s."""
    return _limit(0.66 * 0.766 * _visibility(visibility) - 1.5, 0.5)


def target_speed(visibility: float) -> float:
    """Speed requested by the layer before detection, in m/s."""
    return _limit(0.49 * 0.766 * _visibility(visibility) - 2.0, 0.6)


def slowdown(visibility: float, initial: float = 10.0) -> float:
    delta = _number(initial) - target_speed(visibility)
    return min(3.0, max(1.0, delta**2 / (2.0 * 1.9417 * visibility)))


@dataclass(frozen=True)
class Command:
    speed: float
    policy_input: float
    braking: bool
    latched: bool
    onset: bool
    cruise: bool


class SafetyLayer:
    """Stateful longitudinal command at one simulation step.

    Construct a new instance for each run. Supply the two observer log odds
    together, or omit both between queries. Policy adapters apply the speed
    cap and the tracker converts waypoints to controls.
    """

    def __init__(self, visibility: float, initial: float = 10.0, *, rounded=False):
        self.target = target_speed(visibility)
        self.ramp = slowdown(visibility, initial)
        if rounded:
            # The original command-line interface passes four decimal places.
            self.target = float(f"{self.target:.4f}")
            self.ramp = float(f"{self.ramp:.4f}")
        self.command = None
        self.last_time = None
        self.seen = None
        self.braking = False
        self.latched = False

    def step(
        self, time: float, speed: float, lane: Optional[float] = None, roadside: Optional[float] = None
    ) -> Command:
        _number(time)
        _number(speed)
        if (lane is None) != (roadside is None):
            raise ValueError("Both observer scores are required for a query")
        if lane is not None and not (math.isfinite(lane) and math.isfinite(roadside)):
            raise ValueError("Nonfinite observer score")
        if self.last_time is None:
            self.last_time = time
            self.command = max(self.target, speed - 0.7 * self.ramp) if speed > self.target else speed
        if time < self.last_time:
            raise ValueError("Timestamps must be nondecreasing")
        if lane is not None and lane > 0.0 and roadside <= 0.5:
            self.seen = time
        previous = self.braking
        self.latched |= previous and speed < 0.5
        hold = self.seen is not None and time - self.seen < 2.0 - 1e-9
        self.braking = self.latched or hold or (previous and speed < 2.3)
        goal = 0.0 if self.braking else self.target
        dt = time - self.last_time
        if self.command > goal:
            self.command = max(goal, self.command - (3.0 if self.braking else self.ramp) * dt)
        else:
            self.command = min(goal, self.command + dt)
        self.last_time = time
        cruise = not self.braking and self.command == self.target
        return Command(
            self.command,
            self.command + 0.2 if cruise else self.command,
            self.braking,
            self.latched,
            self.braking and not previous,
            cruise,
        )
