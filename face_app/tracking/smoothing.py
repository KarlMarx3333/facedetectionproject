"""Smoothing utilities for tracked face state."""

from __future__ import annotations

import math
from typing import Tuple


Vec2 = Tuple[float, float]


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def clamp01(value: float) -> float:
    return clamp(value, 0.0, 1.0)


def exp_smooth_scalar(current: float, target: float, k: float, dt: float) -> float:
    if dt <= 0:
        return current
    alpha = 1.0 - math.exp(-k * dt)
    return current + (target - current) * alpha


def exp_smooth_vec2(current: Vec2, target: Vec2, k: float, dt: float) -> Vec2:
    return (
        exp_smooth_scalar(current[0], target[0], k, dt),
        exp_smooth_scalar(current[1], target[1], k, dt),
    )


def clamp_step_scalar(current: float, target: float, max_speed_per_s: float, dt: float) -> float:
    if dt <= 0:
        return current
    max_step = max_speed_per_s * dt
    delta = clamp(target - current, -max_step, max_step)
    return current + delta


def clamp_step_vec2(current: Vec2, target: Vec2, max_speed_per_s: float, dt: float) -> Vec2:
    return (
        clamp_step_scalar(current[0], target[0], max_speed_per_s, dt),
        clamp_step_scalar(current[1], target[1], max_speed_per_s, dt),
    )


def smooth_with_speed_limit_scalar(
    current: float,
    target: float,
    k: float,
    max_speed_per_s: float,
    dt: float,
) -> float:
    interim = clamp_step_scalar(current, target, max_speed_per_s, dt)
    return exp_smooth_scalar(current, interim, k, dt)


def smooth_with_speed_limit_vec2(
    current: Vec2,
    target: Vec2,
    k: float,
    max_speed_per_s: float,
    dt: float,
) -> Vec2:
    interim = clamp_step_vec2(current, target, max_speed_per_s, dt)
    return exp_smooth_vec2(current, interim, k, dt)
