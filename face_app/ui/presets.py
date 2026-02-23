"""Preset persistence helpers for autoframe + censor controls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

from PySide6.QtCore import QStandardPaths

from ..core.frame_pipeline import ControlsState

PRESET_VERSION = 1
PRESET_FILE_NAME = "presets.json"
DEFAULT_PRESET_NAME = "Default"
OFF_PRESET_NAME = "Off"
_EFFECT_PREFIXES = ("autoframe_", "censor_")


def preset_attr_names() -> list[str]:
    """Return controls attrs that are allowed inside effect presets."""
    state = ControlsState()
    return [name for name in state.__dict__.keys() if name.startswith(_EFFECT_PREFIXES)]


def build_effects_subset(state: ControlsState) -> dict[str, object]:
    """Extract only autoframe/censor controls from a state snapshot."""
    return {name: getattr(state, name) for name in preset_attr_names()}


def build_builtin_presets(default_state: Optional[ControlsState] = None) -> dict[str, dict[str, object]]:
    """Return built-in presets."""
    base_state = default_state or ControlsState()
    default_subset = build_effects_subset(base_state)
    off_subset = default_subset.copy()
    off_subset["autoframe_enable"] = False
    off_subset["censor_enable"] = False
    return {
        DEFAULT_PRESET_NAME: default_subset,
        OFF_PRESET_NAME: off_subset,
    }


def ordered_preset_names(presets: Mapping[str, Mapping[str, object]]) -> list[str]:
    names = sorted(presets.keys(), key=lambda value: value.casefold())
    if DEFAULT_PRESET_NAME in names:
        names.remove(DEFAULT_PRESET_NAME)
        names.insert(0, DEFAULT_PRESET_NAME)
    return names


def presets_file_path() -> Path:
    """Resolve preset storage file in a per-user config directory."""
    base = QStandardPaths.writableLocation(QStandardPaths.AppConfigLocation)
    candidates: list[Path] = []
    if base:
        candidates.append(Path(base) / "FaceApp")
    candidates.append(Path.home() / ".face_app" / "FaceApp")

    for folder in candidates:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            return folder / PRESET_FILE_NAME
        except Exception:
            continue

    return Path.cwd() / PRESET_FILE_NAME


def load_presets(default_state: Optional[ControlsState] = None) -> tuple[dict[str, dict[str, object]], Optional[str]]:
    """Load presets from disk, falling back to built-ins on any error."""
    builtins = build_builtin_presets(default_state)
    default_subset = builtins[DEFAULT_PRESET_NAME]
    path = presets_file_path()

    if not path.exists():
        write_error = save_presets(builtins, default_state=default_state)
        if write_error:
            return builtins, f"Using built-ins; could not write preset file: {write_error}"
        return builtins, None

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return builtins, f"Using built-ins; preset file is corrupted: {exc}"

    if not isinstance(data, dict):
        return builtins, "Using built-ins; preset file format is invalid."

    raw_presets = data.get("presets")
    if not isinstance(raw_presets, dict):
        return builtins, "Using built-ins; preset list is missing."

    presets = _sanitize_presets(raw_presets, default_subset)
    if DEFAULT_PRESET_NAME not in presets:
        presets[DEFAULT_PRESET_NAME] = builtins[DEFAULT_PRESET_NAME].copy()
    if OFF_PRESET_NAME not in presets:
        presets[OFF_PRESET_NAME] = builtins[OFF_PRESET_NAME].copy()
    if not presets:
        presets = builtins
    return presets, None


def save_presets(
    presets: Mapping[str, Mapping[str, object]],
    default_state: Optional[ControlsState] = None,
) -> Optional[str]:
    """Persist presets to disk; return an error message on failure."""
    builtins = build_builtin_presets(default_state)
    default_subset = builtins[DEFAULT_PRESET_NAME]
    sanitized = _sanitize_presets(presets, default_subset)
    if DEFAULT_PRESET_NAME not in sanitized:
        sanitized[DEFAULT_PRESET_NAME] = builtins[DEFAULT_PRESET_NAME].copy()

    path = presets_file_path()
    payload = {
        "version": PRESET_VERSION,
        "presets": sanitized,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return None
    except Exception as exc:
        return str(exc)


def _sanitize_presets(
    presets: Mapping[str, Mapping[str, object]] | Mapping[str, object],
    defaults: Mapping[str, object],
) -> dict[str, dict[str, object]]:
    sanitized: dict[str, dict[str, object]] = {}
    for raw_name, raw_values in presets.items():
        if not isinstance(raw_name, str):
            continue
        name = raw_name.strip()
        if not name or not isinstance(raw_values, Mapping):
            continue
        sanitized[name] = _sanitize_values(raw_values, defaults)
    return sanitized


def _sanitize_values(values: Mapping[str, object], defaults: Mapping[str, object]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, default_value in defaults.items():
        raw_value = values.get(key, default_value)
        out[key] = _coerce_value(raw_value, default_value)
    return out


def _coerce_value(raw_value: Any, default_value: object) -> object:
    if isinstance(default_value, bool):
        if isinstance(raw_value, bool):
            return raw_value
        if isinstance(raw_value, (int, float)):
            return bool(raw_value)
        if isinstance(raw_value, str):
            value = raw_value.strip().lower()
            if value in {"1", "true", "yes", "on"}:
                return True
            if value in {"0", "false", "no", "off"}:
                return False
        return default_value

    if isinstance(default_value, int):
        if isinstance(raw_value, (int, float)):
            return int(raw_value)
        if isinstance(raw_value, str):
            try:
                return int(float(raw_value))
            except Exception:
                return default_value
        return default_value

    if isinstance(default_value, float):
        if isinstance(raw_value, (int, float)):
            return float(raw_value)
        if isinstance(raw_value, str):
            try:
                return float(raw_value)
            except Exception:
                return default_value
        return default_value

    if isinstance(default_value, str):
        return str(raw_value)

    return default_value
