"""Exact Decimal conversions, tick/lot rounding, and YAML config validation."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from pathlib import Path
from typing import Any
import math
import yaml


class ValidationError(ValueError):
    """Raised when configuration, market data, or order inputs fail validation."""


def to_decimal(value: Decimal | int | float | str, field_name: str = "value") -> Decimal:
    """Convert a numeric or string value into a finite Decimal."""
    if isinstance(value, bool):
        raise ValidationError(f"{field_name} cannot be a boolean")
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise ValidationError(f"{field_name} must be finite, got {value}")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValidationError(f"Invalid decimal for {field_name}: {value!r}") from exc
    if not dec.is_finite():
        raise ValidationError(f"{field_name} must be finite, got {dec}")
    return dec


def round_to_tick(
    price: Decimal,
    tick_size: Decimal,
    mode: str = "nearest",
) -> Decimal:
    """Round a Decimal price to a valid positive tick increment."""
    if tick_size <= Decimal("0"):
        raise ValidationError(f"tick_size must be positive, got {tick_size}")
    if not price.is_finite():
        raise ValidationError(f"price must be finite, got {price}")
    rounding_map = {
        "nearest": ROUND_HALF_UP,
        "down": ROUND_FLOOR,
        "up": ROUND_CEILING,
    }
    if mode not in rounding_map:
        raise ValidationError(f"Unsupported rounding mode: {mode}")
    steps = (price / tick_size).quantize(Decimal("1"), rounding=rounding_map[mode])
    return (steps * tick_size).quantize(tick_size)


def round_to_lot(quantity: Decimal, lot_size: Decimal, mode: str = "down") -> Decimal:
    """Round a quantity to an integer multiple of lot_size."""
    if lot_size <= Decimal("0"):
        raise ValidationError(f"lot_size must be positive, got {lot_size}")
    rounding = ROUND_FLOOR if mode == "down" else ROUND_HALF_UP
    lots = (quantity / lot_size).quantize(Decimal("1"), rounding=rounding)
    return (lots * lot_size).quantize(lot_size)


def is_tick_aligned(price: Decimal, tick_size: Decimal) -> bool:
    """Return True if price is an exact integer multiple of tick_size."""
    if tick_size <= Decimal("0"):
        return False
    return (price % tick_size) == Decimal("0")


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file into a dictionary."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValidationError(f"Expected mapping in config {file_path}, got {type(data).__name__}")
    return data
