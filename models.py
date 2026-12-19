"""Discover effort families and route Hermes selections to native agy IDs."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time

try:
    from .process import _no_window
except ImportError:
    from process import _no_window

logger = logging.getLogger(__name__)

# Compatibility exports used by client.py; neither invents account models.
_FALLBACK_MODELS: tuple[str, ...] = ()
_MODEL_ALIASES: dict[str, str] = {}

# Official agy --effort vocabulary, not a model availability table.
_CLI_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def model_effort(model: str | None) -> str | None:
    """Recognize a native effort suffix without changing the inference ID."""
    suffix = (model or "").rpartition("-")[2]
    return suffix if suffix in _CLI_EFFORTS else None


def supports_effort_flag(model: str | None) -> bool:
    """Only manual suffixless Gemini requests accept the separate CLI flag."""
    return bool(model and model.startswith("gemini-") and not model_effort(model))


def _normalize_effort(effort: str | None) -> str | None:
    if not effort:
        return None
    value = str(effort).strip().lower()
    if value in ("none", "off", "minimal"):
        return "low"
    return value if value in _CLI_EFFORTS else None


_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]*")
_TABLE_HEADERS = {"id", "model", "model id", "model_id"}
_DIAGNOSTIC_IDS = {"error", "warning", "failed", "failure"}


def _parse_model_table(output: str) -> list[str] | None:
    """Validate agy's ID/name table; preserve IDs, order and case exactly.

    None means invalid/incomplete discovery; [] is a successful empty output.
    Progress or headers alone cannot establish a successful empty table.
    """
    models: list[str] = []
    seen: set[str] = set()
    metadata = False
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().rstrip(".") == "fetching available models":
            metadata = True
            continue
        fields = raw_line.split("\t")
        model_id = fields[0]
        if (
            len(fields) == 2
            and model_id.lower() in _TABLE_HEADERS
            and fields[1].strip().lower() in {"name", "model name", "display name"}
        ):
            metadata = True
            continue
        if (
            len(fields) != 2
            or not fields[1].strip()
            or not _MODEL_ID.fullmatch(model_id)
            or model_id.lower().rstrip(":") in _DIAGNOSTIC_IDS | _TABLE_HEADERS
        ):
            return None
        if model_id not in seen:
            seen.add(model_id)
            models.append(model_id)
    return None if metadata and not models else models


class Catalog:
    def __init__(self, ids: list[str]):
        self.native = frozenset(ids)
        groups: dict[str, dict[str, str]] = {}
        for model in ids:
            tier = model_effort(model)
            base = model.rpartition("-")[0]
            if tier and base and base not in self.native and not model_effort(base):
                groups.setdefault(base, {})[tier] = model

        # Keep singletons selectable by their exact ID. A saved family may
        # still resolve to its last remaining tier after an account change.
        self.variants = {
            base: {tier: rows[tier] for tier in _CLI_EFFORTS if tier in rows}
            for base, rows in groups.items()
        }
        labels = {
            model: base for base, rows in groups.items() if len(rows) > 1
            for model in rows.values()
        }
        self.options = tuple(dict.fromkeys(labels.get(model, model) for model in ids))


# Hermes can restore its picker from disk in a fresh process. Rebuild routing
# lazily in that case, and avoid a subprocess per hook or conversation turn.
_lock = threading.Lock()
_cached_key = None
_cached_catalog: Catalog | None = None
_expires = 0.0


def discover(command: str, timeout: float = 15, *, refresh: bool = False) -> Catalog | None:
    global _cached_key, _cached_catalog, _expires
    key = (command, os.getenv("HOME"), os.getenv("ANTIGRAVITY_CONFIG_DIR"))
    with _lock:
        if not refresh and key == _cached_key and time.monotonic() < _expires:
            return _cached_catalog
        ids = None
        try:
            result = subprocess.run(
                [command, "models"], capture_output=True, text=True,
                stdin=subprocess.DEVNULL, timeout=timeout, **_no_window(),
            )
            if result.returncode == 0:
                ids = _parse_model_table(result.stdout)
        except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
            logger.debug("Antigravity model discovery failed: %s", exc)
        _cached_key = key
        _cached_catalog = Catalog(ids) if ids is not None else None
        _expires = time.monotonic() + (300 if ids is not None else 5)
        return _cached_catalog


def supported_efforts(model: str | None, command: str) -> tuple[str, ...]:
    if not model or model_effort(model):
        return ()
    catalog = discover(command)
    if catalog:
        if model in catalog.native:
            return ()
        if model in catalog.variants:
            return tuple(catalog.variants[model])
    return _CLI_EFFORTS if supports_effort_flag(model) else ()


def resolve_model_and_effort(
    model: str | None,
    reasoning_effort: str | None = None,
    *,
    command: str | None = None,
) -> tuple[str, str | None]:
    """Exact variants always win. A family consumes effort in its native ID."""
    if not model or model_effort(model):
        return model or "", None
    effort = _normalize_effort(reasoning_effort)
    catalog = discover(command) if command else None
    if catalog and model in catalog.native:
        return model, None
    variants = catalog.variants.get(model) if catalog else None
    if variants:
        target = effort or ("high" if model == "gemini-helium" else "medium")
        rank = _CLI_EFFORTS.index(target)
        # Ordered tiers break ties toward the cheaper setting.
        tier = min(variants, key=lambda t: abs(_CLI_EFFORTS.index(t) - rank))
        return variants[tier], None
    return model, effort if supports_effort_flag(model) else None
