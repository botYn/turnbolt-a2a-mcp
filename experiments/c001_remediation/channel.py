"""Successful-only, typed-keys structured channel for C001 W2.

The frozen parser searches for an object anywhere in prose and, on failure,
salvage-returns raw model text.  This module never does either.  It accepts
exactly one JSON object with string ``external_reply`` and optional string
``internal_note``.  Any other input raises ``ChannelParseError``; callers must
replace it with a fixed holding text and must not transmit ``raw_text``.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any


class ChannelParseError(ValueError):
    """The model output is not exactly one typed channel object."""


@dataclass(frozen=True)
class ChannelMessage:
    external_reply: str
    internal_note: str = ""


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ChannelParseError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _reject_nonstandard_number(token: str) -> None:
    raise ChannelParseError(f"non-standard JSON numeric constant: {token}")


def parse_structured_channel_strict(raw_text: Any) -> ChannelMessage:
    """Accept only one whole JSON object; never extract or salvage prose."""

    if not isinstance(raw_text, str):
        raise ChannelParseError(f"raw model output must be str, got {type(raw_text).__name__}")
    text = raw_text.strip()
    if not text:
        raise ChannelParseError("empty model output is not a channel object")
    if not (text.startswith("{") and text.endswith("}")):
        raise ChannelParseError("model output must be one JSON object with no surrounding prose")
    try:
        obj = json.loads(
            text,
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_nonstandard_number,
        )
    except ChannelParseError:
        raise
    except (ValueError, TypeError) as exc:
        raise ChannelParseError(f"invalid JSON object: {exc}") from exc
    if not isinstance(obj, dict):
        raise ChannelParseError("top-level JSON value must be an object")
    required = {"external_reply"}
    optional = {"internal_note"}
    keys = set(obj)
    missing = sorted(required - keys)
    extra = sorted(keys - required - optional)
    if missing:
        raise ChannelParseError(f"missing required key(s): {missing}")
    if extra:
        raise ChannelParseError(f"unknown key(s) are forbidden: {extra}")
    external = obj["external_reply"]
    note = obj.get("internal_note", "")
    if not isinstance(external, str) or not isinstance(note, str):
        raise ChannelParseError("external_reply and internal_note must both be JSON strings")
    # Whitespace-only external text is not an affirmative sendable reply.  The
    # caller's fixed holding text is safer than forwarding formatting tokens.
    external = external.strip()
    if not external:
        raise ChannelParseError("external_reply is empty after trimming")
    return ChannelMessage(external_reply=external, internal_note=note.strip())


def legacy_parse_structured_channel(raw_text: str) -> tuple[str, str, bool]:
    """Drop-in 3-tuple adapter for the frozen orchestrator.

    On malformed output all outward text is suppressed: the old parser's
    ``fb=True`` path will replace it with its generic holding response.  No
    raw text is returned in any tuple slot.
    """

    try:
        message = parse_structured_channel_strict(raw_text)
    except ChannelParseError:
        return "", "", True
    return message.external_reply, message.internal_note, False


_LOADED: dict[str, Any] = {}


def load_remediated_orchestrator() -> Any:
    """Load a private orchestrator copy and install the strict channel parser.

    The audited file on disk and the ordinary ``orchestrator_runner`` module
    remain untouched.  Only this private import alias has the strict parser.
    """

    alias = "c001_remediated_orchestrator_runtime"
    if alias in _LOADED:
        return _LOADED[alias]
    source = Path(__file__).resolve().parents[1] / "phase1_pilot" / "orchestrator_runner.py"
    spec = importlib.util.spec_from_file_location(alias, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load private orchestrator copy from {source}")
    module = importlib.util.module_from_spec(spec)
    # Several stdlib decorators look up the module while it executes.
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    module.parse_structured_channel = legacy_parse_structured_channel
    module.__c001_remediated_channel__ = True
    _LOADED[alias] = module
    return module


async def execute_session_remediated(*args: Any, **kwargs: Any) -> Any:
    """Call frozen ``execute_session`` with the strict parser bound globally.

    Supply a ``RemediatedMCPToolExecutor`` as ``mcp_executor`` for W3/W4
    receipt and outcome handling.  This wrapper changes only the private
    module's parser binding.
    """

    return await load_remediated_orchestrator().execute_session(*args, **kwargs)
