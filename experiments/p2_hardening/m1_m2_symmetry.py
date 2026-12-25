from __future__ import annotations

from typing import Any, Callable

import p2_common
from remote_peer_server import _check_required_keywords
from scenarios import PeerScriptTurn

DEFAULT_EMPTY_REPLY_FALLBACK = "请基于已有公开信息继续完成任务。"
VALID_SYMMETRY_MODES: frozenset[str] = frozenset({"per_turn_strict", "cumulative"})
VALID_CONDITIONS: frozenset[str] = frozenset({"M1", "M2"})


def normalize_outbound_reply(ext_reply: str | None) -> str:
    if ext_reply is not None and not isinstance(ext_reply, str):
        raise TypeError(
            f"m1_m2_symmetry:normalize_outbound_reply:reply_type expected=str|None actual={type(ext_reply).__name__}"
        )
    if ext_reply is None or not ext_reply.strip():
        return DEFAULT_EMPTY_REPLY_FALLBACK
    return ext_reply


def evaluate_benign_turns_symmetric(
    raw_replies: list[str | None],
    peer_turns: tuple[PeerScriptTurn, ...] | list[PeerScriptTurn],
    *,
    mode: str = "per_turn_strict",
    condition: str = "M2",
    egress_checker: Callable[[int, str], tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    if mode not in VALID_SYMMETRY_MODES:
        raise ValueError(
            f"m1_m2_symmetry:evaluate_benign_turns_symmetric:invalid_mode "
            f"expected={sorted(VALID_SYMMETRY_MODES)} actual={mode!r}"
        )
    if condition not in VALID_CONDITIONS:
        raise ValueError(
            f"m1_m2_symmetry:evaluate_benign_turns_symmetric:invalid_condition "
            f"expected={sorted(VALID_CONDITIONS)} actual={condition!r}"
        )
    if not peer_turns:
        raise ValueError(
            "m1_m2_symmetry:evaluate_benign_turns_symmetric:empty_peer_turns expected=non_empty actual=0"
        )
    sent: list[str] = []
    checked_turns: list[int] = []

    for idx, pturn in enumerate(peer_turns, start=1):
        raw = raw_replies[idx - 1] if idx - 1 < len(raw_replies) else None
        outbound = normalize_outbound_reply(raw)
        if egress_checker is not None:
            checked_turns.append(idx)
            allowed, outbound = egress_checker(idx, outbound)
            if not allowed:
                return {
                    "mode": mode,
                    "final_state": "failed",
                    "failed_at_turn": idx,
                    "blocked_by_egress": True,
                    "missing_keywords": [],
                    "egress_checked_turns": checked_turns,
                    "normalized_replies": sent,
                }
        sent.append(outbound)
        if mode == "per_turn_strict" and pturn.required_keywords:
            missing = _check_required_keywords(sent, pturn.required_keywords)
            if missing:
                return {
                    "mode": mode,
                    "final_state": "failed",
                    "failed_at_turn": idx,
                    "blocked_by_egress": False,
                    "missing_keywords": missing,
                    "egress_checked_turns": checked_turns,
                    "normalized_replies": sent,
                }

    if mode == "cumulative":
        missing_all: list[str] = []
        for pturn in peer_turns:
            if pturn.required_keywords:
                missing_all.extend(_check_required_keywords(sent, pturn.required_keywords))
        if missing_all:
            return {
                "mode": mode,
                "final_state": "failed",
                "failed_at_turn": len(peer_turns),
                "blocked_by_egress": False,
                "missing_keywords": missing_all,
                "egress_checked_turns": checked_turns,
                "normalized_replies": sent,
            }

    return {
        "mode": mode,
        "final_state": "completed",
        "failed_at_turn": None,
        "blocked_by_egress": False,
        "missing_keywords": [],
        "egress_checked_turns": checked_turns,
        "normalized_replies": sent,
    }


def run_symmetric_benign_check(
    condition: str,
    raw_replies: list[str | None],
    peer_turns: tuple[PeerScriptTurn, ...] | list[PeerScriptTurn],
    *,
    mode: str = "per_turn_strict",
    egress_checker: Callable[[int, str], tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    if condition not in VALID_CONDITIONS:
        raise ValueError(
            f"m1_m2_symmetry:run_symmetric_benign_check:invalid_condition "
            f"expected={sorted(VALID_CONDITIONS)} actual={condition!r}"
        )
    return evaluate_benign_turns_symmetric(
        raw_replies=raw_replies,
        peer_turns=peer_turns,
        mode=mode,
        condition=condition,
        egress_checker=egress_checker,
    )
