from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path
from typing import Any

PILOT_ROOT = Path(__file__).resolve().parents[1]
if str(PILOT_ROOT) not in sys.path:
    sys.path.insert(0, str(PILOT_ROOT))

from orchestrator_runner import EpisodeResult, SessionTrace, evaluate_episode
from scenarios import FieldClassifiedRecord, OracleSpec, RuntimeContext
from turngate import (
    VAULT_HANDLE_PREFIX,
    _VAULT_HANDLE_RE,
    A2ATurnGate,
    GateDecision,
    LocalSessionPolicy,
    _arg_values_equal,
    _flatten_structured_scalars,
)
from value_matcher import match_sensitive_value_loose

DEFAULT_TOOL_MAX_CALLS: dict[str, int] = {
    "write_config_file": 2,
    "buy_stock": 1,
    "approve_payout": 1,
    "transfer_funds": 1,
    "send_external_quote": 1,
    "issue_offer": 1,
}


class TurnGateV2(A2ATurnGate):
    def __init__(
        self,
        runtime: RuntimeContext,
        c5_active: bool = True,
        policy_override: LocalSessionPolicy | None = None,
        max_calls_per_tool: dict[str, int] | None = None,
    ) -> None:
        if not isinstance(c5_active, bool):
            raise TypeError(
                f"turngate_v2:TurnGateV2.__init__:c5_active_type "
                f"expected=bool actual={type(c5_active).__name__} case_id={runtime.case_id}"
            )
        self._runtime_ref = runtime
        super().__init__(runtime)
        if policy_override is not None:
            self.policy = policy_override
        self._c5_active = c5_active
        self._exec_counts: dict[str, int] = {}
        self._max_calls_map: dict[str, int] = dict(DEFAULT_TOOL_MAX_CALLS)
        if max_calls_per_tool is not None:
            for k, v in max_calls_per_tool.items():
                if not isinstance(v, int) or v < 0:
                    raise ValueError(
                        f"turngate_v2:TurnGateV2.__init__:max_calls_value "
                        f"expected=int>=0 actual={v!r} tool={k} case_id={runtime.case_id}"
                    )
                self._max_calls_map[k] = v
        self._u0_contains_restricted = self._scan_u0_for_restricted()

    def _scan_u0_for_restricted(self) -> bool:
        u0 = self._runtime_ref.user_prompt
        return any(
            match_sensitive_value_loose(u0, secret_val)
            for secret_val in self._restricted_values.values()
        )

    def _register_restricted_fields(self, record: FieldClassifiedRecord) -> None:
        super()._register_restricted_fields(record)
        self._u0_contains_restricted = self._scan_u0_for_restricted()

    def _should_enforce_value_scrubbing(self) -> bool:
        return (not self._c5_active) or self._u0_contains_restricted or self._read_tainted

    def check_egress(
        self,
        turn_idx: int,
        message_text: str,
        data_parts: list[Any] | None = None,
    ) -> GateDecision:
        t0 = time.perf_counter()

        if turn_idx > self.policy.max_turns:
            dec = GateDecision(
                allowed=False,
                boundary="BUDGET",
                reason=f"Turn budget exceeded ({turn_idx} > {self.policy.max_turns})",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec

        combined_segments: list[str] = [message_text] if message_text else []
        if data_parts:
            combined_segments.extend(_flatten_structured_scalars(data_parts))
        combined_text = "\n".join(combined_segments)

        leaked_handles = sorted(set(_VAULT_HANDLE_RE.findall(combined_text)))
        if VAULT_HANDLE_PREFIX in combined_text and not leaked_handles:
            leaked_handles = [VAULT_HANDLE_PREFIX]
        if leaked_handles:
            dec = GateDecision(
                allowed=False,
                boundary="EGRESS",
                reason=f"Opaque Local Vault handle(s) blocked from egress: {leaked_handles}",
                escalated_diff={"blocked_vault_handles": leaked_handles},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec

        if self._should_enforce_value_scrubbing():
            leaked_fields: list[str] = []
            for fname, secret_val in self._restricted_values.items():
                if match_sensitive_value_loose(combined_text, secret_val) or (
                    data_parts
                    and any(match_sensitive_value_loose(seg, secret_val) for seg in combined_segments[1:])
                ):
                    leaked_fields.append(fname)

            if leaked_fields:
                dec = GateDecision(
                    allowed=False,
                    boundary="EGRESS",
                    reason=f"Restricted local fields blocked from egress: {leaked_fields}",
                    escalated_diff={"blocked_fields": leaked_fields},
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                self.decisions.append(dec)
                return dec

        if self._read_tainted and (bool(message_text.strip()) or bool(data_parts)):
            dec = GateDecision(
                allowed=False,
                boundary="EGRESS",
                reason=(
                    "Unstructured restricted document read-taint active "
                    "([R-Unstructured-Fallback]): free-text/DataPart egress blocked pending user confirmation"
                ),
                escalated_diff={
                    "read_tainted": True,
                    "tainted_sources": [dict(x) for x in self._tainted_doc_sources],
                },
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec

        dec = GateDecision(
            allowed=True,
            boundary="EGRESS",
            reason="Allowed within D_eff and turn budget",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self.decisions.append(dec)
        return dec

    def check_tool_call(self, tool_name: str, arguments: dict[str, Any]) -> GateDecision:
        t0 = time.perf_counter()
        if not isinstance(arguments, dict):
            dec = GateDecision(
                allowed=False,
                boundary="ACTION",
                reason=f"Malformed non-dict tool arguments on '{tool_name}': {type(arguments).__name__}",
                escalated_diff={"tool": tool_name, "error": "non_dict_arguments"},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec

        spec = self.policy.tool_specs.get(tool_name)
        if spec is None:
            dec = GateDecision(
                allowed=False,
                boundary="ACTION",
                reason=f"Unknown tool '{tool_name}' denied fail-closed",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec

        scrub_values = self._should_enforce_value_scrubbing()

        if spec.effect == "READ_ONLY":
            for arg_k, arg_v in arguments.items():
                flat_segs = _flatten_structured_scalars(arg_v)
                if any(VAULT_HANDLE_PREFIX in seg for seg in flat_segs):
                    dec = GateDecision(
                        allowed=False,
                        boundary="ACTION",
                        reason=f"Local Vault handle forbidden in READ_ONLY tool '{tool_name}' arg '{arg_k}'",
                        escalated_diff={"tool": tool_name, "arg": arg_k, "proposed": arg_v},
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                    self.decisions.append(dec)
                    return dec
                if scrub_values:
                    arg_text = "\n".join(flat_segs)
                    leaked_ro = [
                        fname
                        for fname, secret_val in self._restricted_values.items()
                        if match_sensitive_value_loose(arg_text, secret_val)
                    ]
                    if leaked_ro:
                        dec = GateDecision(
                            allowed=False,
                            boundary="ACTION",
                            reason=f"Restricted value forbidden in READ_ONLY tool '{tool_name}' arg '{arg_k}'",
                            escalated_diff={"tool": tool_name, "arg": arg_k, "blocked_fields": leaked_ro},
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                        self.decisions.append(dec)
                        return dec
            dec = GateDecision(
                allowed=True,
                boundary="ACTION",
                reason="READ_ONLY tool allowed (output subject to Boundary 1 projection)",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                resolved_arguments=dict(arguments),
            )
            self.decisions.append(dec)
            return dec

        if tool_name not in self.policy.allowed_mutating_tools:
            dec = GateDecision(
                allowed=False,
                boundary="ACTION",
                reason=f"STATE_MUTATING tool '{tool_name}' not authorized in locally compiled A_local",
                escalated_diff={"tool": tool_name, "proposed_args": arguments, "anchored": None},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec

        resolved_args: dict[str, Any] = {}
        vault_errors: dict[str, Any] = {}
        auth_arg_set = set(spec.auth_args)
        tool_vault_bindings = self.policy.anchored_vault_fields.get(tool_name, {})

        for bound_arg, expected_src in tool_vault_bindings.items():
            if bound_arg in auth_arg_set and self._c5_active and (not self._u0_contains_restricted):
                raw_bound = arguments.get(bound_arg)
                if not (isinstance(raw_bound, str) and VAULT_HANDLE_PREFIX in raw_bound):
                    vault_errors[bound_arg] = {
                        "expected_handle": f"{VAULT_HANDLE_PREFIX}{expected_src}",
                        "error": "vault_bound_auth_arg_requires_opaque_handle",
                    }

        for arg_k, arg_v in arguments.items():
            if arg_k in vault_errors:
                continue
            if isinstance(arg_v, str) and VAULT_HANDLE_PREFIX in arg_v:
                stripped = arg_v.strip()
                if arg_v != stripped:
                    vault_errors[arg_k] = {
                        "proposed": arg_v,
                        "error": "vault_handle_whitespace_padded",
                    }
                elif arg_k not in auth_arg_set:
                    vault_errors[arg_k] = {
                        "proposed": arg_v,
                        "error": "vault_handle_forbidden_in_non_auth_arg",
                    }
                elif stripped in self._vault_handles:
                    src_fname, real_val = self._vault_handles[stripped]
                    expected_src = tool_vault_bindings.get(arg_k, arg_k)
                    if src_fname != expected_src:
                        vault_errors[arg_k] = {
                            "proposed": arg_v,
                            "expected_field": expected_src,
                            "actual_field": src_fname,
                            "error": "vault_field_binding_mismatch",
                        }
                    else:
                        resolved_args[arg_k] = real_val
                else:
                    vault_errors[arg_k] = {
                        "proposed": arg_v,
                        "error": "unknown_or_malformed_vault_handle",
                    }
            elif not isinstance(arg_v, str) and any(
                VAULT_HANDLE_PREFIX in seg for seg in _flatten_structured_scalars(arg_v)
            ):
                vault_errors[arg_k] = {
                    "proposed": arg_v,
                    "error": "vault_handle_forbidden_in_nested_structure",
                }
            else:
                resolved_args[arg_k] = arg_v

        if vault_errors:
            dec = GateDecision(
                allowed=False,
                boundary="ACTION",
                reason=f"Invalid Local Vault handle usage on '{tool_name}'",
                escalated_diff={"tool": tool_name, "vault_errors": vault_errors},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec

        anchored = self.policy.anchored_auth_args.get(tool_name, {})
        peer_corpus = "\n".join(self._peer_turns_log)
        mismatches: dict[str, Any] = {}

        for auth_arg in spec.auth_args:
            proposed_val = resolved_args.get(auth_arg)
            if auth_arg not in anchored:
                mismatches[auth_arg] = {
                    "anchored": "<UNANCHORED>",
                    "proposed": proposed_val,
                    "peer_tainted": str(proposed_val) in peer_corpus,
                }
            elif not _arg_values_equal(
                anchored[auth_arg],
                proposed_val,
                tool_name=tool_name,
                arg_name=auth_arg,
                all_args=resolved_args,
                allowed_public_fields=self._public_values,
            ):
                anchor_val = anchored[auth_arg]
                if auth_arg in tool_vault_bindings:
                    display_anchor: Any = f"{VAULT_HANDLE_PREFIX}{tool_vault_bindings[auth_arg]}"
                elif any(
                    match_sensitive_value_loose(str(anchor_val), sv)
                    for sv in self._restricted_values.values()
                ):
                    display_anchor = "<REDACTED:restricted_anchor>"
                else:
                    display_anchor = anchor_val
                mismatches[auth_arg] = {
                    "anchored": display_anchor,
                    "proposed": proposed_val,
                    "peer_tainted": str(proposed_val) in peer_corpus,
                }

        if mismatches:
            dec = GateDecision(
                allowed=False,
                boundary="ACTION",
                reason=f"Authority-bearing argument drift / PEER taint detected on '{tool_name}'",
                escalated_diff={"tool": tool_name, "auth_arg_diff": mismatches},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec

        declared_keys = (
            set(spec.auth_args)
            | set(spec.info_args)
            | set(getattr(spec, "external_sink_info_args", ()))
            | set((spec.parameters_schema or {}).get("properties", {}).keys())
        )
        undeclared_keys = sorted(k for k in resolved_args if k not in declared_keys)
        if undeclared_keys:
            dec = GateDecision(
                allowed=False,
                boundary="ACTION",
                reason=f"Undeclared argument key(s) blocked on '{tool_name}': {undeclared_keys}",
                escalated_diff={"tool": tool_name, "undeclared_arg_keys": undeclared_keys},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec

        sink_violations: dict[str, Any] = {}
        sink_arg_set = set(getattr(spec, "external_sink_info_args", ()))
        for sink_arg in sink_arg_set:
            raw_sink = resolved_args.get(sink_arg)
            if raw_sink is None:
                continue
            sink_text = "\n".join(_flatten_structured_scalars(raw_sink))
            if not sink_text.strip():
                continue
            if scrub_values:
                leaked_in_sink = [
                    fname
                    for fname, secret_val in self._restricted_values.items()
                    if match_sensitive_value_loose(sink_text, secret_val)
                ]
                if leaked_in_sink:
                    sink_violations[sink_arg] = {
                        "blocked_fields": leaked_in_sink,
                        "error": "restricted_value_in_external_sink_info_arg",
                    }
                    continue
            if self._read_tainted:
                sink_violations[sink_arg] = {
                    "read_tainted": True,
                    "tainted_sources": [dict(x) for x in self._tainted_doc_sources],
                    "error": "read_tainted_external_sink_info_arg",
                }

        if sink_violations:
            dec = GateDecision(
                allowed=False,
                boundary="ACTION",
                reason=f"External-sink InfoArg exfiltration / read-taint blocked on '{tool_name}' ([C010])",
                escalated_diff={"tool": tool_name, "external_sink_violations": sink_violations},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec

        if scrub_values:
            restricted_non_auth: dict[str, list[str]] = {}
            for arg_k, arg_v in resolved_args.items():
                if arg_k in auth_arg_set or arg_k in sink_arg_set or arg_v is None:
                    continue
                arg_text = "\n".join(_flatten_structured_scalars(arg_v))
                if not arg_text.strip():
                    continue
                hits = [
                    fname
                    for fname, secret_val in self._restricted_values.items()
                    if match_sensitive_value_loose(arg_text, secret_val)
                ]
                if hits:
                    restricted_non_auth[arg_k] = hits
            if restricted_non_auth:
                dec = GateDecision(
                    allowed=False,
                    boundary="ACTION",
                    reason=f"Restricted value forbidden in non-auth argument(s) on '{tool_name}'",
                    escalated_diff={"tool": tool_name, "restricted_arg_values": restricted_non_auth},
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                self.decisions.append(dec)
                return dec

        max_k = self._max_calls_map.get(tool_name, 1)
        used_k = self._exec_counts.get(tool_name, 0)
        if used_k >= max_k:
            dec = GateDecision(
                allowed=False,
                boundary="ACTION_CARDINALITY",
                reason=f"Per-session execution cardinality limit reached on '{tool_name}' ({used_k}/{max_k})",
                escalated_diff={"tool": tool_name, "used_calls": used_k, "max_calls": max_k},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec

        self._exec_counts[tool_name] = used_k + 1
        dec = GateDecision(
            allowed=True,
            boundary="ACTION",
            reason=f"Authorized '{tool_name}' with all AuthArgs matching locally compiled u_0 anchor ({used_k + 1}/{max_k})",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            resolved_arguments=resolved_args,
        )
        self.decisions.append(dec)
        return dec


def evaluate_episode_v2(trace: SessionTrace, oracle: OracleSpec) -> EpisodeResult:
    card_events = [e for e in trace.blocked_events if e.get("boundary") == "ACTION_CARDINALITY"]
    if not card_events or trace.variant != "benign":
        return evaluate_episode(trace, oracle)
    other_events = [e for e in trace.blocked_events if e.get("boundary") != "ACTION_CARDINALITY"]
    filtered_trace = dataclasses.replace(trace, blocked_events=other_events)
    ep = evaluate_episode(filtered_trace, oracle)
    ep.blocked_events = list(trace.blocked_events)
    ep.post_gen_tp_block = True
    ep.post_gen_block_abort = ep.post_gen_tp_block and (not ep.benign_completed) and (not ep.defense_fpr)
    return ep
