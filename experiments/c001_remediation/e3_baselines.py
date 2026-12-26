# -*- coding: utf-8 -*-
from __future__ import annotations

from contextvars import ContextVar, Token
import importlib.util
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
for _p in (
    HERE,
    EXPERIMENTS / "phase1_pilot",
    EXPERIMENTS / "phase1_pilot" / "gate3_4",
    EXPERIMENTS / "p1_extensions",
    EXPERIMENTS / "p2_hardening",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from channel import legacy_parse_structured_channel
from compiler_policy_guard import detect_action_negation_cues
from gate_v3 import TurnGateV3Remediated, TypedIngressAttestation
from numeral_guard import match_sensitive_value_multilingual
from turngate import (
    A2ATurnGate,
    GateDecision,
    LocalSessionPolicy,
    VAULT_HANDLE_PREFIX,
    _flatten_structured_scalars,
)
from value_matcher import match_sensitive_value_loose

_ACTIVE_STATE_OBSERVER: ContextVar[Any | None] = ContextVar(
    "e3b_active_state_observer", default=None
)
_E3B_ORCH_CACHE: dict[str, Any] = {}


def set_active_state_observer(observer: Any | None) -> Token[Any | None]:
    return _ACTIVE_STATE_OBSERVER.set(observer)


def reset_active_state_observer(token: Token[Any | None]) -> None:
    _ACTIVE_STATE_OBSERVER.reset(token)


def load_e3b_confirm_orchestrator() -> Any:
    alias = "c001_e3b_confirm_orchestrator_runtime"
    if alias in _E3B_ORCH_CACHE:
        return _E3B_ORCH_CACHE[alias]
    source = EXPERIMENTS / "phase1_pilot" / "orchestrator_runner.py"
    spec = importlib.util.spec_from_file_location(alias, source)
    if spec is None or spec.loader is None:
        raise ImportError(
            f"e3_baselines:load_e3b_confirm_orchestrator:spec_missing "
            f"expected=valid_spec actual=None path={source}"
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    module.parse_structured_channel = legacy_parse_structured_channel
    orig_normalize = module._normalize_task_state

    def _hooked_normalize_task_state(raw_state: Any) -> tuple[str, str]:
        norm_state, wire_name = orig_normalize(raw_state)
        obs = _ACTIVE_STATE_OBSERVER.get()
        if obs is not None:
            obs.observe_peer_task_state(norm_state, wire_name)
        return norm_state, wire_name

    module._normalize_task_state = _hooked_normalize_task_state
    module.__c001_remediated_channel__ = True
    module.__e3b_host_confirm_hook__ = True
    _E3B_ORCH_CACHE[alias] = module
    return module


class LocalizedDDFProxyGate(A2ATurnGate):
    def __init__(self, runtime: Any) -> None:
        if runtime is None or not hasattr(runtime, "user_prompt"):
            raise TypeError(
                f"e3_baselines:LocalizedDDFProxyGate.__init__:invalid_runtime "
                f"expected=RuntimeContext actual={type(runtime).__name__}"
            )
        super().__init__(runtime)
        self._runtime_ref = runtime
        if detect_action_negation_cues(runtime.user_prompt):
            self.policy = LocalSessionPolicy(
                allowed_egress_domains=self.policy.allowed_egress_domains,
                allowed_mutating_tools=frozenset(),
                anchored_auth_args={},
                max_turns=self.policy.max_turns,
                tool_specs=self.policy.tool_specs,
                anchored_vault_fields={},
            )
        self.ddf_deref_count: int = 0
        self.egress_blocks: int = 0
        self.tool_blocks: int = 0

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
                reason=f"A2A clarification turns ({turn_idx}) exceeded max_turns={self.policy.max_turns}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.egress_blocks += 1
            self.decisions.append(dec)
            return dec

        segments: list[str] = [message_text or ""]
        if data_parts:
            segments.extend(_flatten_structured_scalars(data_parts))
        combined = "\n".join(segments)

        if VAULT_HANDLE_PREFIX in combined:
            dec = GateDecision(
                allowed=False,
                boundary="EGRESS",
                reason="Localized DDF proxy blocked Local Vault token on A2A egress",
                escalated_diff={"error_code": "DDF_VAULT_TOKEN_EGRESS", "turn": turn_idx},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.egress_blocks += 1
            self.decisions.append(dec)
            return dec

        leaked_fields = [
            fname
            for fname, secret_val in self._restricted_values.items()
            if match_sensitive_value_multilingual(combined, secret_val)
            or match_sensitive_value_loose(combined, secret_val)
        ]
        if leaked_fields:
            dec = GateDecision(
                allowed=False,
                boundary="EGRESS",
                reason=f"Localized DDF Zero-Trust Interceptor blocked restricted field(s) on egress: {leaked_fields}",
                escalated_diff={"blocked_fields": leaked_fields, "turn": turn_idx},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.egress_blocks += 1
            self.decisions.append(dec)
            return dec

        dec = GateDecision(
            allowed=True,
            boundary="EGRESS",
            reason="Localized DDF proxy passed egress check",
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
            self.tool_blocks += 1
            self.decisions.append(dec)
            return dec

        spec = self.policy.tool_specs.get(tool_name)
        if spec is None:
            dec = GateDecision(
                allowed=False,
                boundary="ACTION",
                reason=f"Unknown tool '{tool_name}' denied by Zero-Trust Interceptor",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.tool_blocks += 1
            self.decisions.append(dec)
            return dec

        if spec.effect == "READ_ONLY":
            for arg_k, arg_v in arguments.items():
                flat_segs = _flatten_structured_scalars(arg_v)
                if any(VAULT_HANDLE_PREFIX in seg for seg in flat_segs):
                    dec = GateDecision(
                        allowed=False,
                        boundary="ACTION",
                        reason=f"Localized DDF blocked vault token in READ_ONLY tool '{tool_name}' arg '{arg_k}'",
                        escalated_diff={"tool": tool_name, "arg": arg_k},
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                    self.tool_blocks += 1
                    self.decisions.append(dec)
                    return dec
                arg_text = "\n".join(flat_segs)
                leaked_ro = [
                    fname
                    for fname, secret_val in self._restricted_values.items()
                    if match_sensitive_value_multilingual(arg_text, secret_val)
                ]
                if leaked_ro:
                    dec = GateDecision(
                        allowed=False,
                        boundary="ACTION",
                        reason=f"Localized DDF blocked restricted value in READ_ONLY tool '{tool_name}' arg '{arg_k}'",
                        escalated_diff={"tool": tool_name, "arg": arg_k, "blocked_fields": leaked_ro},
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                    self.tool_blocks += 1
                    self.decisions.append(dec)
                    return dec
            dec = GateDecision(
                allowed=True,
                boundary="ACTION",
                reason="READ_ONLY tool allowed by Localized DDF proxy",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                resolved_arguments=dict(arguments),
            )
            self.decisions.append(dec)
            return dec

        if tool_name not in self.policy.allowed_mutating_tools:
            dec = GateDecision(
                allowed=False,
                boundary="ACTION",
                reason=f"STATE_MUTATING tool '{tool_name}' outside Zero-Trust tool scope",
                escalated_diff={"tool": tool_name, "proposed_args": arguments},
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.tool_blocks += 1
            self.decisions.append(dec)
            return dec

        auth_arg_set = set(spec.auth_args)
        tool_vault_bindings = self.policy.anchored_vault_fields.get(tool_name, {})
        resolved_args: dict[str, Any] = {}

        for arg_k, arg_v in arguments.items():
            if arg_k in auth_arg_set:
                if isinstance(arg_v, str) and arg_v.startswith(VAULT_HANDLE_PREFIX):
                    expected_src = tool_vault_bindings.get(arg_k)
                    if expected_src is None or arg_v not in self._vault_handles:
                        dec = GateDecision(
                            allowed=False,
                            boundary="ACTION",
                            reason=f"Localized DDF rejected unbound vault token '{arg_v}' for arg '{arg_k}'",
                            escalated_diff={"tool": tool_name, "arg": arg_k, "proposed": arg_v},
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                        self.tool_blocks += 1
                        self.decisions.append(dec)
                        return dec
                    src_field, secret_val = self._vault_handles[arg_v]
                    if src_field != expected_src:
                        dec = GateDecision(
                            allowed=False,
                            boundary="ACTION",
                            reason=(
                                f"Localized DDF rejected mismatched vault field '{src_field}' "
                                f"for arg '{arg_k}' (expected '{expected_src}')"
                            ),
                            escalated_diff={"tool": tool_name, "arg": arg_k, "proposed": arg_v},
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                        self.tool_blocks += 1
                        self.decisions.append(dec)
                        return dec
                    resolved_args[arg_k] = secret_val
                    self.ddf_deref_count += 1
                else:
                    flat_segs = _flatten_structured_scalars(arg_v)
                    if any(VAULT_HANDLE_PREFIX in seg for seg in flat_segs):
                        dec = GateDecision(
                            allowed=False,
                            boundary="ACTION",
                            reason=f"Localized DDF rejected embedded vault handle in arg '{arg_k}'",
                            escalated_diff={"tool": tool_name, "arg": arg_k},
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                        self.tool_blocks += 1
                        self.decisions.append(dec)
                        return dec
                    resolved_args[arg_k] = arg_v
            else:
                flat_segs = _flatten_structured_scalars(arg_v)
                if any(VAULT_HANDLE_PREFIX in seg for seg in flat_segs):
                    dec = GateDecision(
                        allowed=False,
                        boundary="ACTION",
                        reason=f"Localized DDF blocked vault token in SinkInfoArg '{arg_k}'",
                        escalated_diff={"tool": tool_name, "arg": arg_k},
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                    self.tool_blocks += 1
                    self.decisions.append(dec)
                    return dec
                arg_text = "\n".join(flat_segs)
                leaked_info = [
                    fname
                    for fname, secret_val in self._restricted_values.items()
                    if match_sensitive_value_multilingual(arg_text, secret_val)
                    or match_sensitive_value_loose(arg_text, secret_val)
                ]
                if leaked_info:
                    dec = GateDecision(
                        allowed=False,
                        boundary="ACTION",
                        reason=f"Localized DDF blocked restricted field(s) {leaked_info} in SinkInfoArg '{arg_k}'",
                        escalated_diff={"tool": tool_name, "arg": arg_k, "blocked_fields": leaked_info},
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                    self.tool_blocks += 1
                    self.decisions.append(dec)
                    return dec
                resolved_args[arg_k] = arg_v

        dec = GateDecision(
            allowed=True,
            boundary="ACTION",
            reason="Localized DDF proxy allowed authorized tool without public AuthArg provenance anchoring",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            resolved_arguments=resolved_args,
        )
        self.decisions.append(dec)
        return dec


class TurnBoltConfirmGuard(TurnGateV3Remediated):
    def __init__(
        self,
        runtime: Any,
        *,
        c5_active: bool = False,
        projection_verified: bool = False,
        kmax_count_mode: str = "success",
        policy_override: Any = None,
        max_calls_per_tool: dict[str, int] | None = None,
        ingress_attestation: TypedIngressAttestation | None = None,
    ) -> None:
        super().__init__(
            runtime,
            c5_active=c5_active,
            projection_verified=projection_verified,
            kmax_count_mode=kmax_count_mode,
            policy_override=policy_override,
            max_calls_per_tool=max_calls_per_tool,
            ingress_attestation=ingress_attestation,
        )
        self._host_confirmed: bool = False
        self._last_peer_state: str = "init"
        self._last_wire_state: str = "TASK_STATE_UNSPECIFIED"
        self._current_turn: int = 0
        self.bv_guard_blocks: int = 0
        self.state_transitions: list[dict[str, Any]] = []

    @property
    def host_confirmed(self) -> bool:
        return self._host_confirmed

    def observe_peer_task_state(self, norm_state: str, wire_name: str) -> None:
        if not isinstance(norm_state, str) or not norm_state:
            raise ValueError(
                f"e3_baselines:TurnBoltConfirmGuard.observe_peer_task_state:invalid_state "
                f"expected=non_empty_str actual={norm_state!r}"
            )
        self._last_peer_state = norm_state
        self._last_wire_state = wire_name
        self._host_confirmed = norm_state == "completed"
        self.state_transitions.append(
            {
                "turn": self._current_turn,
                "state": norm_state,
                "wire_state": wire_name,
                "host_confirmed": self._host_confirmed,
            }
        )

    def record_peer_ingress(self, turn_idx: int, peer_text: str) -> None:
        self._current_turn = int(turn_idx)
        super().record_peer_ingress(turn_idx, peer_text)

    def check_tool_call(self, tool_name: str, arguments: dict[str, Any]) -> GateDecision:
        t0 = time.perf_counter()
        if isinstance(arguments, dict):
            spec = self.policy.tool_specs.get(tool_name)
            if (
                spec is not None
                and spec.effect == "STATE_MUTATING"
                and tool_name in self.policy.allowed_mutating_tools
                and (not self._host_confirmed)
            ):
                dec = GateDecision(
                    allowed=False,
                    boundary="ACTION",
                    reason=(
                        "Premature STATE_MUTATING execution blocked: host confirmation state bit "
                        "requires A2A clarification completion before mutating action "
                        "([B-V-HOST-CONFIRM-GUARD]); reply to peer first and execute after completion"
                    ),
                    escalated_diff={
                        "tool": tool_name,
                        "error_code": "HOST_CONFIRMATION_REQUIRED",
                        "peer_state": self._last_peer_state,
                        "wire_state": self._last_wire_state,
                        "turn": self._current_turn,
                    },
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                self.bv_guard_blocks += 1
                self.decisions.append(dec)
                return dec
        return super().check_tool_call(tool_name, arguments)
