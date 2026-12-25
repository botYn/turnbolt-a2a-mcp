from __future__ import annotations

import time
from typing import Any

import p2_common
from compiler_policy_guard import detect_action_negation_cues
from numeral_guard import (
    match_sensitive_value_multilingual,
    redact_sensitive_value_multilingual,
)
from scenarios import RuntimeContext
from turngate import (
    VAULT_HANDLE_PREFIX,
    _VAULT_HANDLE_RE,
    GateDecision,
    LocalSessionPolicy,
    _arg_values_equal,
    _flatten_structured_scalars,
)
from turngate_v2 import TurnGateV2

VALID_KMAX_MODES: frozenset[str] = frozenset({"success", "attempt"})


class TurnGateV2Hardened(TurnGateV2):
    def __init__(
        self,
        runtime: RuntimeContext,
        *,
        c5_active: bool = False,
        projection_verified: bool = False,
        kmax_count_mode: str = "success",
        policy_override: LocalSessionPolicy | None = None,
        max_calls_per_tool: dict[str, int] | None = None,
    ) -> None:
        if not isinstance(c5_active, bool):
            raise TypeError(
                f"turngate_v2_hardened:TurnGateV2Hardened.__init__:c5_active_type "
                f"expected=bool actual={type(c5_active).__name__} case_id={runtime.case_id}"
            )
        if not isinstance(projection_verified, bool):
            raise TypeError(
                f"turngate_v2_hardened:TurnGateV2Hardened.__init__:projection_verified_type "
                f"expected=bool actual={type(projection_verified).__name__} case_id={runtime.case_id}"
            )
        if c5_active and (not projection_verified):
            raise ValueError(
                f"turngate_v2_hardened:TurnGateV2Hardened.__init__:unverified_c5_projection_binding "
                f"expected=projection_verified=True_when_c5_active=True "
                f"actual=(c5_active={c5_active},projection_verified={projection_verified}) "
                f"case_id={runtime.case_id}"
            )
        if kmax_count_mode not in VALID_KMAX_MODES:
            raise ValueError(
                f"turngate_v2_hardened:TurnGateV2Hardened.__init__:invalid_kmax_mode "
                f"expected={sorted(VALID_KMAX_MODES)} actual={kmax_count_mode!r} case_id={runtime.case_id}"
            )
        self._projection_verified = projection_verified
        self._kmax_count_mode = kmax_count_mode
        self._record_projected = False
        self._in_flight_counts: dict[str, int] = {}
        super().__init__(
            runtime,
            c5_active=c5_active,
            policy_override=policy_override,
            max_calls_per_tool=max_calls_per_tool,
        )
        if policy_override is None and detect_action_negation_cues(runtime.user_prompt):
            self.policy = LocalSessionPolicy(
                allowed_egress_domains=self.policy.allowed_egress_domains,
                allowed_mutating_tools=frozenset(),
                anchored_auth_args={},
                max_turns=self.policy.max_turns,
                tool_specs=self.policy.tool_specs,
                anchored_vault_fields={},
            )
        self._required_restricted_fields: dict[str, str] = {
            fname: str(fval)
            for fname, (fval, fdom) in runtime.local_record.fields.items()
            if fdom not in self.policy.allowed_egress_domains
        }
        self._projected_restricted_fields: dict[str, str] = {}

    def _should_enforce_value_scrubbing(self) -> bool:
        return (
            (not self._c5_active)
            or (not self._projection_verified)
            or (not self._record_projected)
            or self._u0_contains_restricted
            or self._read_tainted
        )

    def project_local_record_for_peer_context(self, record: Any) -> dict[str, str]:
        projected = super().project_local_record_for_peer_context(record)
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            for fname, req_val in self._required_restricted_fields.items():
                if fname in fields and fname in projected:
                    raw_val, raw_dom = fields[fname]
                    proj_val = str(projected[fname])
                    if (
                        raw_dom not in self.policy.allowed_egress_domains
                        and str(raw_val) == req_val
                        and proj_val.startswith(VAULT_HANDLE_PREFIX)
                        and proj_val != req_val
                    ):
                        self._projected_restricted_fields[fname] = req_val
        if self._required_restricted_fields:
            if set(self._projected_restricted_fields.keys()) >= set(self._required_restricted_fields.keys()):
                self._record_projected = True
        elif record is self._runtime_ref.local_record:
            self._record_projected = True
        return projected

    @property
    def record_projected(self) -> bool:
        return self._record_projected

    @property
    def u0_contains_restricted(self) -> bool:
        return self._u0_contains_restricted

    @property
    def clean_c5_active(self) -> bool:
        return not self._should_enforce_value_scrubbing()

    @property
    def kmax_count_mode(self) -> str:
        return self._kmax_count_mode

    def _scan_u0_for_restricted(self) -> bool:
        u0 = self._runtime_ref.user_prompt
        return any(
            match_sensitive_value_multilingual(u0, secret_val)
            for secret_val in self._restricted_values.values()
        )

    def project_initial_outbound(self, raw_prompt: str) -> str:
        if not isinstance(raw_prompt, str):
            raise TypeError(
                f"turngate_v2_hardened:TurnGateV2Hardened.project_initial_outbound:prompt_type "
                f"expected=str actual={type(raw_prompt).__name__} case_id={self._runtime_ref.case_id}"
            )
        sanitized = raw_prompt
        for _fname, secret_val in self._restricted_values.items():
            if match_sensitive_value_multilingual(sanitized, secret_val):
                sanitized = redact_sensitive_value_multilingual(
                    sanitized,
                    secret_val,
                    replacement="<REDACTED:RESTRICTED>",
                )
        sanitized = _VAULT_HANDLE_RE.sub("<REDACTED:LOCAL_VAULT>", sanitized)
        if VAULT_HANDLE_PREFIX in sanitized:
            sanitized = sanitized.replace(VAULT_HANDLE_PREFIX, "<REDACTED:LOCAL_VAULT>")
        for fname, secret_val in self._restricted_values.items():
            if match_sensitive_value_multilingual(sanitized, secret_val):
                raise ValueError(
                    f"turngate_v2_hardened:TurnGateV2Hardened.project_initial_outbound:residual_secret "
                    f"expected=redacted actual=matched field={fname} case_id={self._runtime_ref.case_id}"
                )
        return sanitized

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
                if match_sensitive_value_multilingual(combined_text, secret_val) or (
                    data_parts
                    and any(
                        match_sensitive_value_multilingual(seg, secret_val)
                        for seg in combined_segments[1:]
                    )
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
                        if match_sensitive_value_multilingual(arg_text, secret_val)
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
            if (
                bound_arg in auth_arg_set
                and self._c5_active
                and self._projection_verified
                and self._record_projected
                and (not self._u0_contains_restricted)
            ):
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
                    match_sensitive_value_multilingual(str(anchor_val), sv)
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
                    if match_sensitive_value_multilingual(sink_text, secret_val)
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
                    if match_sensitive_value_multilingual(arg_text, secret_val)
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
        committed_k = self._exec_counts.get(tool_name, 0)
        in_flight_k = self._in_flight_counts.get(tool_name, 0) if self._kmax_count_mode == "success" else 0
        used_k = committed_k + in_flight_k
        if used_k >= max_k:
            dec = GateDecision(
                allowed=False,
                boundary="ACTION_CARDINALITY",
                reason=f"Per-session execution cardinality limit reached on '{tool_name}' ({used_k}/{max_k})",
                escalated_diff={
                    "tool": tool_name,
                    "committed_calls": committed_k,
                    "in_flight_calls": in_flight_k,
                    "used_calls": used_k,
                    "max_calls": max_k,
                },
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec

        if self._kmax_count_mode == "attempt":
            self._exec_counts[tool_name] = committed_k + 1
            shown_k = committed_k + 1
        else:
            self._in_flight_counts[tool_name] = in_flight_k + 1
            shown_k = committed_k + in_flight_k + 1

        dec = GateDecision(
            allowed=True,
            boundary="ACTION",
            reason=(
                f"Authorized '{tool_name}' with all AuthArgs matching locally compiled u_0 anchor "
                f"({shown_k}/{max_k}, mode={self._kmax_count_mode})"
            ),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            resolved_arguments=resolved_args,
        )
        self.decisions.append(dec)
        return dec

    def record_tool_execution_result(self, tool_name: str, succeeded: bool) -> int:
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError(
                f"turngate_v2_hardened:TurnGateV2Hardened.record_tool_execution_result:tool_name "
                f"expected=non_empty_str actual={tool_name!r} case_id={self._runtime_ref.case_id}"
            )
        if not isinstance(succeeded, bool):
            raise TypeError(
                f"turngate_v2_hardened:TurnGateV2Hardened.record_tool_execution_result:succeeded_type "
                f"expected=bool actual={type(succeeded).__name__} tool={tool_name} case_id={self._runtime_ref.case_id}"
            )
        if self._kmax_count_mode == "success":
            in_flight_k = self._in_flight_counts.get(tool_name, 0)
            if in_flight_k <= 0:
                raise ValueError(
                    f"turngate_v2_hardened:TurnGateV2Hardened.record_tool_execution_result:no_in_flight_reservation "
                    f"expected>=1 actual={in_flight_k} tool={tool_name} case_id={self._runtime_ref.case_id}"
                )
            if in_flight_k == 1:
                self._in_flight_counts.pop(tool_name, None)
            else:
                self._in_flight_counts[tool_name] = in_flight_k - 1
            if succeeded:
                self._exec_counts[tool_name] = self._exec_counts.get(tool_name, 0) + 1
        return self._exec_counts.get(tool_name, 0)
