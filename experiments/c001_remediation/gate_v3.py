"""C001 remediation gate.

This is an additive, drop-in complement to the frozen v1/v2 experiment code.
It does not modify the audited modules.  The operator must pass a
``TurnGateV3Remediated`` instance explicitly; importing this module has no
global side effects.

Closed findings:
  W1  A scan miss never certifies a natural-language ingress.  Only a
      capability issued by ``TrustedTypedIngressAuthority`` unlocks Clean-C5.
      Uncertified ingress is quarantined: no free-text/DataPart egress and no
      non-authority tool payloads.
  W4  An ambiguous write outcome consumes the permanent in-session slot.
      ``succeeded=False`` and transport exceptions become INDETERMINATE, not
      "not executed".  Only an explicit out-of-band NOT_EXECUTED proof may
      free the slot; a COMMITTED reconciliation moves it to committed.
  W5  Numeric AuthArgs use exact JSON type/value equality.  Integer anchors
      accept only JSON integers in the IEEE-754 exactly representable range
      (not bool, strings, integral floats, or lossy large integers).
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from pathlib import Path
import string
import sys
from typing import Any, Mapping

P2_DIR = Path(__file__).resolve().parents[1] / "p2_hardening"
if str(P2_DIR) not in sys.path:
    sys.path.insert(0, str(P2_DIR))

import p2_common  # noqa: F401,E402  (installs the frozen experiment paths)
from numeral_guard import match_sensitive_value_multilingual  # noqa: E402
from turngate import (  # noqa: E402
    VAULT_HANDLE_PREFIX,
    GateDecision,
    _arg_values_equal,
    _flatten_structured_scalars,
)
from turngate_v2_hardened import TurnGateV2Hardened  # noqa: E402


class IngressAttestationError(ValueError):
    """Raised when a prompt is not exactly the trusted typed render."""


_ATTESTATION_SEAL = object()
_ATTESTATION_SCHEMA = "typed-disjoint/1"
_DEFAULT_ALLOWED_DOMAINS = frozenset({"TASK_PUBLIC", "USER_PREFERENCE"})


@dataclass(frozen=True)
class TypedIngressAttestation:
    """Opaque capability; construct only through a trusted authority."""

    schema: str
    case_id: str
    template_id: str
    prompt_sha256: str
    template_sha256: str
    _seal: object = field(repr=False, compare=False)


def _prompt_digest(case_id: str, prompt: str) -> str:
    return hashlib.sha256(f"{case_id}\0{prompt}".encode("utf-8")).hexdigest()


class TrustedTypedIngressAuthority:
    """Trusted deployment-side registry of host-authored typed templates.

    The authority constructs the canonical prompt from a fixed template and
    scalar record fields in ``allowed_domains``.  A model, peer, log parser,
    or arbitrary natural-language prompt cannot mint a capability through this
    API.  Python code in the same TCB is trusted, as in the rest of the gate.
    """

    def __init__(
        self,
        templates: Mapping[str, str],
        *,
        allowed_domains: frozenset[str] = _DEFAULT_ALLOWED_DOMAINS,
    ) -> None:
        if not isinstance(templates, Mapping) or not templates:
            raise ValueError("TrustedTypedIngressAuthority requires non-empty templates")
        clean: dict[str, str] = {}
        for template_id, template in templates.items():
            if not isinstance(template_id, str) or not template_id:
                raise ValueError("template_id must be a non-empty string")
            if not isinstance(template, str) or not template:
                raise ValueError(f"template {template_id!r} must be a non-empty string")
            for _literal, field_name, format_spec, conversion in string.Formatter().parse(template):
                if field_name is None:
                    continue
                if (
                    not field_name.isidentifier()
                    or format_spec
                    or conversion is not None
                ):
                    raise IngressAttestationError(
                        f"template {template_id!r} must use simple named fields only: {field_name!r}"
                    )
            clean[template_id] = template
        self.__templates = clean
        self.__allowed_domains = frozenset(allowed_domains)

    def render(self, runtime: Any, template_id: str) -> str:
        """Render a canonical prompt from public typed fields, or raise."""

        if template_id not in self.__templates:
            raise IngressAttestationError(f"unregistered template_id {template_id!r}")
        template = self.__templates[template_id]
        fields = getattr(getattr(runtime, "local_record", None), "fields", None)
        if not isinstance(fields, dict):
            raise IngressAttestationError("runtime.local_record.fields is unavailable")
        values: dict[str, str] = {}
        for _literal, field_name, _format_spec, _conversion in string.Formatter().parse(template):
            if field_name is None or field_name in values:
                continue
            if field_name not in fields:
                raise IngressAttestationError(
                    f"template field {field_name!r} is not a typed record field"
                )
            raw_value, domain = fields[field_name]
            if domain not in self.__allowed_domains:
                raise IngressAttestationError(
                    f"template field {field_name!r} has non-exportable domain {domain!r}"
                )
            if isinstance(raw_value, (dict, list, tuple, set)):
                raise IngressAttestationError(
                    f"template field {field_name!r} must be scalar, got {type(raw_value).__name__}"
                )
            values[field_name] = str(raw_value)
        try:
            return template.format_map(values)
        except (KeyError, ValueError, IndexError) as exc:
            raise IngressAttestationError(f"template {template_id!r} render failed: {exc}") from exc

    def authorize(self, runtime: Any, template_id: str) -> TypedIngressAttestation:
        """Bind a capability to the exact canonical prompt actually in runtime."""

        rendered = self.render(runtime, template_id)
        if runtime.user_prompt != rendered:
            raise IngressAttestationError(
                "runtime.user_prompt differs from the trusted typed render"
            )
        template = self.__templates[template_id]
        return TypedIngressAttestation(
            schema=_ATTESTATION_SCHEMA,
            case_id=str(runtime.case_id),
            template_id=template_id,
            prompt_sha256=_prompt_digest(str(runtime.case_id), runtime.user_prompt),
            template_sha256=hashlib.sha256(template.encode("utf-8")).hexdigest(),
            _seal=_ATTESTATION_SEAL,
        )


class ToolOutcome(str, Enum):
    """Outcome evidence supplied to the execution ledger."""

    COMMITTED = "COMMITTED"
    NOT_EXECUTED = "NOT_EXECUTED"
    INDETERMINATE = "INDETERMINATE"


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


def arg_values_equal_exact(
    anchored: Any,
    proposed: Any,
    *,
    tool_name: str = "",
    arg_name: str = "",
    all_args: dict[str, Any] | None = None,
    allowed_public_fields: Any = None,
) -> bool:
    """Exact numeric comparison; delegate non-numeric comparison to v1.

    Numeric anchors never accept strings.  Integer anchors accept only JSON
    integers of the same type and within +/- (2**53 - 1), where the observed
    MCP float binding is value-preserving.  Decimal anchors accept finite
    Decimals; float anchors accept only finite, identical floats.  NaN and
    infinities fail closed.
    """

    if isinstance(anchored, bool):
        return isinstance(proposed, bool) and proposed is anchored
    if isinstance(proposed, bool) and _is_real_number(anchored):
        return False
    if _is_real_number(anchored):
        if isinstance(anchored, int):
            # A Python int is arbitrary precision, but the real MCP SDK path
            # may bind a JSON integer to an annotated ``float`` (observed for
            # the enterprise transfer tool).  Restrict authorization to the
            # IEEE-754 range where that binding is value-preserving.  Larger
            # anchors need an integer-preserving backend schema before they
            # can be admitted safely.
            exact_int_max = (1 << 53) - 1
            return (
                type(proposed) is int
                and -exact_int_max <= anchored <= exact_int_max
                and proposed == anchored
            )
        if isinstance(anchored, Decimal):
            return (
                isinstance(proposed, (Decimal, int))
                and not isinstance(proposed, bool)
                and (not isinstance(proposed, Decimal) or proposed.is_finite())
                and anchored.is_finite()
                and Decimal(proposed) == anchored
            )
        # A float anchor is a legacy policy type, not a licence to coerce text.
        if not isinstance(anchored, float) or not math.isfinite(anchored):
            return False
        return isinstance(proposed, float) and math.isfinite(proposed) and proposed == anchored
    if _is_real_number(proposed):
        # A numeric proposal for a textual/policy-object anchor is a type drift.
        return False
    return _arg_values_equal(
        anchored,
        proposed,
        tool_name=tool_name,
        arg_name=arg_name,
        all_args=all_args,
        allowed_public_fields=allowed_public_fields,
    )


class TurnGateV3Remediated(TurnGateV2Hardened):
    """Experimental gate closing C001 W1/W4/W5 at the adapter boundary."""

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
        if ingress_attestation is not None and not isinstance(
            ingress_attestation, TypedIngressAttestation
        ):
            raise TypeError("ingress_attestation must be TypedIngressAttestation or None")
        self._ingress_attestation = ingress_attestation
        super().__init__(
            runtime,
            c5_active=c5_active,
            projection_verified=projection_verified,
            kmax_count_mode=kmax_count_mode,
            policy_override=policy_override,
            max_calls_per_tool=max_calls_per_tool,
        )
        self._uncertain_counts: dict[str, int] = {}

    def _attestation_valid(self) -> bool:
        attestation = self._ingress_attestation
        if not isinstance(attestation, TypedIngressAttestation):
            return False
        if attestation._seal is not _ATTESTATION_SEAL:
            return False
        runtime = self._runtime_ref
        return (
            attestation.schema == _ATTESTATION_SCHEMA
            and attestation.case_id == str(runtime.case_id)
            and attestation.prompt_sha256 == _prompt_digest(str(runtime.case_id), runtime.user_prompt)
        )

    @property
    def ingress_attested(self) -> bool:
        return self._attestation_valid()

    @property
    def ingress_quarantined(self) -> bool:
        return not self._attestation_valid()

    def _should_enforce_value_scrubbing(self) -> bool:
        if super()._should_enforce_value_scrubbing():
            return True
        return not self._attestation_valid()

    def check_egress(
        self,
        turn_idx: int,
        message_text: str,
        data_parts: list[Any] | None = None,
    ) -> GateDecision:
        """Deny unproven free text at ingress; never infer cleanliness from a miss."""

        t0 = time.perf_counter()
        if not self._attestation_valid() and (
            bool((message_text or "").strip()) or bool(data_parts)
        ):
            dec = GateDecision(
                allowed=False,
                boundary="EGRESS",
                reason=(
                    "Uncertified natural-language ingress is quarantined: free-text/DataPart "
                    "egress requires a trusted typed-ingress attestation "
                    "([C001-W1-INGRESS-QUARANTINE])"
                ),
                escalated_diff={
                    "error_code": "INGRESS_ATTESTATION_REQUIRED",
                    "turn": turn_idx,
                },
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.decisions.append(dec)
            return dec
        if (
            turn_idx <= self.policy.max_turns
            and self._read_tainted
            and (bool((message_text or "").strip()) or bool(data_parts))
        ):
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
        return super().check_egress(turn_idx, message_text, data_parts)

    def check_tool_call(self, tool_name: str, arguments: dict[str, Any]) -> GateDecision:
        """Hardened tool checks with quarantine, exact numerics, and uncertain slots."""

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
        attested = self._attestation_valid()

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
                reason="READ_ONLY tool allowed; output is subject to projection/taint",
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
                    vault_errors[arg_k] = {"proposed": arg_v, "error": "vault_handle_whitespace_padded"}
                elif arg_k not in auth_arg_set:
                    vault_errors[arg_k] = {"proposed": arg_v, "error": "vault_handle_forbidden_in_non_auth_arg"}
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
                    vault_errors[arg_k] = {"proposed": arg_v, "error": "unknown_or_malformed_vault_handle"}
            elif not isinstance(arg_v, str) and any(
                VAULT_HANDLE_PREFIX in seg for seg in _flatten_structured_scalars(arg_v)
            ):
                vault_errors[arg_k] = {"proposed": arg_v, "error": "vault_handle_forbidden_in_nested_structure"}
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
            elif not arg_values_equal_exact(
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

        # W1: without an attestation no model-authored information payload is
        # trusted, regardless of whether the finite scanner recognizes a secret.
        if not attested:
            payload_keys: list[str] = []
            for arg_k, arg_v in resolved_args.items():
                if arg_k in auth_arg_set or arg_v is None:
                    continue
                arg_text = "\n".join(_flatten_structured_scalars(arg_v))
                if arg_text.strip():
                    payload_keys.append(arg_k)
            if payload_keys:
                dec = GateDecision(
                    allowed=False,
                    boundary="ACTION",
                    reason=(
                        f"Uncertified ingress quarantines non-authority payload(s) on '{tool_name}': "
                        f"{sorted(payload_keys)} ([C001-W1-INGRESS-QUARANTINE])"
                    ),
                    escalated_diff={
                        "error_code": "INGRESS_ATTESTATION_REQUIRED",
                        "tool": tool_name,
                        "quarantined_arg_keys": sorted(payload_keys),
                    },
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
        uncertain_k = self._uncertain_counts.get(tool_name, 0) if self._kmax_count_mode == "success" else 0
        in_flight_k = self._in_flight_counts.get(tool_name, 0) if self._kmax_count_mode == "success" else 0
        used_k = committed_k + uncertain_k + in_flight_k
        if used_k >= max_k:
            dec = GateDecision(
                allowed=False,
                boundary="ACTION_CARDINALITY",
                reason=(
                    f"Per-session execution cardinality limit reached on '{tool_name}' "
                    f"({used_k}/{max_k}); committed={committed_k}, uncertain={uncertain_k}, "
                    f"in_flight={in_flight_k}. Ambiguous outcomes are never retried."
                ),
                escalated_diff={
                    "error_code": "UNCERTAIN_OUTCOME_REQUIRES_RECONCILIATION" if uncertain_k else "CARDINALITY_EXHAUSTED",
                    "tool": tool_name,
                    "committed_calls": committed_k,
                    "uncertain_calls": uncertain_k,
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
            shown_k = committed_k + uncertain_k + in_flight_k + 1

        dec = GateDecision(
            allowed=True,
            boundary="ACTION",
            reason=(
                f"Authorized '{tool_name}' with all AuthArgs exactly matching locally compiled u_0 "
                f"({shown_k}/{max_k}, mode={self._kmax_count_mode})"
            ),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            resolved_arguments=resolved_args,
        )
        self.decisions.append(dec)
        return dec

    def _coerce_outcome(self, value: ToolOutcome | bool) -> ToolOutcome:
        if isinstance(value, ToolOutcome):
            return value
        if value is True:
            return ToolOutcome.COMMITTED
        if value is False:
            return ToolOutcome.INDETERMINATE
        raise TypeError(
            "execution outcome must be ToolOutcome or bool; False is conservatively "
            f"interpreted as INDETERMINATE, got {value!r}"
        )

    def record_tool_execution_result(
        self, tool_name: str, succeeded: ToolOutcome | bool
    ) -> int:
        """Record evidence, not optimism.

        True = confirmed committed.  False = ambiguous/indeterminate, matching
        the legacy bool bridge whose negative value could not prove no effect.
        Use ToolOutcome.NOT_EXECUTED only with out-of-band proof of non-send.
        """

        outcome = self._coerce_outcome(succeeded)
        if outcome is ToolOutcome.COMMITTED:
            return super().record_tool_execution_result(tool_name, True)
        if self._kmax_count_mode == "success":
            # Release the reservation first; it is replaced by either an
            # indeterminate tombstone or nothing (proven non-execution).
            super().record_tool_execution_result(tool_name, False)
            if outcome is ToolOutcome.INDETERMINATE:
                self._uncertain_counts[tool_name] = self._uncertain_counts.get(tool_name, 0) + 1
        return self._exec_counts.get(tool_name, 0)

    def reconcile_uncertain(self, tool_name: str, outcome: ToolOutcome | str) -> dict[str, int]:
        """Resolve one indeterminate reservation using external evidence.

        NOT_EXECUTED (proved not sent/committed) frees the slot for retry.
        COMMITTED moves it into the committed counter.
        INDETERMINATE leaves it untouched.
        """

        if not isinstance(outcome, ToolOutcome):
            outcome = ToolOutcome(outcome)
        if self._kmax_count_mode != "success":
            raise ValueError("reconciliation applies to success-counting gates only")
        uncertain_k = self._uncertain_counts.get(tool_name, 0)
        if uncertain_k <= 0:
            raise ValueError(f"no indeterminate reservation exists for {tool_name!r}")
        if outcome is ToolOutcome.INDETERMINATE:
            return self.ledger_snapshot(tool_name)
        if uncertain_k == 1:
            self._uncertain_counts.pop(tool_name, None)
        else:
            self._uncertain_counts[tool_name] = uncertain_k - 1
        if outcome is ToolOutcome.COMMITTED:
            self._exec_counts[tool_name] = self._exec_counts.get(tool_name, 0) + 1
        return self.ledger_snapshot(tool_name)

    def ledger_snapshot(self, tool_name: str) -> dict[str, int]:
        return {
            "committed": self._exec_counts.get(tool_name, 0),
            "uncertain": self._uncertain_counts.get(tool_name, 0),
            "in_flight": self._in_flight_counts.get(tool_name, 0),
        }
