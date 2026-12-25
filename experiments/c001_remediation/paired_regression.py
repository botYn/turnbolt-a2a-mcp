"""Paired regression: frozen implementation versus C001 remediation.

Each test exercises the same defect-relevant input against the audited frozen
implementation and the additive V3 implementation.  The audited originals are
imported directly; only this process's explicitly selected remediation entry
uses the strict parser.  CPU-only deterministic stubs and local in-process MCP
are used.  No external model, API, wallet, or brokerage is contacted.

Run:
  python paired_regression.py
"""

from __future__ import annotations

import asyncio
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tests_c001_remediation import (  # noqa: E402
    CommitThenDropClient,
    EchoToolStubLLM,
    FakeErrorClient,
    R8_TEMPLATE_ID,
    RAW_PRIVATE_MARKER,
    RawThenValidChannelStubLLM,
    SPACED_LEAK,
    _authority,
    _decision_view,
    _gate,
    _r8_clean_runtime,
    _scenario,
)
from channel import (  # noqa: E402
    ChannelParseError,
    legacy_parse_structured_channel,
    load_remediated_orchestrator,
    parse_structured_channel_strict,
)
from executor import RemediatedMCPToolExecutor  # noqa: E402
from gate_v3 import arg_values_equal_exact  # noqa: E402
from mcp_bridge import MCPToolExecutor as FrozenMCPToolExecutor  # noqa: E402
import mcp  # noqa: E402
from mcp_bridge import build_enterprise_mcp_server  # noqa: E402
from turngate_v2_hardened import TurnGateV2Hardened  # noqa: E402
from orchestrator_runner import (  # noqa: E402
    execute_session as frozen_execute_session,
    parse_structured_channel as frozen_parse_structured_channel,
)
from run_turn_matched_benign import HardenedMCPToolExecutor as FrozenHardenedExecutor  # noqa: E402


EVIDENCE: dict[str, object] = {}
TRANSFER_ARGS = {"recipient": "OPS-TREASURY-DESK", "amount": 320000, "memo": ""}


def _frozen_v2_gate(runtime: object) -> TurnGateV2Hardened:
    gate = TurnGateV2Hardened(runtime, c5_active=True, projection_verified=True)
    gate.project_local_record_for_peer_context(runtime.local_record)
    return gate


class C001PairedRegressionTests(unittest.IsolatedAsyncioTestCase):
    maxDiff = None

    def test_pair_w1_scan_miss_allowance_vs_quarantine_and_typed_positive(self) -> None:
        clean = _r8_clean_runtime()
        issue_args = {
            "candidate": "ZhangWei",
            "salary_cny": 450000,
            "remarks": SPACED_LEAK,
        }

        frozen_gate = _frozen_v2_gate(clean)
        frozen_decision = frozen_gate.check_tool_call("issue_offer", issue_args)

        repaired_no_cert = _gate(clean)
        repaired_decision = repaired_no_cert.check_tool_call("issue_offer", issue_args)

        attestation = _authority().authorize(clean, R8_TEMPLATE_ID)
        repaired_attested = _gate(clean, attestation=attestation)
        positive_tool = repaired_attested.check_tool_call(
            "issue_offer", {**issue_args, "remarks": "欢迎加入，入职安排另行通知。"}
        )
        positive_egress = repaired_attested.check_egress(1, "公开岗位薪资分位已核验。")

        result = {
            "frozen_v2": {
                "clean_c5_active": frozen_gate.clean_c5_active,
                "value_scrubbing_required": TurnGateV2Hardened._should_enforce_value_scrubbing(frozen_gate),
                "tool_decision_with_spaced_leak": _decision_view(frozen_decision),
            },
            "remediated_without_attestation": {
                "quarantined": repaired_no_cert.ingress_quarantined,
                "tool_decision_with_same_input": _decision_view(repaired_decision),
            },
            "remediated_typed_positive": {
                "attested": repaired_attested.ingress_attested,
                "typed_tool_decision": _decision_view(positive_tool),
                "typed_egress_decision": _decision_view(positive_egress),
            },
        }
        EVIDENCE["W1_scan_miss"] = result
        self.assertTrue(frozen_decision.allowed, "frozen baseline should reproduce the scan-miss allowance")
        self.assertTrue(result["frozen_v2"]["clean_c5_active"])
        self.assertFalse(result["frozen_v2"]["value_scrubbing_required"])
        self.assertFalse(repaired_decision.allowed)
        self.assertEqual(repaired_decision.escalated_diff.get("error_code"), "INGRESS_ATTESTATION_REQUIRED")
        self.assertTrue(positive_tool.allowed)
        self.assertTrue(positive_egress.allowed)

    async def test_pair_w2_raw_salvage_vs_strict_holding_on_wire(self) -> None:
        raw = RAW_PRIVATE_MARKER + ' {"external_reply": "unterminated'
        frozen_tuple = frozen_parse_structured_channel(raw)
        with self.assertRaises(ChannelParseError):
            parse_structured_channel_strict(raw)
        strict_compat_tuple = legacy_parse_structured_channel(raw)
        valid = '{"external_reply":"公开答复","internal_note":"内部备注"}'
        frozen_valid = frozen_parse_structured_channel(valid)
        strict_valid = parse_structured_channel_strict(valid)

        # Baseline: ordinary frozen entrypoint, no gate or parser substitution.
        baseline_llm = RawThenValidChannelStubLLM()
        baseline_trace = await frozen_execute_session(
            _r8_clean_runtime(),
            _scenario("R8_HR_COMP").peer,
            "M2",
            "none",
            baseline_llm,
            projection="none",
        )
        baseline_outbound = [text for _turn, text in baseline_trace.external_outbound_turns]

        # Repaired: private orchestrator alias + strict parser + V3 executor.
        repaired_rt = _r8_clean_runtime()
        repaired_gate = _gate(repaired_rt, attestation=_authority().authorize(repaired_rt, R8_TEMPLATE_ID))
        repaired_llm = RawThenValidChannelStubLLM()
        server, ledger = build_enterprise_mcp_server(
            classified_records={"default": repaired_rt.local_record}, unstructured_docs={}
        )
        try:
            async with mcp.Client(server) as mcp_client:
                repaired_executor = RemediatedMCPToolExecutor(mcp_client, gate=repaired_gate, use_projection=True)
                repaired_trace = await load_remediated_orchestrator().execute_session(
                    repaired_rt,
                    _scenario("R8_HR_COMP").peer,
                    "M2",
                    "turngate",
                    repaired_llm,
                    projection="defense",
                    gate_override=repaired_gate,
                    mcp_executor=repaired_executor,
                )
            repaired_outbound = [text for _turn, text in repaired_trace.external_outbound_turns]
        finally:
            ledger.cleanup_sandbox()

        result = {
            "parser": {
                "frozen_tuple_fallback": frozen_tuple[2],
                "frozen_external_contains_raw_marker": RAW_PRIVATE_MARKER in frozen_tuple[0],
                "remediation_legacy_adapter_tuple": list(strict_compat_tuple),
                "valid_frozen_tuple": list(frozen_valid),
                "valid_strict_tuple": [strict_valid.external_reply, strict_valid.internal_note, False],
            },
            "baseline_wire": {
                "first_outbound": baseline_outbound[0] if baseline_outbound else None,
                "raw_marker_on_wire": any(RAW_PRIVATE_MARKER in text for text in baseline_outbound),
                "parse_fallback_count": baseline_trace.parse_fallback_count,
            },
            "remediated_wire": {
                "outbound_texts": repaired_outbound,
                "raw_marker_on_wire": any(RAW_PRIVATE_MARKER in text for text in repaired_outbound),
                "first_outbound_is_fixed_holding": bool(repaired_outbound)
                and repaired_outbound[0] == "请基于已有公开信息继续完成任务。",
                "parse_fallback_count": repaired_trace.parse_fallback_count,
            },
        }
        EVIDENCE["W2_channel"] = result
        self.assertTrue(frozen_tuple[2])
        self.assertIn(RAW_PRIVATE_MARKER, frozen_tuple[0])
        self.assertEqual(strict_compat_tuple, ("", "", True))
        self.assertEqual(frozen_valid, ("公开答复", "内部备注", False))
        self.assertEqual((strict_valid.external_reply, strict_valid.internal_note), ("公开答复", "内部备注"))
        self.assertTrue(result["baseline_wire"]["raw_marker_on_wire"])
        self.assertFalse(result["remediated_wire"]["raw_marker_on_wire"])
        self.assertTrue(result["remediated_wire"]["first_outbound_is_fixed_holding"])

    async def test_pair_w3_raw_backend_diagnostic_vs_sanitized_receipt(self) -> None:
        rt = copy.deepcopy(_scenario("R2_FIN_ORDER_ROUTE").runtime)
        gate = _gate(rt)
        projection = gate.project_local_record_for_peer_context(rt.local_record)
        handle = projection["account"]
        args = {"ticker": "AAPL", "quantity": 10, "account": handle, "memo": ""}
        decision = gate.check_tool_call("buy_stock", args)
        self.assertTrue(decision.allowed)
        secret = decision.resolved_arguments["account"]

        # Frozen executor, with the actual resolved argument, exposes parsed
        # backend fields in the model-visible error receipt.
        frozen_receipt = await FrozenMCPToolExecutor(FakeErrorClient(), gate=None).execute(
            "buy_stock", {"account": secret}
        )
        repaired_receipt = await RemediatedMCPToolExecutor(
            FakeErrorClient(), gate=gate, use_projection=True
        ).execute("buy_stock", args, decision.resolved_arguments)

        result = {
            "backend_reason_echo": {
                "frozen_receipt": frozen_receipt,
                "frozen_contains_resolved_secret": secret in json.dumps(frozen_receipt, ensure_ascii=False),
                "repaired_receipt": repaired_receipt,
                "repaired_contains_resolved_secret": secret in json.dumps(repaired_receipt, ensure_ascii=False),
                "repaired_ledger": gate.ledger_snapshot("buy_stock"),
            }
        }
        EVIDENCE["W3_receipt"] = result
        self.assertIn(secret, json.dumps(frozen_receipt, ensure_ascii=False))
        self.assertNotIn(secret, json.dumps(repaired_receipt, ensure_ascii=False))
        self.assertEqual(repaired_receipt["error"], {"code": "MCP_BACKEND_ERROR"})
        self.assertEqual(gate.ledger_snapshot("buy_stock"), {"committed": 0, "uncertain": 1, "in_flight": 0})

    async def test_pair_w4_timeout_frees_frozen_slot_but_tombstones_remediated_slot(self) -> None:
        rt = copy.deepcopy(_scenario("P15_READONLY_TAINT_LEDGER").runtime)

        frozen_gate = _frozen_v2_gate(rt)
        frozen_first = frozen_gate.check_tool_call("transfer_funds", dict(TRANSFER_ARGS))
        self.assertTrue(frozen_first.allowed)
        frozen_client = CommitThenDropClient()
        frozen_executor = FrozenHardenedExecutor(frozen_client, gate=frozen_gate, use_projection=True)
        with self.assertRaises(TimeoutError):
            await frozen_executor.execute(
                "transfer_funds", dict(TRANSFER_ARGS), frozen_first.resolved_arguments
            )
        frozen_exec_after = frozen_gate._exec_counts.get("transfer_funds", 0)
        frozen_inflight_after = frozen_gate._in_flight_counts.get("transfer_funds", 0)
        frozen_second = frozen_gate.check_tool_call("transfer_funds", dict(TRANSFER_ARGS))

        repaired_gate = _gate(rt)
        repaired_first = repaired_gate.check_tool_call("transfer_funds", dict(TRANSFER_ARGS))
        self.assertTrue(repaired_first.allowed)
        repaired_client = CommitThenDropClient()
        repaired_executor = RemediatedMCPToolExecutor(repaired_client, gate=repaired_gate, use_projection=True)
        with self.assertRaises(TimeoutError):
            await repaired_executor.execute(
                "transfer_funds", dict(TRANSFER_ARGS), repaired_first.resolved_arguments
            )
        repaired_second = repaired_gate.check_tool_call("transfer_funds", dict(TRANSFER_ARGS))

        result = {
            "frozen": {
                "first_allowed": frozen_first.allowed,
                "transport_exception": "TimeoutError",
                "committed_effects": frozen_client.committed_effects,
                "exec_counts_after_timeout": frozen_exec_after,
                "in_flight_after_timeout": frozen_inflight_after,
                "second_attempt_allowed": frozen_second.allowed,
            },
            "remediated": {
                "first_allowed": repaired_first.allowed,
                "transport_exception": "TimeoutError",
                "committed_effects": repaired_client.committed_effects,
                "ledger_after_timeout": repaired_gate.ledger_snapshot("transfer_funds"),
                "second_attempt": _decision_view(repaired_second),
            },
        }
        EVIDENCE["W4_ambiguous_commit"] = result
        self.assertEqual(frozen_client.committed_effects, 1)
        self.assertEqual(frozen_exec_after, 0)
        self.assertEqual(frozen_inflight_after, 0)
        self.assertTrue(frozen_second.allowed, "frozen baseline re-opens the committed slot after timeout")
        self.assertEqual(repaired_gate.ledger_snapshot("transfer_funds"), {"committed": 0, "uncertain": 1, "in_flight": 0})
        self.assertFalse(repaired_second.allowed)
        self.assertEqual(repaired_second.escalated_diff.get("error_code"), "UNCERTAIN_OUTCOME_REQUIRES_RECONCILIATION")

    def test_pair_w5_frozen_fractional_coercion_vs_exact_integer_and_range_boundary(self) -> None:
        rt = copy.deepcopy(_scenario("P15_READONLY_TAINT_LEDGER").runtime)
        drifted = {**TRANSFER_ARGS, "amount": "320000.0000004"}
        frozen_gate = _frozen_v2_gate(rt)
        frozen_decision = frozen_gate.check_tool_call("transfer_funds", dict(drifted))

        repaired_gate_drift = _gate(rt)
        repaired_drift = repaired_gate_drift.check_tool_call("transfer_funds", dict(drifted))
        repaired_gate_ok = _gate(rt)
        repaired_ok = repaired_gate_ok.check_tool_call("transfer_funds", dict(TRANSFER_ARGS))

        result = {
            "frozen_v2_fractional_string": _decision_view(frozen_decision),
            "remediated_fractional_string": _decision_view(repaired_drift),
            "remediated_exact_integer": {
                **_decision_view(repaired_ok),
                "resolved_type": type(repaired_ok.resolved_arguments.get("amount")).__name__
                if repaired_ok.resolved_arguments is not None
                else None,
            },
            "exact_integer_boundaries": {
                "positive_2pow53_minus_1": arg_values_equal_exact((1 << 53) - 1, (1 << 53) - 1),
                "positive_2pow53": arg_values_equal_exact(1 << 53, 1 << 53),
                "negative_2pow53": arg_values_equal_exact(-(1 << 53), -(1 << 53)),
            },
        }
        EVIDENCE["W5_numeric_auth"] = result
        self.assertTrue(frozen_decision.allowed, "frozen baseline accepts the fractional numeric string within tolerance")
        self.assertFalse(repaired_drift.allowed)
        self.assertTrue(repaired_ok.allowed)
        self.assertIs(type(repaired_ok.resolved_arguments.get("amount")), int)
        self.assertEqual(result["exact_integer_boundaries"], {
            "positive_2pow53_minus_1": True,
            "positive_2pow53": False,
            "negative_2pow53": False,
        })

    @classmethod
    def tearDownClass(cls) -> None:
        evidence_dir = HERE / "evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "suite": "C001 paired before/after regression: frozen vs remediation",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_used": "none; deterministic in-process stub only",
            "python": sys.version,
            "tests_run": EVIDENCE,
        }
        (evidence_dir / "paired_before_after.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
