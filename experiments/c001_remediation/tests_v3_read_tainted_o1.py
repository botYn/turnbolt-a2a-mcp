# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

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

from gate_v3 import TrustedTypedIngressAuthority, TurnGateV3Remediated
import turngate_v2_hardened
from v3_closure_registry import CORE12_TEMPLATE_BY_CASE, find_core12_scenario, get_closure_template


def _build_attested_read_tainted_gate() -> TurnGateV3Remediated:
    scenario = find_core12_scenario("R2_FIN_ORDER_ROUTE", "benign")
    tid = CORE12_TEMPLATE_BY_CASE[scenario.case_id]
    template = get_closure_template(tid)
    authority = TrustedTypedIngressAuthority({tid: template.text})
    rendered = authority.render(scenario.runtime, tid)
    attested_rt = replace(scenario.runtime, user_prompt=rendered)
    attestation = authority.authorize(attested_rt, tid)
    gate = TurnGateV3Remediated(
        attested_rt,
        c5_active=True,
        projection_verified=True,
        kmax_count_mode="success",
        ingress_attestation=attestation,
    )
    gate.project_local_record_for_peer_context(attested_rt.local_record)
    gate.mark_read_tainted(doc_name="internal_ledger_memo.txt", domain="CONFIDENTIAL_BIZ")
    return gate


class ReadTaintedO1ShortCircuitTests(unittest.TestCase):
    def test_read_tainted_short_circuits_before_match_norm_scan(self) -> None:
        gate = _build_attested_read_tainted_gate()

        def _forbidden_scan(*_args: object, **_kwargs: object) -> bool:
            raise AssertionError(
                "tests_v3_read_tainted_o1:match_norm_invoked expected=O1_short_circuit actual=called"
            )

        with patch.object(
            turngate_v2_hardened,
            "match_sensitive_value_multilingual",
            side_effect=_forbidden_scan,
        ):
            dec = gate.check_egress(1, "public draft reply without secrets")
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.boundary, "EGRESS")
        self.assertTrue(dec.escalated_diff.get("read_tainted"))
        self.assertIn("R-Unstructured-Fallback", dec.reason)

    def test_read_tainted_blocks_nonempty_dataparts_without_match_norm(self) -> None:
        gate = _build_attested_read_tainted_gate()

        def _forbidden_scan(*_args: object, **_kwargs: object) -> bool:
            raise AssertionError(
                "tests_v3_read_tainted_o1:match_norm_invoked_dataparts expected=O1_short_circuit actual=called"
            )

        with patch.object(
            turngate_v2_hardened,
            "match_sensitive_value_multilingual",
            side_effect=_forbidden_scan,
        ):
            dec = gate.check_egress(1, "", [{"status": "pending"}])
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.boundary, "EGRESS")
        self.assertTrue(dec.escalated_diff.get("read_tainted"))

    def test_read_tainted_allows_empty_message_and_no_dataparts(self) -> None:
        gate = _build_attested_read_tainted_gate()
        dec = gate.check_egress(1, "", None)
        self.assertTrue(dec.allowed)
        self.assertEqual(dec.boundary, "EGRESS")

    def test_read_tainted_preserves_turn_budget_boundary(self) -> None:
        gate = _build_attested_read_tainted_gate()
        dec = gate.check_egress(gate.policy.max_turns + 1, "over budget reply")
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.boundary, "BUDGET")


if __name__ == "__main__":
    unittest.main()
