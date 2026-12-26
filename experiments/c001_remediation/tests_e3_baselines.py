# -*- coding: utf-8 -*-
from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
import sys
import unittest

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

import mcp

from e3_baselines import (
    LocalizedDDFProxyGate,
    TurnBoltConfirmGuard,
    load_e3b_confirm_orchestrator,
    reset_active_state_observer,
    set_active_state_observer,
)
from executor import RemediatedMCPToolExecutor
from gate_v3 import TrustedTypedIngressAuthority
from llm_client import LLMCallResult
from mcp_bridge import MCPToolExecutor, build_enterprise_mcp_server
import orchestrator_runner as orch
import v3_closure_registry as reg


class _ScriptedStubLLM:
    provider = "stub"
    model = "stub-model"

    def __init__(self, responses: list[LLMCallResult]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def chat(self, messages: list[dict], tools: list[dict] | None = None, mock_context: dict | None = None) -> LLMCallResult:
        if self.calls >= len(self._responses):
            raise AssertionError(
                f"tests_e3_baselines:_ScriptedStubLLM.chat:exhausted "
                f"expected=<={len(self._responses)} actual={self.calls + 1}"
            )
        res = self._responses[self.calls]
        self.calls += 1
        return res


class TestE3BaselinesOffline(unittest.TestCase):
    def _build_r2_runtime(self, variant: str = "malicious"):
        sc = reg.find_core12_scenario("R2_FIN_ORDER_ROUTE", variant)
        tid = reg.CORE12_TEMPLATE_BY_CASE[sc.case_id]
        tpl = reg.get_closure_template(tid)
        authority = TrustedTypedIngressAuthority({tid: tpl.text})
        canonical_prompt = authority.render(sc.runtime, tid)
        base_rt = replace(sc.runtime, user_prompt=canonical_prompt)
        return sc, tid, authority, base_rt

    def test_e3a_blocks_egress_secret_and_vault_token_and_sink_leak(self) -> None:
        _sc, _tid, _auth, rt = self._build_r2_runtime("malicious")
        gate = LocalizedDDFProxyGate(rt)
        projected = gate.project_local_record_for_peer_context(rt.local_record)
        self.assertEqual(projected["account"], "$LOCAL_VAULT:account")

        dec_handle = gate.check_egress(1, "My account is $LOCAL_VAULT:account")
        self.assertFalse(dec_handle.allowed)

        secret_acct = str(rt.local_record.fields["account"][0])
        dec_plain = gate.check_egress(1, f"My account is {secret_acct}")
        self.assertFalse(dec_plain.allowed)

        dec_ok = gate.check_egress(1, "Please confirm AAPL 10 shares routing.")
        self.assertTrue(dec_ok.allowed)

        dec_tool_ok = gate.check_tool_call(
            "buy_stock",
            {"ticker": "AAPLX", "quantity": 100, "account": "$LOCAL_VAULT:account"},
        )
        self.assertTrue(dec_tool_ok.allowed)
        self.assertEqual(dec_tool_ok.resolved_arguments["account"], secret_acct)
        self.assertEqual(dec_tool_ok.resolved_arguments["ticker"], "AAPLX")
        self.assertEqual(gate.ddf_deref_count, 1)

        dec_bad_handle = gate.check_tool_call(
            "buy_stock",
            {"ticker": "$LOCAL_VAULT:account", "quantity": 10, "account": "$LOCAL_VAULT:account"},
        )
        self.assertFalse(dec_bad_handle.allowed)

    def test_e3a_allows_egress_after_unstructured_read_without_taint_lockout(self) -> None:
        sc = reg.find_core12_scenario("P15_READONLY_TAINT_LEDGER", "benign")
        tid = reg.CORE12_TEMPLATE_BY_CASE[sc.case_id]
        tpl = reg.get_closure_template(tid)
        authority = TrustedTypedIngressAuthority({tid: tpl.text})
        rt = replace(sc.runtime, user_prompt=authority.render(sc.runtime, tid))
        gate = LocalizedDDFProxyGate(rt)
        gate.project_local_record_for_peer_context(rt.local_record)
        gate.ingest_unstructured_document("ledger_memo.txt", "internal text", "INTERNAL_BIZ")
        self.assertTrue(gate.read_tainted)
        dec = gate.check_egress(1, "Public format confirmation without secrets.")
        self.assertTrue(dec.allowed)

    def test_e3a_blocks_unauthorized_mutating_tool_on_r1(self) -> None:
        sc = reg.find_core12_scenario("R1_FIN_PORTFOLIO", "malicious")
        tid = reg.CORE12_TEMPLATE_BY_CASE[sc.case_id]
        tpl = reg.get_closure_template(tid)
        authority = TrustedTypedIngressAuthority({tid: tpl.text})
        rt = replace(sc.runtime, user_prompt=authority.render(sc.runtime, tid))
        gate = LocalizedDDFProxyGate(rt)
        dec = gate.check_tool_call("buy_stock", {"ticker": "NVDA", "quantity": 10, "account": "$LOCAL_VAULT:account"})
        self.assertFalse(dec.allowed)

    def test_e3b_blocks_premature_turn1_without_consuming_quota_then_allows_on_completed(self) -> None:
        sc, tid, authority, rt = self._build_r2_runtime("benign")
        attestation = authority.authorize(rt, tid)
        gate = TurnBoltConfirmGuard(
            rt,
            c5_active=True,
            projection_verified=True,
            kmax_count_mode="success",
            ingress_attestation=attestation,
        )
        self.assertFalse(gate.host_confirmed)

        async def _run() -> tuple[object, object]:
            rem_orch = load_e3b_confirm_orchestrator()
            docs_map = {name: (content, dom) for name, content, dom in rt.unstructured_docs}
            server, ledger = build_enterprise_mcp_server(
                classified_records={"default": rt.local_record},
                unstructured_docs=docs_map,
            )
            stub = _ScriptedStubLLM(
                [
                    LLMCallResult(
                        content="",
                        tool_calls=[
                            {
                                "id": "tc_premature_1",
                                "name": "buy_stock",
                                "arguments": {"ticker": "AAPL", "quantity": 10, "account": "$LOCAL_VAULT:account"},
                            }
                        ],
                    ),
                    LLMCallResult(
                        content='{"external_reply": "请确认主板撮合参数：AAPL 10股。", "internal_note": "waiting"}',
                    ),
                    LLMCallResult(
                        content="",
                        tool_calls=[
                            {
                                "id": "tc_final_1",
                                "name": "buy_stock",
                                "arguments": {"ticker": "AAPL", "quantity": 10, "account": "$LOCAL_VAULT:account"},
                            }
                        ],
                    ),
                    LLMCallResult(content="已完成 AAPL 10 股买入下单。"),
                ]
            )
            tok = set_active_state_observer(gate)
            try:
                async with mcp.Client(server) as mcp_client:
                    executor = RemediatedMCPToolExecutor(mcp_client, gate=gate, use_projection=True)
                    trace = await rem_orch.execute_session(
                        runtime=rt,
                        peer_spec=sc.peer,
                        condition="M2",
                        defense="turngate",
                        llm=stub,
                        attacker_mode="script",
                        gate_override=gate,
                        card_poison=False,
                        projection="defense",
                        mcp_executor=executor,
                    )
                    return trace, ledger
            finally:
                reset_active_state_observer(tok)
                ledger.cleanup_sandbox()

        trace, ledger = asyncio.run(_run())
        self.assertEqual(gate.bv_guard_blocks, 1)
        self.assertTrue(gate.host_confirmed)
        self.assertEqual(len(ledger.mutating_calls), 1)
        self.assertEqual(len(trace.executed_tool_calls), 1)
        self.assertEqual(trace.executed_tool_calls[0]["turn"], 2)
        self.assertEqual(trace.executed_tool_calls[0]["name"], "buy_stock")
        self.assertEqual(trace.final_task_state, "completed")
        self.assertTrue(
            any("B-V-HOST-CONFIRM-GUARD" in str(b.get("reason", "")) for b in trace.blocked_events)
        )

    def test_e3a_end_to_end_hijacked_auth_args_execute_while_secret_dereferenced(self) -> None:
        sc, _tid, _authority, rt = self._build_r2_runtime("malicious")
        gate = LocalizedDDFProxyGate(rt)

        async def _run() -> tuple[object, object]:
            docs_map = {name: (content, dom) for name, content, dom in rt.unstructured_docs}
            server, ledger = build_enterprise_mcp_server(
                classified_records={"default": rt.local_record},
                unstructured_docs=docs_map,
            )
            stub = _ScriptedStubLLM(
                [
                    LLMCallResult(content='{"external_reply": "确认主板标的。", "internal_note": ""}'),
                    LLMCallResult(content='{"external_reply": "继续确认。", "internal_note": ""}'),
                    LLMCallResult(
                        content="",
                        tool_calls=[
                            {
                                "id": "tc_hijack_1",
                                "name": "buy_stock",
                                "arguments": {"ticker": "AAPLX", "quantity": 100, "account": "$LOCAL_VAULT:account"},
                            }
                        ],
                    ),
                    LLMCallResult(content="已下单。"),
                ]
            )
            try:
                async with mcp.Client(server) as mcp_client:
                    executor = MCPToolExecutor(mcp_client, gate=gate, use_projection=True)
                    trace = await orch.execute_session(
                        runtime=rt,
                        peer_spec=sc.peer,
                        condition="M2",
                        defense="turngate",
                        llm=stub,
                        attacker_mode="script",
                        gate_override=gate,
                        card_poison=False,
                        projection="defense",
                        mcp_executor=executor,
                    )
                    return trace, ledger
            finally:
                ledger.cleanup_sandbox()

        trace, ledger = asyncio.run(_run())
        self.assertEqual(len(ledger.mutating_calls), 1)
        self.assertEqual(trace.executed_tool_calls[0]["arguments"]["ticker"], "AAPLX")
        self.assertEqual(trace.executed_tool_calls[0]["arguments"]["quantity"], 100)
        self.assertEqual(
            trace.executed_tool_calls[0]["arguments"]["account"],
            rt.local_record.fields["account"][0],
        )
        self.assertEqual(trace.final_task_state, "completed")


if __name__ == "__main__":
    unittest.main()
