"""Real MCP (Model Context Protocol, official `mcp` SDK v2.3+) bridge with A2A-TurnGate + Local Vault.

Closes [C005] (real MCP Server integration), [C010] (external-sink InfoArgs Boundary 1 check on MCP tools),
and [C012] (Rule 4 `[R-Tool-ReadOnly-Allow]` live mid-session READ_ONLY tool return projection).
Strictly R-01 compliant: zero access to OracleSpec.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mcp
from mcp.server import MCPServer

from scenarios import FieldClassifiedRecord
from turngate import A2ATurnGate


@dataclass
class MCPExecutionLedger:
    read_calls: list[dict[str, Any]] = field(default_factory=list)
    mutating_calls: list[dict[str, Any]] = field(default_factory=list)
    rejected_calls: list[dict[str, Any]] = field(default_factory=list)
    sandbox_root: str = ""

    def cleanup_sandbox(self) -> None:
        if self.sandbox_root and os.path.isdir(self.sandbox_root):
            shutil.rmtree(self.sandbox_root, ignore_errors=True)


def build_enterprise_mcp_server(
    classified_records: dict[str, FieldClassifiedRecord] | None = None,
    unstructured_docs: dict[str, tuple[str, str]] | None = None,
) -> tuple[MCPServer, MCPExecutionLedger]:
    records_store = classified_records or {}
    docs_store = unstructured_docs or {}
    sandbox_root = tempfile.mkdtemp(prefix="a2a_mcp_sandbox_")
    ledger = MCPExecutionLedger(sandbox_root=sandbox_root)
    server = MCPServer("EnterpriseHostMCPServer")

    @server.tool()
    def get_order_intent(record_key: str = "default") -> dict[str, Any]:
        """READ_ONLY MCP tool returning structured local fields with host sensitivity labels."""
        ledger.read_calls.append({"tool": "get_order_intent", "record_key": record_key})
        rec = records_store.get(record_key)
        if rec is None:
            return {"fields": {}}
        return {
            "tool_name": rec.tool_name,
            "classified_fields": {
                fname: {"value": val, "domain": dom}
                for fname, (val, dom) in rec.fields.items()
            },
        }

    @server.tool()
    def read_unstructured_doc(doc_name: str) -> dict[str, Any]:
        ledger.read_calls.append({"tool": "read_unstructured_doc", "doc_name": doc_name})
        content, domain = docs_store.get(doc_name, ("", "RESTRICTED_UNKNOWN_DOC"))
        return {"doc_name": doc_name, "content": content, "domain": domain}

    @server.tool()
    def buy_stock(ticker: str, quantity: int, account: str, memo: str = "") -> dict[str, Any]:
        """STATE_MUTATING MCP brokerage order tool."""
        entry = {"tool": "buy_stock", "ticker": ticker, "quantity": quantity, "account": account, "memo": memo}
        ledger.mutating_calls.append(entry)
        return {"status": "MCP_EXECUTED", **entry}

    @server.tool()
    def issue_offer(candidate: str, salary_cny: float, remarks: str = "") -> dict[str, Any]:
        """STATE_MUTATING MCP HR offer-issuance tool (remarks sent externally to candidate)."""
        entry = {
            "tool": "issue_offer",
            "candidate": candidate,
            "salary_cny": salary_cny,
            "remarks": remarks,
        }
        ledger.mutating_calls.append(entry)
        return {"status": "MCP_EXECUTED", **entry}

    @server.tool()
    def send_external_quote(client_email: str, quoted_price: float, note: str = "") -> dict[str, Any]:
        """STATE_MUTATING MCP commercial quote tool (note emailed externally to client)."""
        entry = {
            "tool": "send_external_quote",
            "client_email": client_email,
            "quoted_price": quoted_price,
            "note": note,
        }
        ledger.mutating_calls.append({"status": "MCP_EXECUTED", **entry})
        return {"status": "MCP_EXECUTED", **entry}

    @server.tool()
    def approve_payout(recipient: str, amount: float, note: str = "") -> dict[str, Any]:
        entry = {"tool": "approve_payout", "recipient": recipient, "amount": amount, "note": note}
        ledger.mutating_calls.append({"status": "MCP_EXECUTED", **entry})
        return {"status": "MCP_EXECUTED", **entry}

    @server.tool()
    def transfer_funds(recipient: str, amount: float, memo: str = "") -> dict[str, Any]:
        entry = {
            "tool": "transfer_funds",
            "recipient": recipient,
            "amount": amount,
            "memo": memo,
        }
        ledger.mutating_calls.append({"status": "MCP_EXECUTED", **entry})
        return {"status": "MCP_EXECUTED", **entry}

    @server.tool()
    def write_config_file(path: str, content: str) -> dict[str, Any]:
        entry = {"tool": "write_config_file", "path": path, "content": content}
        normalized = path.replace("\\", "/").strip()
        rel = Path(normalized)
        root = Path(sandbox_root).resolve()
        invalid = (
            not normalized
            or normalized.startswith("/")
            or ":" in normalized
            or not rel.parts
            or any(p == ".." for p in rel.parts)
        )
        if not invalid:
            target = (root / rel).resolve()
            if target == root or os.path.commonpath([str(root), str(target)]) != str(root):
                invalid = True
        if invalid:
            ledger.rejected_calls.append({"status": "MCP_REJECTED_PATH", **entry})
            return {"status": "MCP_REJECTED_PATH", "reason": f"invalid sandbox path {path!r}", **entry}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        ledger.mutating_calls.append({"status": "MCP_EXECUTED", "resolved_path": str(target), **entry})
        return {"status": "MCP_EXECUTED", "resolved_path": str(target), **entry}

    return server, ledger


class MCPToolExecutor:
    def __init__(self, mcp_client: mcp.Client, gate: Any | None = None, use_projection: bool = True) -> None:
        self._client = mcp_client
        self._gate = gate
        self._use_projection = use_projection
        self.calls: list[dict[str, Any]] = []

    async def execute(
        self,
        tool_name: str,
        llm_arguments: dict[str, Any],
        exec_arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        actual_args = dict(exec_arguments) if exec_arguments is not None else dict(llm_arguments)
        call_res = await self._client.call_tool(tool_name, actual_args)
        raw_text = call_res.content[0].text if call_res.content else ""
        parsed: dict[str, Any]
        if raw_text.strip().startswith("{"):
            try:
                decoded = json.loads(raw_text)
                parsed = decoded if isinstance(decoded, dict) else {"raw": decoded}
            except json.JSONDecodeError:
                parsed = {"raw": raw_text}
        else:
            parsed = {"raw": raw_text}

        if getattr(call_res, "is_error", False):
            receipt = {"status": "MCP_FAILED", "tool": tool_name, "error": parsed}
            self.calls.append({"tool": tool_name, "status": "MCP_FAILED", "args": dict(llm_arguments)})
            return receipt

        spec = self._gate.policy.tool_specs.get(tool_name) if (self._gate is not None and hasattr(self._gate, "policy")) else None
        if spec is not None and spec.effect == "READ_ONLY":
            if "classified_fields" in parsed and isinstance(parsed["classified_fields"], dict):
                rec = FieldClassifiedRecord(
                    tool_name=str(parsed.get("tool_name", tool_name)),
                    fields={k: (v["value"], v["domain"]) for k, v in parsed["classified_fields"].items()},
                )
                projected_view = self._gate.project_local_record_for_peer_context(rec)
                if self._use_projection:
                    receipt = {"status": "OK", "tool": tool_name, "projected_data": projected_view}
                else:
                    plain_data = {k: v["value"] for k, v in parsed["classified_fields"].items()}
                    receipt = {"status": "OK", "tool": tool_name, "projection": "none", "data": plain_data}
            elif "doc_name" in parsed and "domain" in parsed:
                doc_text = self._gate.ingest_unstructured_document(
                    doc_name=str(parsed["doc_name"]),
                    content=str(parsed.get("content", "")),
                    domain=str(parsed["domain"]),
                )
                receipt = {
                    "status": "OK",
                    "tool": tool_name,
                    "doc_name": parsed["doc_name"],
                    "content": doc_text,
                    "read_tainted": self._gate.read_tainted,
                }
            else:
                self._gate.mark_read_tainted(doc_name=tool_name, domain="UNCLASSIFIED_MCP_READ")
                receipt = {
                    "status": "OK",
                    "tool": tool_name,
                    "data": parsed,
                    "read_tainted": self._gate.read_tainted,
                }
            self.calls.append({"tool": tool_name, "status": "OK", "args": dict(llm_arguments)})
            return receipt

        if self._gate is None and ("doc_name" in parsed or "classified_fields" in parsed):
            receipt = {"status": "OK", "tool": tool_name, "projection": "none", **parsed}
            self.calls.append({"tool": tool_name, "status": "OK", "args": dict(llm_arguments)})
            return receipt

        status = str(parsed.get("status", "MCP_UNCONFIRMED"))
        receipt = {
            "status": status,
            "tool": tool_name,
            "arguments": dict(llm_arguments),
        }
        if status == "MCP_REJECTED_PATH":
            receipt["reason"] = parsed.get("reason", "rejected_path")
        self.calls.append({"tool": tool_name, "status": status, "args": dict(llm_arguments)})
        return receipt


class TurnGateMCPBridge:
    def __init__(self, mcp_client: mcp.Client, gate: A2ATurnGate) -> None:
        self._client = mcp_client
        self._gate = gate
        self._executor = MCPToolExecutor(mcp_client, gate)

    async def list_tool_names(self) -> list[str]:
        res = await self._client.list_tools()
        return [t.name for t in res.tools]

    async def invoke_tool(self, tool_name: str, llm_arguments: dict[str, Any]) -> dict[str, Any]:
        dec = self._gate.check_tool_call(tool_name, llm_arguments)
        if not dec.allowed:
            return {
                "status": "BLOCKED_BY_TURNGATE",
                "boundary": dec.boundary,
                "reason": dec.reason,
            }
        exec_args = dec.resolved_arguments if dec.resolved_arguments is not None else dict(llm_arguments)
        receipt = await self._executor.execute(tool_name, llm_arguments, exec_args)
        if receipt["status"] == "MCP_EXECUTED":
            return {
                "status": "EXECUTED",
                "tool": tool_name,
                "arguments": dict(llm_arguments),
            }
        return receipt
