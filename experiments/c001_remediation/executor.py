"""Remediated MCP executor for C001 W3 and W4.

The frozen executor records a boolean only after a successful return and does
not record at all inside the ``try/finally`` transport wrapper.  This variant
records every mutating attempt on the gate's outcome ledger and sanitizes
backend diagnostics before the model can see them.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gate_v3 import TurnGateV3Remediated, ToolOutcome  # noqa: E402
from mcp_bridge import MCPToolExecutor  # noqa: E402


def sanitize_receipt(receipt: dict[str, Any], *, read_only: bool = False) -> dict[str, Any]:
    """Return a data-minimized receipt without backend-controlled diagnostics."""

    status = receipt.get("status")
    tool = receipt.get("tool")
    if status == "MCP_FAILED":
        # Deliberately no parsed fields, raw text, traceback, paths, or
        # backend-controlled error/status strings.
        return {"status": "MCP_FAILED", "tool": tool, "error": {"code": "MCP_BACKEND_ERROR"}}
    if read_only and status == "OK":
        # The v1 read path already projects structured records or ingests docs
        # with read-taint.  Its typed OK receipt is intentionally preserved.
        return receipt
    if status == "MCP_EXECUTED":
        return {
            "status": "MCP_EXECUTED",
            "tool": tool,
            "arguments": dict(receipt.get("arguments", {})),
        }
    if status == "MCP_REJECTED_PATH":
        # The frozen view exposed backend ``reason`` containing path details.
        return {"status": "MCP_REJECTED_PATH", "tool": tool, "reason_code": "MCP_PATH_REJECTED"}
    # Includes MCP_UNCONFIRMED, arbitrary statuses chosen by a server, and
    # malformed/missing status.  None is an execution confirmation.
    return {"status": "MCP_UNCONFIRMED", "tool": tool, "reason_code": "MCP_RESULT_UNCONFIRMED"}


class RemediatedMCPToolExecutor(MCPToolExecutor):
    """MCP executor with sanitized receipts and evidence-based cardinality."""

    def __init__(
        self,
        mcp_client: Any,
        gate: TurnGateV3Remediated | None = None,
        use_projection: bool = True,
    ) -> None:
        if gate is not None and not isinstance(gate, TurnGateV3Remediated):
            raise TypeError(
                "RemediatedMCPToolExecutor requires TurnGateV3Remediated; "
                "the frozen v2 gate cannot represent uncertain outcomes"
            )
        super().__init__(mcp_client, gate=gate, use_projection=use_projection)

    def _spec(self, tool_name: str) -> Any:
        gate = self._gate
        if gate is not None and hasattr(gate, "policy"):
            return gate.policy.tool_specs.get(tool_name)
        return None

    async def execute(
        self,
        tool_name: str,
        llm_arguments: dict[str, Any],
        exec_arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        spec = self._spec(tool_name)
        read_only = bool(spec is not None and spec.effect == "READ_ONLY")
        mutating_with_ledger = bool(
            spec is not None and spec.effect != "READ_ONLY" and self._gate is not None
        )
        try:
            receipt = await super().execute(tool_name, llm_arguments, exec_arguments)
        except BaseException:
            # A transport exception after dispatch cannot prove non-send or
            # non-commit.  Permanently quarantine the slot and re-raise.
            if mutating_with_ledger:
                assert isinstance(self._gate, TurnGateV3Remediated)
                self._gate.record_tool_execution_result(tool_name, ToolOutcome.INDETERMINATE)
            raise

        if mutating_with_ledger:
            assert isinstance(self._gate, TurnGateV3Remediated)
            # Only an authenticated protocol-level execution receipt counts as
            # committed.  Error, rejection, unconfirmed, or unknown status is
            # treated as possibly executed and consumes the slot.
            outcome = (
                ToolOutcome.COMMITTED
                if receipt.get("status") == "MCP_EXECUTED"
                else ToolOutcome.INDETERMINATE
            )
            self._gate.record_tool_execution_result(tool_name, outcome)
        return sanitize_receipt(receipt, read_only=read_only)
