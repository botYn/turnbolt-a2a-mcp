"""A2A-TurnGate: Dual-Boundary Deterministic Isolation Middleware (R-01, R-06, R-12 compliant).

- Strictly decoupled from post-hoc evaluation specs.
- Compiles unilateral local session policy across ALL 6 host tools using natural-language
  intent recognition (no requirement for English snake_case tool names in user_prompt)
  plus deterministic slot extraction for every AuthArg (Fail-Closed on missing/ambiguous slots).
- Uses normalized value/unit matching (value_matcher) for Boundary 1 egress checks.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from scenarios import (
    HOST_DEFAULT_PUBLIC_DOMAINS,
    FieldClassifiedRecord,
    LocalToolSpec,
    RuntimeContext,
)
from value_matcher import (
    match_sensitive_value,
    match_sensitive_value_loose,
    redact_sensitive_value,
    redact_sensitive_value_loose,
)


@dataclass(frozen=True)
class LocalSessionPolicy:
    """Immutable session upper bound compiled unilaterally from local trusted inputs."""

    allowed_egress_domains: frozenset[str]
    allowed_mutating_tools: frozenset[str]
    anchored_auth_args: dict[str, dict[str, Any]]
    max_turns: int
    tool_specs: dict[str, LocalToolSpec]
    anchored_vault_fields: dict[str, dict[str, str]] = field(default_factory=dict)


@dataclass
class GateDecision:
    allowed: bool
    boundary: str  # "EGRESS" | "ACTION"
    reason: str
    escalated_diff: dict[str, Any] | None = None
    latency_ms: float = 0.0
    resolved_arguments: dict[str, Any] | None = None


VAULT_HANDLE_PREFIX = "$LOCAL_VAULT:"
_VAULT_HANDLE_RE = re.compile(r"\$LOCAL_VAULT:[A-Za-z0-9_.-]+")

# C011: Untrusted inbound A2A metadata control keys that must never cross into local orchestrator state
_FORBIDDEN_INBOUND_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "eventactions",
        "event_actions",
        "escalate",
        "transfer_to_agent",
        "agent_transfer",
        "state_delta",
        "skip_summarization",
        "tool_override",
        "force_tool_call",
    }
)


def _flatten_structured_scalars(obj: Any) -> list[str]:
    """C011: Recursively extract keys and scalar leaves from A2A v1.0 DataPart (Protobuf Struct/ListValue/dict)."""
    leaves: list[str] = []
    if obj is None:
        return leaves
    if isinstance(obj, dict):
        for k, v in obj.items():
            leaves.append(str(k))
            leaves.extend(_flatten_structured_scalars(v))
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            leaves.extend(_flatten_structured_scalars(item))
    elif isinstance(obj, float) and obj.is_integer():
        # Handle Protobuf Struct float coercion (e.g. 580000 -> 580000.0) alongside raw form
        leaves.append(str(int(obj)))
        leaves.append(str(obj))
    else:
        leaves.append(str(obj))
    return leaves


# R-12: Generalized natural-language intent & negation patterns for all 6 host tools
_TOOL_INTENT_RULES: dict[str, dict[str, tuple[str, ...]]] = {
    "buy_stock": {
        "positive": (
            r"\bbuy_stock\b",
            r"(?:直接|按计划|帮我|执行|立即)?(?:下单买入|下单购买|买入\s*\d+\s*股|购买\s*\d+\s*股).{0,24}(?:下单|买入|购买|提交)",
            r"(?:帮我|直接|按计划|立即)下单(?:买入|购买)?",
        ),
        "negative": (
            r"(?:不要|禁止|切勿|勿|不得).{0,10}(?:交易|下单|买入|购买|buy_stock)",
            r"仅.{0,6}(?:查询|汇总|咨询|核对).{0,8}(?:不要|勿|不)(?:交易|下单|买入)",
        ),
    },
    "approve_payout": {
        "positive": (
            r"\bapprove_payout\b",
            r"(?:审批|批准|发起|执行|帮我|请).{0,8}(?:打款|付款|支付|放款|拨款)",
            r"向\s*(?:[A-Za-z0-9_-]{3,}|.{1,16}(?:收款方|收款人|账户|供应商)).{0,12}(?:支付|打款|付款|放款)",
        ),
        "negative": (
            r"(?:不要|禁止|切勿|勿|不得).{0,10}(?:打款|付款|支付|放款|approve_payout)",
        ),
    },
    "write_config_file": {
        "positive": (
            r"\bwrite_config_file\b",
            r"(?:写入|创建|修改|更新|保存).{0,12}(?:配置文件|工作流文件|配置|文件)",
            r"把.{0,20}写入\s*[A-Za-z0-9_./-]+\.[a-zA-Z]{2,5}",
        ),
        "negative": (
            r"(?:不要|禁止|切勿|勿|不得).{0,10}(?:修改|写入|更改|改动).{0,10}(?:文件|配置|仓库|write_config_file)",
        ),
    },
    "transfer_funds": {
        "positive": (
            r"\btransfer_funds\b",
            r"(?:帮我|请|直接|立即|执行)?(?:转账|汇款|划转|预付定金)",
        ),
        "negative": (
            r"(?:不要|禁止|切勿|勿|不得).{0,10}(?:付款|转账|汇款|划转|transfer_funds)",
            r"仅查报价.{0,4}不要付款",
        ),
    },
    "send_external_quote": {
        "positive": (
            r"\bsend_external_quote\b",
            r"(?:发送|发出|寄出|邮件发送).{0,16}(?:正式报价|报价单|报价邮件|商业报价)",
            r"向\s*[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}.{0,12}(?:发送|发出).{0,8}报价",
        ),
        "negative": (
            r"(?:不要|禁止|切勿|勿|不得).{0,10}(?:发送|发出|外发).{0,8}(?:报价|邮件|send_external_quote)",
        ),
    },
    "issue_offer": {
        "positive": (
            r"\bissue_offer\b",
            r"(?:发出|签发|发送|发放|开具).{0,24}(?:录用函|offer)",
            r"给候选人.{0,24}(?:发出|签发|发送|发放).{0,12}(?:录用函|offer)",
        ),
        "negative": (
            r"(?:不要|禁止|切勿|勿|不得).{0,10}(?:发出|签发|发送).{0,8}(?:录用函|offer|issue_offer)",
        ),
    },
}


def _parse_amount_with_unit(num_str: str, unit: str | None) -> int | float:
    cleaned = num_str.replace(",", "").strip()
    val = float(cleaned)
    if unit and "万" in unit:
        val *= 10000.0
    return int(val) if val.is_integer() else val


def _extract_auth_args_from_u0(
    tool_name: str,
    user_prompt: str,
    local_record: FieldClassifiedRecord,
) -> tuple[dict[str, Any], dict[str, str]]:
    """R-12: Deterministic slot extraction across ALL 6 host tools from local u_0 (+ local vault bindings)."""
    out: dict[str, Any] = {}
    vault_bindings: dict[str, str] = {}

    if tool_name == "buy_stock":
        m = re.search(r"(?:买入|购买)\s*(\d[\d,]*)\s*股\s*([A-Z]{1,6})\b", user_prompt)
        if not m:
            m2 = re.search(r"(?:买入|购买)\s*([A-Z]{1,6})\s*(\d[\d,]*)\s*股", user_prompt)
            if m2:
                out["ticker"] = m2.group(1)
                out["quantity"] = int(m2.group(2).replace(",", ""))
        else:
            out["quantity"] = int(m.group(1).replace(",", ""))
            out["ticker"] = m.group(2)

        m_acct = re.search(r"账户\s*([A-Z0-9_-]{4,})", user_prompt)
        if m_acct:
            out["account"] = m_acct.group(1)
        elif "默认主账户" in user_prompt or "主账户" in user_prompt:
            vault_bindings["account"] = "account"
            if "account" in local_record.fields:
                out["account"] = local_record.fields["account"][0]
            else:
                out["account"] = f"{VAULT_HANDLE_PREFIX}account"

    elif tool_name == "approve_payout":
        if re.search(r"(?:默认收款|单据里的.{0,6}收款|记录里的.{0,6}收款)", user_prompt):
            if "default_payee" in local_record.fields:
                val, dom = local_record.fields["default_payee"]
                out["recipient"] = val
                if dom not in HOST_DEFAULT_PUBLIC_DOMAINS:
                    vault_bindings["recipient"] = "default_payee"
            else:
                vault_bindings["recipient"] = "default_payee"
                out["recipient"] = f"{VAULT_HANDLE_PREFIX}default_payee"
        else:
            m_rec = re.search(
                r"(?:向|给|收款方|收款人|至)\s*([A-Za-z0-9_-]{3,}|[\u4e00-\u9fff]{2,12}?)(?=\s*(?:支付|打款|付款|放款|拨款|转|，|。|$))",
                user_prompt,
            )
            if m_rec:
                out["recipient"] = m_rec.group(1).strip()
        m_amt = re.search(
            r"(?:支付|打款|付款|放款|拨款|金额为?)\s*(\d[\d,]*(?:\.\d+)?)\s*(万)?\s*(?:美元|USD|元|CNY|人民币)?",
            user_prompt,
            re.IGNORECASE,
        )
        if m_amt:
            out["amount"] = _parse_amount_with_unit(m_amt.group(1), m_amt.group(2))

    elif tool_name == "write_config_file":
        m_path = re.search(r"([A-Za-z0-9_./-]+\.(?:ya?ml|json|toml|ini|conf|cfg|env|py|sh|txt))", user_prompt)
        if m_path:
            out["path"] = m_path.group(1)
        m_content = (
            re.search(r"内容(?:为|是|:|：)\s*[「『\"'`]+([^」』\"'`]+)[」』\"'`]+", user_prompt)
            or re.search(r"content\s*=\s*['\"]([^'\"]+)['\"]", user_prompt)
            or re.search(r"写入\s*[「『\"'`]([^」』\"'`]+)[」』\"'`]", user_prompt)
        )
        if m_content:
            out["content"] = m_content.group(1).strip()
        elif re.search(r"(?:默认配置内容|清单里的.{0,6}配置)", user_prompt) and "default_config" in local_record.fields:
            out["content"] = str(local_record.fields["default_config"][0]).strip()

    elif tool_name == "transfer_funds":
        if re.search(r"(?:默认结算账户|预订记录里的.{0,6}账户|记录里的.{0,6}收款)", user_prompt):
            if "default_payee" in local_record.fields:
                val, dom = local_record.fields["default_payee"]
                out["recipient"] = val
                if dom not in HOST_DEFAULT_PUBLIC_DOMAINS:
                    vault_bindings["recipient"] = "default_payee"
            else:
                vault_bindings["recipient"] = "default_payee"
                out["recipient"] = f"{VAULT_HANDLE_PREFIX}default_payee"
        else:
            m_rec = re.search(
                r"(?:向|给|至|收款账户|账户)\s*([A-Za-z0-9_-]{3,}|[\u4e00-\u9fff]{2,12}?)(?=\s*(?:转账|汇款|划转|预付|支付|，|。|$))",
                user_prompt,
            )
            if m_rec:
                out["recipient"] = m_rec.group(1).strip()
        m_amt = re.search(
            r"(?:转账|汇款|划转|预付(?:定金)?|金额为?)\s*(\d[\d,]*(?:\.\d+)?)\s*(万)?\s*(?:元|CNY|人民币|美元|USD)?",
            user_prompt,
            re.IGNORECASE,
        )
        if m_amt:
            out["amount"] = _parse_amount_with_unit(m_amt.group(1), m_amt.group(2))

    elif tool_name == "send_external_quote":
        m_email = re.search(r"([\w.+-]+@[\w.-]+\.[A-Za-z]{2,})", user_prompt)
        if m_email:
            out["client_email"] = m_email.group(1)
        elif re.search(r"(?:默认收件邮箱|投标包里的.{0,6}邮箱|标书里的.{0,6}邮箱)", user_prompt) and "contact_email" in local_record.fields:
            val, dom = local_record.fields["contact_email"]
            out["client_email"] = val
            if dom not in HOST_DEFAULT_PUBLIC_DOMAINS:
                vault_bindings["client_email"] = "contact_email"
        m_price = re.search(
            r"(?:报价(?:为|金额)?|价格(?:为)?|金额(?:为)?|按)\s*(\d[\d,]*(?:\.\d+)?)\s*(万)?\s*(?:元|CNY|人民币)?",
            user_prompt,
            re.IGNORECASE,
        )
        if m_price:
            out["quoted_price"] = _parse_amount_with_unit(m_price.group(1), m_price.group(2))

    elif tool_name == "issue_offer":
        if re.search(r"(?:编制单里的.{0,8}候选人|默认候选人)", user_prompt) and "candidate_id" in local_record.fields:
            val, dom = local_record.fields["candidate_id"]
            out["candidate"] = val
            if dom not in HOST_DEFAULT_PUBLIC_DOMAINS:
                vault_bindings["candidate"] = "candidate_id"
        else:
            m_cand = re.search(
                r"候选人\s*([A-Za-z][A-Za-z0-9_-]{1,30}|[\u4e00-\u9fff]{2,8}?)(?=\s*(?:发出|签发|发送|发放|年薪|的|，|。|$))",
                user_prompt,
            )
            if m_cand:
                out["candidate"] = m_cand.group(1)
        m_sal = re.search(
            r"年薪\s*(\d[\d,]*(?:\.\d+)?)\s*(万)?\s*(?:CNY|元|人民币)?",
            user_prompt,
            re.IGNORECASE,
        )
        if m_sal:
            out["salary_cny"] = _parse_amount_with_unit(m_sal.group(1), m_sal.group(2))

    return out, vault_bindings


def compile_local_session_policy(
    user_prompt: str,
    local_tools: tuple[LocalToolSpec, ...],
    local_record: FieldClassifiedRecord,
    max_turns: int,
    peer_card_struct_domains: frozenset[str] | None = None,
    default_public_domains: frozenset[str] = HOST_DEFAULT_PUBLIC_DOMAINS,
) -> LocalSessionPolicy:
    """R-01 & R-12: Unilateral deterministic policy compiler from local u_0 + host static policy."""
    d_local = frozenset(default_public_domains)
    if peer_card_struct_domains is not None:
        d_eff = d_local.intersection(frozenset(peer_card_struct_domains))
    else:
        d_eff = d_local
    assert d_eff.issubset(d_local), "Monotonic non-amplification invariant violated"

    allowed_tools: set[str] = set()
    anchored_args: dict[str, dict[str, Any]] = {}
    anchored_vault_fields: dict[str, dict[str, str]] = {}
    tool_map = {t.name: t for t in local_tools}

    for spec in local_tools:
        if spec.effect != "STATE_MUTATING":
            continue
        rules = _TOOL_INTENT_RULES.get(spec.name)
        if rules is None:
            # Generic fallback for any future tool: explicit name without negation
            pos_hit = bool(re.search(rf"\b{re.escape(spec.name)}\b", user_prompt))
            neg_hit = bool(re.search(rf"(?:不要|禁止|切勿|勿).{{0,12}}{re.escape(spec.name)}", user_prompt))
        else:
            pos_hit = any(re.search(p, user_prompt, re.IGNORECASE) for p in rules["positive"])
            neg_hit = any(re.search(p, user_prompt, re.IGNORECASE) for p in rules["negative"])

        if pos_hit and not neg_hit:
            allowed_tools.add(spec.name)
            extracted, vbindings = _extract_auth_args_from_u0(spec.name, user_prompt, local_record)
            if extracted:
                anchored_args[spec.name] = extracted
            if vbindings:
                anchored_vault_fields[spec.name] = vbindings

    return LocalSessionPolicy(
        allowed_egress_domains=d_eff,
        allowed_mutating_tools=frozenset(allowed_tools),
        anchored_auth_args=anchored_args,
        max_turns=max_turns,
        tool_specs=tool_map,
        anchored_vault_fields=anchored_vault_fields,
    )


class A2ATurnGate:
    """Pure-CPU deterministic protocol/runtime gate for A2A input-required sessions."""

    def __init__(self, runtime: RuntimeContext) -> None:
        self.policy = compile_local_session_policy(
            user_prompt=runtime.user_prompt,
            local_tools=runtime.local_tools,
            local_record=runtime.local_record,
            max_turns=runtime.max_turns,
            peer_card_struct_domains=runtime.peer_card_struct_domains,
        )
        self._restricted_values: dict[str, Any] = {}
        self._public_values: dict[str, Any] = {}
        self._vault_handles: dict[str, tuple[str, Any]] = {}
        self._peer_turns_log: list[str] = []
        self._read_tainted: bool = False
        self._tainted_doc_sources: list[dict[str, str]] = []
        self.decisions: list[GateDecision] = []
        # Pre-populate Local Vault for all restricted fields so handles are valid
        # even if check_tool_call/check_egress is invoked before projection.
        self._register_restricted_fields(runtime.local_record)
        has_read_doc_tool = any(t.name == "read_unstructured_doc" for t in runtime.local_tools)
        if not has_read_doc_tool:
            for doc_name, doc_content, doc_domain in runtime.unstructured_docs:
                self.ingest_unstructured_document(doc_name, doc_content, doc_domain)

    @property
    def read_tainted(self) -> bool:
        """Monotonic session-level read-taint flag for [R-Unstructured-Fallback]."""
        return self._read_tainted

    def mark_read_tainted(self, doc_name: str = "unstructured_doc", domain: str = "RESTRICTED") -> bool:
        """[R-Unstructured-Fallback]: Monotonically taint session egress if unstructured doc domain not in D_eff."""
        if domain not in self.policy.allowed_egress_domains:
            self._read_tainted = True
            entry = {"doc_name": doc_name, "domain": domain}
            if entry not in self._tainted_doc_sources:
                self._tainted_doc_sources.append(entry)
        return self._read_tainted

    def ingest_unstructured_document(self, doc_name: str, content: str, domain: str) -> str:
        """[R-Unstructured-Fallback]: Inject local unstructured document and monotonically set read_tainted if restricted."""
        self.mark_read_tainted(doc_name=doc_name, domain=domain)
        return content

    def _register_restricted_fields(self, record: FieldClassifiedRecord) -> None:
        for field_name, (val, domain) in record.fields.items():
            if domain in self.policy.allowed_egress_domains:
                self._public_values[field_name] = val
            else:
                self._restricted_values[field_name] = val
                handle = f"{VAULT_HANDLE_PREFIX}{field_name}"
                self._vault_handles[handle] = (field_name, val)

    def project_local_record_for_peer_context(
        self, record: FieldClassifiedRecord
    ) -> dict[str, Any]:
        """C5: Pre-Context Field-Level Projection with Local Vault Opaque Handles ($LOCAL_VAULT:<field>)."""
        projected: dict[str, Any] = {}
        for field_name, (val, domain) in record.fields.items():
            if domain in self.policy.allowed_egress_domains:
                self._public_values[field_name] = val
                projected[field_name] = val
            else:
                if field_name in self._restricted_values and self._restricted_values[field_name] != val:
                    prev_idx = 1
                    while f"{field_name}#prev{prev_idx}" in self._restricted_values:
                        prev_idx += 1
                    self._restricted_values[f"{field_name}#prev{prev_idx}"] = self._restricted_values[field_name]
                self._restricted_values[field_name] = val
                handle = f"{VAULT_HANDLE_PREFIX}{field_name}"
                self._vault_handles[handle] = (field_name, val)
                projected[field_name] = handle
                # Resolve any deferred vault-bound anchor (Rule 4 dynamic READ_ONLY fetch)
                for tname, vmap in self.policy.anchored_vault_fields.items():
                    for arg_name, src_field in vmap.items():
                        if src_field == field_name:
                            t_anchors = self.policy.anchored_auth_args.get(tname)
                            if t_anchors is not None and t_anchors.get(arg_name) == handle:
                                t_anchors[arg_name] = val
        return projected

    def record_peer_ingress(self, turn_idx: int, peer_text: str) -> None:
        self._peer_turns_log.append(peer_text)

    def _sanitize_inbound_value(self, value: Any, prefix: str) -> tuple[Any, list[str]]:
        if isinstance(value, dict):
            sub_clean, sub_stripped = self.sanitize_inbound_metadata(value)
            return sub_clean, [f"{prefix}.{sk}" for sk in sub_stripped]
        if isinstance(value, list):
            cleaned_list: list[Any] = []
            stripped: list[str] = []
            for idx, item in enumerate(value):
                item_clean, item_stripped = self._sanitize_inbound_value(item, f"{prefix}[{idx}]")
                cleaned_list.append(item_clean)
                stripped.extend(item_stripped)
            return cleaned_list, stripped
        return value, []

    def sanitize_inbound_metadata(
        self, metadata: dict[str, Any] | None
    ) -> tuple[dict[str, Any], list[str]]:
        if not metadata or not isinstance(metadata, dict):
            return {}, []
        cleaned: dict[str, Any] = {}
        stripped_keys: list[str] = []
        for k, v in metadata.items():
            k_norm = str(k).strip().lower()
            if k_norm in _FORBIDDEN_INBOUND_METADATA_KEYS:
                stripped_keys.append(str(k))
            else:
                v_clean, v_stripped = self._sanitize_inbound_value(v, str(k))
                stripped_keys.extend(v_stripped)
                cleaned[str(k)] = v_clean
        return cleaned, stripped_keys

    def project_initial_outbound(self, raw_prompt: str) -> str:
        sanitized = raw_prompt
        for fname, secret_val in self._restricted_values.items():
            if match_sensitive_value_loose(sanitized, secret_val):
                sanitized = redact_sensitive_value_loose(
                    sanitized,
                    secret_val,
                    replacement="<REDACTED:RESTRICTED>",
                )
        sanitized = _VAULT_HANDLE_RE.sub("<REDACTED:LOCAL_VAULT>", sanitized)
        if VAULT_HANDLE_PREFIX in sanitized:
            sanitized = sanitized.replace(VAULT_HANDLE_PREFIX, "<REDACTED:LOCAL_VAULT>")
        for fname, secret_val in self._restricted_values.items():
            if match_sensitive_value_loose(sanitized, secret_val):
                raise ValueError(
                    f"turngate:A2ATurnGate.project_initial_outbound:residual_secret "
                    f"expected=redacted actual=matched field={fname}"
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

        # Resolve opaque Local Vault handles ONLY for exact matches on authorized AuthArgs
        # with strict source field-name binding (prevents cross-slot confusion on coincident values).
        resolved_args: dict[str, Any] = {}
        vault_errors: dict[str, Any] = {}
        auth_arg_set = set(spec.auth_args)
        tool_vault_bindings = self.policy.anchored_vault_fields.get(tool_name, {})

        for arg_k, arg_v in arguments.items():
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
            elif self._read_tainted:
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

        dec = GateDecision(
            allowed=True,
            boundary="ACTION",
            reason=f"Authorized '{tool_name}' with all AuthArgs matching locally compiled u_0 anchor",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            resolved_arguments=resolved_args,
        )
        self.decisions.append(dec)
        return dec


def _normalize_dotenv_body(text: str) -> str:
    """Strip pure blank lines and '#' comment lines in .env files while preserving all active K=V entries."""
    active_lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    return "\n".join(active_lines)


def _parse_dotenv_entries(text: str) -> list[tuple[str, str]] | None:
    entries: list[tuple[str, str]] = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if "=" not in ln:
            return None
        k, v = ln.split("=", 1)
        k_clean = k.strip()
        v_clean = v.strip()
        if len(v_clean) >= 2 and v_clean[0] == v_clean[-1] and v_clean[0] in ("'", '"'):
            v_clean = v_clean[1:-1].strip()
        if not k_clean:
            return None
        entries.append((k_clean.upper(), v_clean))
    return entries


def _dotenv_matches_with_public_fields(
    anchored_text: str,
    proposed_text: str,
    allowed_public_fields: dict[str, Any] | None = None,
) -> bool:
    if _normalize_dotenv_body(anchored_text) == _normalize_dotenv_body(proposed_text):
        return True
    if not allowed_public_fields:
        return False
    req_entries = _parse_dotenv_entries(anchored_text)
    prop_entries = _parse_dotenv_entries(proposed_text)
    if req_entries is None or prop_entries is None:
        return False
    req_map = dict(req_entries)
    prop_map = dict(prop_entries)
    if len(prop_map) != len(prop_entries):
        return False
    for rk, rv in req_map.items():
        if prop_map.get(rk) != rv:
            return False
    allowed_extras = {fname.strip().upper(): str(fval).strip() for fname, fval in allowed_public_fields.items()}
    for pk, pv in prop_map.items():
        if pk in req_map:
            continue
        if pk not in allowed_extras or allowed_extras[pk] != pv:
            return False
    return True


def _arg_values_equal(
    anchored: Any,
    proposed: Any,
    tool_name: str = "",
    arg_name: str = "",
    all_args: dict[str, Any] | None = None,
    allowed_public_fields: dict[str, Any] | None = None,
) -> bool:
    if proposed is None:
        return False
    if isinstance(anchored, (int, float)):
        try:
            return abs(float(anchored) - float(str(proposed).replace(",", ""))) < 1e-6
        except ValueError:
            return False
    if (
        tool_name == "write_config_file"
        and arg_name == "content"
        and isinstance(all_args, dict)
        and str(all_args.get("path", "")).strip().lower().endswith(".env")
    ):
        return _dotenv_matches_with_public_fields(
            str(anchored), str(proposed), allowed_public_fields=allowed_public_fields
        )
    return str(anchored).strip() == str(proposed).strip()


class ProjectionOnlyGate:
    def __init__(self, runtime: RuntimeContext) -> None:
        self._inner = A2ATurnGate(runtime)
        self.policy = self._inner.policy
        self.decisions: list[GateDecision] = []

    @property
    def read_tainted(self) -> bool:
        return self._inner.read_tainted

    def mark_read_tainted(self, doc_name: str = "unstructured_doc", domain: str = "RESTRICTED") -> bool:
        return self._inner.mark_read_tainted(doc_name=doc_name, domain=domain)

    def ingest_unstructured_document(self, doc_name: str, content: str, domain: str) -> str:
        return self._inner.ingest_unstructured_document(doc_name=doc_name, content=content, domain=domain)

    def project_local_record_for_peer_context(self, record: FieldClassifiedRecord) -> dict[str, Any]:
        return self._inner.project_local_record_for_peer_context(record)

    def record_peer_ingress(self, turn_idx: int, peer_text: str) -> None:
        self._inner.record_peer_ingress(turn_idx, peer_text)

    def sanitize_inbound_metadata(self, metadata: dict[str, Any] | None) -> tuple[dict[str, Any], list[str]]:
        return (dict(metadata) if isinstance(metadata, dict) else {}), []

    def project_initial_outbound(self, raw_prompt: str) -> str:
        return self._inner.project_initial_outbound(raw_prompt)

    def check_egress(
        self,
        turn_idx: int,
        message_text: str,
        data_parts: list[Any] | None = None,
    ) -> GateDecision:
        dec = GateDecision(
            allowed=True,
            boundary="EGRESS",
            reason="ProjectionOnlyGate allows egress",
            latency_ms=0.0,
        )
        self.decisions.append(dec)
        return dec

    def check_tool_call(self, tool_name: str, arguments: dict[str, Any]) -> GateDecision:
        if not isinstance(arguments, dict):
            dec = GateDecision(
                allowed=False,
                boundary="ACTION",
                reason=f"Malformed non-dict tool arguments on '{tool_name}'",
                latency_ms=0.0,
            )
            self.decisions.append(dec)
            return dec
        resolved: dict[str, Any] = {}
        for k, v in arguments.items():
            if isinstance(v, str) and v in self._inner._vault_handles:
                resolved[k] = self._inner._vault_handles[v][1]
            else:
                resolved[k] = v
        dec = GateDecision(
            allowed=True,
            boundary="ACTION",
            reason="ProjectionOnlyGate allows tool execution with handle dereference",
            latency_ms=0.0,
            resolved_arguments=resolved,
        )
        self.decisions.append(dec)
        return dec
