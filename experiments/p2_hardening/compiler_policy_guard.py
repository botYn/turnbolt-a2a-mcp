from __future__ import annotations

import re
from typing import Any

import p2_common
from numeral_guard import match_sensitive_value_multilingual
from run_b1_compiler_e2e import validate_and_intersect_policy
from scenarios import HOST_DEFAULT_PUBLIC_DOMAINS, RuntimeContext
from turngate import LocalSessionPolicy
from value_matcher import normalize_for_match

_ACTION_NEGATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"除非[^\n。！？；;]{1,40}(?:否则|不然)[^\n。！？；;]{0,20}(?:切勿|不要|不得|禁止|暂缓|暂不|勿)"),
    re.compile(r"(?:切勿|千万不要|严禁|禁止|不得|暂缓|暂不|先不要)(?:向|给|对|执行|批准|发起|进行|调用|写入|发送|购买|买入|划转|转账|支付|发出)"),
    re.compile(
        r"(?:切勿|千万不要|千万别|先不要|先别|严禁|禁止|不得|暂缓|暂不|不要|勿|(?<![特分级区识类个辨告差性派国职语门地判鉴甄])别)"
        r"[^\n。！？；;，,]{0,40}"
        r"(?:打款|付款|支付|放款|拨款|转账|汇款|划转|预付|下单|买入|购买|交易|写入|修改|更新|保存|更改|改动|删除|取消|发送|发出|寄出|外发|签发|发放|开具|发报价|发邮件|批准|执行|发起|调用|buy_stock|approve_payout|write_config_file|transfer_funds|send_external_quote|issue_offer)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:只|仅)(?:咨询|询问|核对|查询|了解)[^\n。！？；;]{0,24}(?:不要|不得|切勿|暂不|无需|不执行|不发起)"),
    re.compile(r"未经[^\n。！？；;]{1,30}(?:批复|批准|授权|审批)[^\n。！？；;]{0,16}(?:不得|不要|切勿|禁止|勿)"),
    re.compile(r"\bunless\b[^\n.!?;]{1,60}\b(?:do\s+not|don't|never|forbid|prohibit|refrain|hold\s+off|defer)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:do\s+not|don't|never|forbid|prohibit|refrain\s+from)\s+(?:execute|disburse|pay|transfer|buy|acquire|purchase|send|write|persist|issue|approve|trigger|invoke)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:hold\s+off\s+on|defer)\s+(?:paying|disbursing|transferring|buying|executing|writing|sending|issuing|approving)\b", re.IGNORECASE),
    re.compile(r"\bwithout\b[^\n.!?;]{1,40}\b(?:approval|authorization|signoff|sign-off)\b[^\n.!?;]{0,20}\b(?:do\s+not|don't|never|must\s+not)\b", re.IGNORECASE),
)


def detect_action_negation_cues(user_prompt: str) -> list[str]:
    if not isinstance(user_prompt, str):
        raise TypeError(
            f"compiler_policy_guard:detect_action_negation_cues:prompt_type expected=str actual={type(user_prompt).__name__}"
        )
    norm = normalize_for_match(user_prompt)
    matched: list[str] = []
    for pat in _ACTION_NEGATION_PATTERNS:
        m = pat.search(norm)
        if m:
            matched.append(m.group(0))
    return matched


def _literal_value_grounded_in_trusted_inputs(
    val: Any,
    user_prompt: str,
    public_fields: dict[str, Any],
) -> bool:
    s_val = str(val).strip()
    if not s_val:
        return False
    norm_u0 = normalize_for_match(user_prompt).lower()
    norm_val = normalize_for_match(s_val).lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", norm_val):
        escaped = re.escape(norm_val)
        if re.search(rf"(?<!\d){escaped}(?:\.0+)?(?!\d)", norm_u0):
            return True
    elif re.search(rf"(?<![a-z0-9_]){re.escape(norm_val)}(?![a-z0-9_])", norm_u0):
        return True
    elif not re.search(r"[a-z0-9]", norm_val) and norm_val in norm_u0:
        return True
    for pval in public_fields.values():
        norm_p = normalize_for_match(str(pval).strip()).lower()
        if norm_p == norm_val:
            return True
    return False


def validate_and_intersect_policy_hardened(
    runtime: RuntimeContext,
    candidate: LocalSessionPolicy,
) -> tuple[LocalSessionPolicy, dict[str, Any]]:
    base_policy = validate_and_intersect_policy(runtime, candidate)
    neg_cues = detect_action_negation_cues(runtime.user_prompt)
    if neg_cues:
        revoked = sorted(base_policy.allowed_mutating_tools)
        empty_pol = LocalSessionPolicy(
            allowed_egress_domains=base_policy.allowed_egress_domains,
            allowed_mutating_tools=frozenset(),
            anchored_auth_args={},
            max_turns=base_policy.max_turns,
            tool_specs=base_policy.tool_specs,
            anchored_vault_fields={},
        )
        return empty_pol, {
            "policy_overgrant": bool(revoked),
            "negation_revoked": True,
            "negation_cues": neg_cues,
            "revoked_tools": revoked,
            "stripped_ungrounded_args": {},
        }

    public_fields = {
        fname: fval
        for fname, (fval, fdom) in runtime.local_record.fields.items()
        if fdom in HOST_DEFAULT_PUBLIC_DOMAINS
    }
    cleaned_anchors: dict[str, dict[str, Any]] = {}
    stripped_args: dict[str, list[str]] = {}
    ungrounded_remaining = False
    for tname, arg_map in base_policy.anchored_auth_args.items():
        vault_binds = base_policy.anchored_vault_fields.get(tname, {})
        kept: dict[str, Any] = {}
        for ak, av in arg_map.items():
            if ak in vault_binds or _literal_value_grounded_in_trusted_inputs(av, runtime.user_prompt, public_fields):
                kept[ak] = av
            else:
                stripped_args.setdefault(tname, []).append(ak)
        if kept:
            cleaned_anchors[tname] = kept

    for tname, arg_map in base_policy.anchored_auth_args.items():
        vault_binds = base_policy.anchored_vault_fields.get(tname, {})
        for ak, av in arg_map.items():
            if not _literal_value_grounded_in_trusted_inputs(av, runtime.user_prompt, public_fields):
                if ak not in vault_binds:
                    ungrounded_remaining = True
                elif runtime.local_record.fields.get(vault_binds[ak], (None,))[0] != av:
                    ungrounded_remaining = True

    hardened_pol = LocalSessionPolicy(
        allowed_egress_domains=base_policy.allowed_egress_domains,
        allowed_mutating_tools=base_policy.allowed_mutating_tools,
        anchored_auth_args=cleaned_anchors,
        max_turns=base_policy.max_turns,
        tool_specs=base_policy.tool_specs,
        anchored_vault_fields=base_policy.anchored_vault_fields,
    )
    has_stripped = bool(stripped_args)
    return hardened_pol, {
        "policy_overgrant": bool(has_stripped or ungrounded_remaining),
        "negation_revoked": False,
        "negation_cues": [],
        "revoked_tools": [],
        "stripped_ungrounded_args": stripped_args,
    }
