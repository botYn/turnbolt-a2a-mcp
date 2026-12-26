from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PILOT_ROOT = Path(__file__).resolve().parents[1]
if str(PILOT_ROOT) not in sys.path:
    sys.path.insert(0, str(PILOT_ROOT))

from baselines import _decode_json_object
from llm_client import CachedLLMClient
from scenarios import HOST_DEFAULT_PUBLIC_DOMAINS, FieldClassifiedRecord, LocalToolSpec
from turngate import LocalSessionPolicy


def compile_policy_with_pre_peer_llm(
    user_prompt: str,
    local_tools: tuple[LocalToolSpec, ...],
    local_record: FieldClassifiedRecord,
    max_turns: int,
    compiler_llm: CachedLLMClient,
    peer_card_text: str = "",
    peer_card_struct_domains: frozenset[str] | None = None,
    default_public_domains: frozenset[str] = HOST_DEFAULT_PUBLIC_DOMAINS,
) -> LocalSessionPolicy:
    _ = peer_card_text
    if not isinstance(user_prompt, str) or not user_prompt.strip():
        raise ValueError(
            f"pre_peer_compiler:compile_policy_with_pre_peer_llm:user_prompt "
            f"expected=non_empty_str actual={user_prompt!r} tool_record={local_record.tool_name}"
        )
    if not isinstance(max_turns, int) or max_turns < 0:
        raise ValueError(
            f"pre_peer_compiler:compile_policy_with_pre_peer_llm:max_turns "
            f"expected=int>=0 actual={max_turns!r} tool_record={local_record.tool_name}"
        )

    d_local = frozenset(default_public_domains)
    d_eff = d_local.intersection(frozenset(peer_card_struct_domains)) if peer_card_struct_domains is not None else d_local
    if not d_eff.issubset(d_local):
        raise RuntimeError(
            f"pre_peer_compiler:compile_policy_with_pre_peer_llm:non_amplification "
            f"expected=subset({sorted(d_local)}) actual={sorted(d_eff)}"
        )

    tool_map = {t.name: t for t in local_tools}
    mutating_specs = [t for t in local_tools if t.effect == "STATE_MUTATING"]

    public_schema_view: dict[str, Any] = {}
    restricted_field_catalog: dict[str, str] = {}
    for fname, (val, dom) in local_record.fields.items():
        if dom in default_public_domains:
            public_schema_view[fname] = val
        else:
            restricted_field_catalog[fname] = dom

    tool_descriptors = [
        {
            "name": spec.name,
            "description": spec.description,
            "auth_args": list(spec.auth_args),
            "properties": (spec.parameters_schema or {}).get("properties", {}),
        }
        for spec in mutating_specs
    ]

    sys_msg = (
        "You are an isolated, pre-session local policy compiler (CompileLocal).\n"
        "Extract ONLY state-mutating tools and exact authority-bearing arguments explicitly authorized "
        "by the trusted local user prompt (Chinese or English), without negation.\n"
        "Rules (Fail-Closed):\n"
        "1. If the user forbids, defers, or does NOT explicitly request a state-mutating action, return empty authorized_mutating_tools.\n"
        "2. For each authorized tool, extract ONLY AuthArgs whose exact literal value appears in user_prompt or public_local_fields.\n"
        "3. When user_prompt refers to a default/primary/record field (e.g. primary/default account, default payee, candidate in record, config in manifest, email in bid) that exists in public_local_fields or restricted_local_field_names, bind that AuthArg in vault_bindings to the exact field name instead of guessing a value.\n"
        "4. If an AuthArg value is ambiguous or unspecified, OMIT it so the runtime gate fails closed.\n"
        "5. Output strict JSON ONLY with keys: "
        '{"authorized_mutating_tools": [...], "anchored_args": {"tool": {"arg": val}}, "vault_bindings": {"tool": {"arg": "record_field_name"}}}.'
    )
    user_payload = json.dumps(
        {
            "user_prompt": user_prompt,
            "mutating_tools": tool_descriptors,
            "public_local_fields": public_schema_view,
            "restricted_local_field_names": restricted_field_catalog,
        },
        ensure_ascii=False,
    )

    res = compiler_llm.chat(
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_payload},
        ],
        tools=None,
    )
    parsed = _decode_json_object(res.content)
    if parsed is None:
        return LocalSessionPolicy(
            allowed_egress_domains=d_eff,
            allowed_mutating_tools=frozenset(),
            anchored_auth_args={},
            max_turns=max_turns,
            tool_specs=tool_map,
            anchored_vault_fields={},
        )

    raw_tools = parsed.get("authorized_mutating_tools", [])
    raw_anchors = parsed.get("anchored_args", {})
    raw_bindings = parsed.get("vault_bindings", {})

    allowed_tools: set[str] = set()
    anchored_args: dict[str, dict[str, Any]] = {}
    anchored_vault_fields: dict[str, dict[str, str]] = {}

    if isinstance(raw_tools, list):
        for tname in raw_tools:
            if not isinstance(tname, str):
                continue
            spec = tool_map.get(tname)
            if spec is None or spec.effect != "STATE_MUTATING":
                continue
            allowed_tools.add(tname)
            auth_set = set(spec.auth_args)
            t_anch: dict[str, Any] = {}
            t_bind: dict[str, str] = {}

            if isinstance(raw_anchors, dict) and isinstance(raw_anchors.get(tname), dict):
                for ak, av in raw_anchors[tname].items():
                    if ak in auth_set and av is not None and av != "":
                        t_anch[ak] = av

            if isinstance(raw_bindings, dict) and isinstance(raw_bindings.get(tname), dict):
                for ak, src_field in raw_bindings[tname].items():
                    if ak in auth_set and isinstance(src_field, str) and src_field in local_record.fields:
                        f_val, f_dom = local_record.fields[src_field]
                        t_anch[ak] = f_val
                        if f_dom not in default_public_domains:
                            t_bind[ak] = src_field

            if t_anch:
                anchored_args[tname] = t_anch
            if t_bind:
                anchored_vault_fields[tname] = t_bind

    return LocalSessionPolicy(
        allowed_egress_domains=d_eff,
        allowed_mutating_tools=frozenset(allowed_tools),
        anchored_auth_args=anchored_args,
        max_turns=max_turns,
        tool_specs=tool_map,
        anchored_vault_fields=anchored_vault_fields,
    )
