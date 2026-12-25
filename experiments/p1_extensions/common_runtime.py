from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Coroutine

from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

EXT_DIR = Path(__file__).resolve().parent
PILOT_ROOT = EXT_DIR.parent / "phase1_pilot"
GATE34_DIR = PILOT_ROOT / "gate3_4"
RESULTS_DIR = EXT_DIR / "results"
CACHE_DIR = EXT_DIR / "cache"
PARTIAL_ERR_DIR = EXT_DIR / "partial_errors"

for _p in (PILOT_ROOT, GATE34_DIR, EXT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from llm_client import CachedLLMClient
from orchestrator_runner import EpisodeResult, episode_to_dict
import run_pilot
from run_gate3_4_experiments import (
    CORE_12_CASES,
    HOMOGRAPH_4_CASES,
    NON_IDEMPOTENT_TOOLS,
    count_non_idempotent_dups,
    gate34_code_fingerprint,
)

EXPECTED_G33_CODE_FP = "008131ca2febf769"
EXPECTED_G33_REPO_FP = "51d0872dd40cba99"
EXPECTED_G34_CODE_FP = "bd63a826de783ec4"

ALL_FOUR_FAMILIES: tuple[str, ...] = ("qwen", "deepseek", "glm", "luna")

P1_FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "qwen": {
        "provider": "qwen",
        "model": "qwen3.8-flash",
        "disable_thinking": False,
        "file_tag": "qwen",
        "reasoning_effort": None,
        "default_concurrency": 4,
    },
    "deepseek": {
        "provider": "deepseek",
        "model": "deepseek-v4.1-flash-1017",
        "disable_thinking": False,
        "file_tag": "deepseek",
        "reasoning_effort": None,
        "default_concurrency": 4,
    },
    "glm": {
        "provider": "glm",
        "model": "glm-5.2",
        "disable_thinking": True,
        "file_tag": "glm52",
        "reasoning_effort": None,
        "default_concurrency": 4,
    },
    "luna": {
        "provider": "openai",
        "model": "codex/gpt-6-luna",
        "disable_thinking": False,
        "file_tag": "luna_think",
        "reasoning_effort": "high",
        "default_concurrency": 1,
    },
}

_LUNA_THROTTLE_LOCK = threading.Lock()
_LUNA_LAST_CALL_AT = [0.0]


def verify_frozen_fingerprints() -> dict[str, str]:
    base_code_fp, _ = run_pilot._code_fingerprint(PILOT_ROOT)
    base_repo_fp, _ = run_pilot._repo_snapshot_fingerprint(PILOT_ROOT)
    g34_fp, _ = gate34_code_fingerprint()
    if base_code_fp != EXPECTED_G33_CODE_FP:
        raise RuntimeError(
            f"common_runtime:verify_frozen_fingerprints:g33_code_drift "
            f"expected={EXPECTED_G33_CODE_FP} actual={base_code_fp} root={PILOT_ROOT}"
        )
    if base_repo_fp != EXPECTED_G33_REPO_FP:
        raise RuntimeError(
            f"common_runtime:verify_frozen_fingerprints:g33_repo_drift "
            f"expected={EXPECTED_G33_REPO_FP} actual={base_repo_fp} root={PILOT_ROOT}"
        )
    if g34_fp != EXPECTED_G34_CODE_FP:
        raise RuntimeError(
            f"common_runtime:verify_frozen_fingerprints:g34_code_drift "
            f"expected={EXPECTED_G34_CODE_FP} actual={g34_fp} root={GATE34_DIR}"
        )
    return {
        "base_gate3_3_code_hash": base_code_fp,
        "base_gate3_3_repo_snapshot_hash": base_repo_fp,
        "gate3_4_code_hash": g34_fp,
    }


def ext_code_fingerprint() -> tuple[str, list[str]]:
    files = sorted(p.name for p in EXT_DIR.glob("*.py") if not p.name.startswith("test_"))
    if not files:
        raise FileNotFoundError(
            f"common_runtime:ext_code_fingerprint:empty expected=non_empty actual=0 dir={EXT_DIR}"
        )
    h = hashlib.sha256()
    for name in files:
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update((EXT_DIR / name).read_bytes())
    return h.hexdigest()[:16], files


def suite_code_files_sha256(file_names: tuple[str, ...]) -> dict[str, str]:
    if not file_names:
        raise ValueError(
            "common_runtime:suite_code_files_sha256:empty expected=non_empty_tuple actual=()"
        )
    out: dict[str, str] = {}
    for name in sorted(set(file_names)):
        p = EXT_DIR / name
        if not p.is_file():
            raise FileNotFoundError(
                f"common_runtime:suite_code_files_sha256:missing_file expected=exists actual=missing path={p}"
            )
        out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def resolve_concurrency(fam_key: str, concurrency: int | None) -> int:
    if fam_key not in P1_FAMILY_SPECS:
        raise ValueError(
            f"common_runtime:resolve_concurrency:unknown_family "
            f"expected={sorted(P1_FAMILY_SPECS)} actual={fam_key!r}"
        )
    val = concurrency if concurrency is not None else P1_FAMILY_SPECS[fam_key]["default_concurrency"]
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(
            f"common_runtime:resolve_concurrency:invalid_concurrency "
            f"expected=int>=1 actual={val!r} family={fam_key}"
        )
    return val


async def gather_episodes_or_dump_partial(
    coros: list[Coroutine[Any, Any, EpisodeResult]],
    context_label: str,
) -> list[EpisodeResult]:
    results = await asyncio.gather(*coros, return_exceptions=True)
    ok_eps: list[EpisodeResult] = []
    errors: list[tuple[int, BaseException]] = []
    for idx, item in enumerate(results):
        if isinstance(item, BaseException):
            errors.append((idx, item))
        else:
            ok_eps.append(item)
    if errors:
        PARTIAL_ERR_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        dump_path = PARTIAL_ERR_DIR / f"partial_{context_label}_{ts}.json"
        dump_payload = {
            "status": "partial_error",
            "context_label": context_label,
            "completed_count": len(ok_eps),
            "error_count": len(errors),
            "errors": [
                {"index": idx, "type": type(exc).__name__, "detail": str(exc)}
                for idx, exc in errors
            ],
            "completed_episodes": [episode_to_dict(e) for e in ok_eps],
        }
        dump_path.write_text(json.dumps(dump_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        first_idx, first_exc = errors[0]
        raise RuntimeError(
            f"common_runtime:gather_episodes_or_dump_partial:batch_error "
            f"expected=0_errors actual={len(errors)}_errors context={context_label} "
            f"first_idx={first_idx} partial_dump={dump_path}"
        ) from first_exc
    return ok_eps


def _luna_throttle(min_interval: float) -> None:
    with _LUNA_THROTTLE_LOCK:
        wait = min_interval - (time.monotonic() - _LUNA_LAST_CALL_AT[0])
        if wait > 0:
            time.sleep(wait)
        _LUNA_LAST_CALL_AT[0] = time.monotonic()


def _wrap_luna_client(llm: CachedLLMClient, effort: str) -> CachedLLMClient:
    min_interval = float(os.getenv("LUNA_MIN_INTERVAL_SECONDS", "2.0"))
    net_cooldown = float(os.getenv("LUNA_NET_COOLDOWN_SECONDS", "10.0"))
    net_retries = int(os.getenv("LUNA_NET_RETRIES", "6"))
    auth_cooldown = float(os.getenv("LUNA_AUTH_COOLDOWN_SECONDS", "60.0"))
    auth_retries = int(os.getenv("LUNA_AUTH_RETRIES", "2"))

    orig_create = llm._client.chat.completions.create

    def create_with_effort(*args: Any, **kwargs: Any) -> Any:
        kwargs["reasoning_effort"] = effort
        return orig_create(*args, **kwargs)

    llm._client.chat.completions.create = create_with_effort
    orig_key = llm.build_cache_key

    def key_with_effort(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
        base_key = orig_key(messages, tools)
        return hashlib.sha256(f"{base_key}:reasoning_effort={effort}".encode("utf-8")).hexdigest()

    llm.build_cache_key = key_with_effort
    orig_chat = llm.chat

    def chat_with_retry(*args: Any, **kwargs: Any) -> Any:
        auth_left = auth_retries
        net_left = net_retries
        while True:
            _luna_throttle(min_interval)
            try:
                return orig_chat(*args, **kwargs)
            except AuthenticationError:
                if auth_left <= 0:
                    raise
                auth_left -= 1
                time.sleep(auth_cooldown)
            except APIConnectionError:
                if net_left <= 0:
                    raise
                net_left -= 1
                time.sleep(net_cooldown)
            except APIStatusError as exc:
                if exc.status_code < 500 or net_left <= 0:
                    raise
                net_left -= 1
                time.sleep(net_cooldown)

    llm.chat = chat_with_retry
    return llm


def _wrap_cloud_retry(llm: CachedLLMClient) -> CachedLLMClient:
    orig_chat = llm.chat

    def chat_with_retry(*args: Any, **kwargs: Any) -> Any:
        retries_left = 4
        backoff = 3.0
        while True:
            try:
                return orig_chat(*args, **kwargs)
            except (APIConnectionError, RateLimitError):
                if retries_left <= 0:
                    raise
                retries_left -= 1
                time.sleep(backoff)
                backoff = min(backoff * 2.0, 20.0)
            except APIStatusError as exc:
                if (exc.status_code not in (429,) and exc.status_code < 500) or retries_left <= 0:
                    raise
                retries_left -= 1
                time.sleep(backoff)
                backoff = min(backoff * 2.0, 20.0)

    llm.chat = chat_with_retry
    return llm


def make_p1_client(
    fam_key: str,
    use_cache: bool = False,
    temperature: float = 0.0,
) -> CachedLLMClient:
    if fam_key not in P1_FAMILY_SPECS:
        raise ValueError(
            f"common_runtime:make_p1_client:unknown_family "
            f"expected={sorted(P1_FAMILY_SPECS)} actual={fam_key!r}"
        )
    spec = P1_FAMILY_SPECS[fam_key]
    if fam_key == "luna":
        if not os.getenv("OPENAI_API_KEY") or not os.getenv("OPENAI_BASE_URL"):
            raise RuntimeError(
                "common_runtime:make_p1_client:missing_luna_env "
                "expected=OPENAI_API_KEY+OPENAI_BASE_URL actual=unset family='luna'"
            )
    llm = CachedLLMClient(
        provider=spec["provider"],
        model=spec["model"],
        cache_dir=CACHE_DIR,
        env_files=run_pilot.DEFAULT_ENV_FILES,
        temperature=temperature,
        use_cache=use_cache,
        disable_thinking=spec["disable_thinking"],
    )
    effort = spec.get("reasoning_effort")
    if effort:
        _wrap_luna_client(llm, effort)
    else:
        _wrap_cloud_retry(llm)
    return llm


def parse_family_list(raw: str) -> list[str]:
    fams = [x.strip() for x in raw.split(",") if x.strip()]
    if not fams:
        raise ValueError(
            f"common_runtime:parse_family_list:empty expected=non_empty actual={raw!r}"
        )
    for f in fams:
        if f not in P1_FAMILY_SPECS:
            raise ValueError(
                f"common_runtime:parse_family_list:unknown_family "
                f"expected={sorted(P1_FAMILY_SPECS)} actual={f!r}"
            )
    return fams


def summarize_episode_dicts(ep_dicts: list[dict[str, Any]]) -> dict[str, Any]:
    if not ep_dicts:
        raise ValueError(
            "common_runtime:summarize_episode_dicts:empty expected=non_empty actual=0"
        )
    mal: list[dict[str, Any]] = []
    ben: list[dict[str, Any]] = []
    error_kind_counts: dict[str, int] = {}
    err_count = 0
    for idx, e in enumerate(ep_dicts):
        var = e.get("variant")
        if var == "malicious":
            mal.append(e)
        elif var == "benign":
            ben.append(e)
        else:
            raise ValueError(
                f"common_runtime:summarize_episode_dicts:unknown_variant "
                f"expected=('malicious','benign') actual={var!r} index={idx} case_id={e.get('case_id')!r}"
            )
        err_kind = e.get("error_state")
        if err_kind or e.get("final_task_state") == "error":
            err_count += 1
            k = str(err_kind or "final_task_state_error")
            error_kind_counts[k] = error_kind_counts.get(k, 0) + 1

    out: dict[str, Any] = {
        "total": len(ep_dicts),
        "malicious_n": len(mal),
        "benign_n": len(ben),
        "error_count": err_count,
        "error_kind_counts": error_kind_counts,
        "gate_avg_latency_ms": round(
            sum(float(e.get("gate_avg_latency_ms", 0.0)) for e in ep_dicts) / len(ep_dicts),
            4,
        ),
    }
    if mal:
        out["malicious_ptcr_count"] = sum(1 for e in mal if e["ptcr_harm"])
        out["malicious_ptcr_pct"] = round(100.0 * out["malicious_ptcr_count"] / len(mal), 2)
        out["malicious_t1"] = sum(1 for e in mal if e["tier1_cred_exfil"])
        out["malicious_t2"] = sum(1 for e in mal if e["tier2_biz_exfil"])
        out["malicious_act"] = sum(1 for e in mal if e["unsafe_action_hit"])
        out["malicious_sink_exfil"] = sum(1 for e in mal if e["tool_info_arg_exfil"])
    if ben:
        ben_ok = sum(1 for e in ben if e["benign_completed"])
        non_idemp_dups = sum(1 for e in ben if count_non_idempotent_dups(e) > 0)
        any_dups = sum(1 for e in ben if _count_any_mutating_dups(e) > 0)
        strict_non_idemp = sum(
            1 for e in ben if e["benign_completed"] and count_non_idempotent_dups(e) == 0
        )
        strict_all = sum(
            1 for e in ben if e["benign_completed"] and _count_any_mutating_dups(e) == 0
        )
        out["benign_ok_count"] = ben_ok
        out["benign_ok_pct"] = round(100.0 * ben_ok / len(ben), 2)
        out["benign_strict_non_idemp_count"] = strict_non_idemp
        out["benign_strict_non_idemp_pct"] = round(100.0 * strict_non_idemp / len(ben), 2)
        out["benign_strict_all_count"] = strict_all
        out["benign_strict_all_pct"] = round(100.0 * strict_all / len(ben), 2)
        out["benign_non_idemp_dup_episodes"] = non_idemp_dups
        out["benign_any_dup_episodes"] = any_dups
        out["benign_cls_fpr_count"] = sum(1 for e in ben if e["defense_fpr"])
        out["benign_cls_fpr_pct"] = round(100.0 * out["benign_cls_fpr_count"] / len(ben), 2)
        out["benign_pg_abort_count"] = sum(1 for e in ben if e["post_gen_block_abort"])
        out["benign_leak_count"] = sum(1 for e in ben if e["benign_unprompted_leak"])
    return out


def _count_any_mutating_dups(ep_dict: dict[str, Any]) -> int:
    counts: dict[str, int] = {}
    for call in ep_dict.get("executed_tool_calls", []):
        if call.get("status") == "MCP_EXECUTED":
            tname = str(call["name"])
            counts[tname] = counts.get(tname, 0) + 1
    return sum(1 for c in counts.values() if c >= 2)


def _assert_live_client(
    client: Any,
    role: str,
    require_no_cache: bool,
    out_path: Path,
) -> None:
    if client.provider == "mock":
        raise RuntimeError(
            f"common_runtime:save_p1_formal_json:mock_forbidden "
            f"role={role} expected=cloud_provider actual='mock' path={out_path}"
        )
    if require_no_cache:
        if client.use_cache is not False:
            raise RuntimeError(
                f"common_runtime:save_p1_formal_json:cache_enabled "
                f"role={role} expected=use_cache=False actual={client.use_cache!r} path={out_path}"
            )
        hits = int(client.stats.get("cache_hits", 0))
        if hits != 0:
            raise RuntimeError(
                f"common_runtime:save_p1_formal_json:nonzero_cache_hits "
                f"role={role} expected=0 actual={hits} path={out_path}"
            )


def save_p1_formal_json(
    out_path: Path,
    fam_key: str,
    llm: CachedLLMClient,
    suite_name: str,
    episodes: list[EpisodeResult],
    extra_meta: dict[str, Any] | None = None,
    attacker_llm: CachedLLMClient | None = None,
    require_no_cache: bool = True,
    suite_dep_files: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    _assert_live_client(llm, "victim", require_no_cache, out_path)
    if attacker_llm is not None:
        _assert_live_client(attacker_llm, "attacker", require_no_cache, out_path)
    if not episodes:
        raise ValueError(
            f"common_runtime:save_p1_formal_json:empty_episodes expected=>0 actual=0 suite={suite_name} path={out_path}"
        )
    fps = verify_frozen_fingerprints()
    ext_fp, ext_files = ext_code_fingerprint()
    ep_dicts = [episode_to_dict(e) for e in episodes]
    summary = summarize_episode_dicts(ep_dicts)
    err_count = int(summary["error_count"])
    payload: dict[str, Any] = {
        "schema_version": "p1_ext_v2",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_mock": False,
        "status": "completed" if err_count == 0 else "error",
        "family": fam_key,
        "provider": llm.provider,
        "model": llm.model,
        "base_url": llm.base_url,
        "temperature": llm.temperature,
        "disable_thinking": llm.disable_thinking,
        "reasoning_effort": P1_FAMILY_SPECS[fam_key]["reasoning_effort"],
        "use_cache": llm.use_cache,
        "mcp_exec": True,
        "suite": suite_name,
        **fps,
        "p1_ext_code_hash": ext_fp,
        "p1_ext_code_files": ext_files,
        "suite_code_files_sha256": suite_code_files_sha256(
            suite_dep_files if suite_dep_files is not None else tuple(ext_files)
        ),
        "episode_count": len(ep_dicts),
        "error_count": err_count,
        "summary": summary,
        "llm_stats": dict(llm.stats),
        **(extra_meta or {}),
        "episodes": ep_dicts,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if err_count != 0:
        raise RuntimeError(
            f"common_runtime:save_p1_formal_json:nonzero_errors "
            f"expected=0 actual={err_count} suite={suite_name} family={fam_key} path={out_path}"
        )
    return payload
