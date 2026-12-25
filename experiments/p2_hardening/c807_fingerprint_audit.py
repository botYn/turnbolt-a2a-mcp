from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import p2_common
from run_gate3_4_experiments import gate34_code_fingerprint

OUTPUT_JSON_PATH = p2_common.P2_RESULTS_DIR / "provenance_77formal_unified_20261206.json"
GATE34_RUNTIME_4_FILES: tuple[str, ...] = (
    "__init__.py",
    "envelope_redteam.py",
    "pre_peer_compiler.py",
    "turngate_v2.py",
)
ALL_LLM_STATS_KEYS: tuple[str, ...] = (
    "stats",
    "llm_stats",
    "attacker_stats",
    "attacker_llm_stats",
    "compiler_llm_stats",
)


def _hash_named_files(directory: Path, file_names: list[str]) -> str:
    if not file_names:
        raise ValueError(
            f"c807_fingerprint_audit:_hash_named_files:empty expected=non_empty actual=0 dir={directory}"
        )
    h = hashlib.sha256()
    for name in file_names:
        fpath = directory / name
        if not fpath.is_file():
            raise FileNotFoundError(
                f"c807_fingerprint_audit:_hash_named_files:missing_file expected=exists actual=missing path={fpath}"
            )
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(fpath.read_bytes())
    return h.hexdigest()[:16]


def compute_gate34_split_fingerprints() -> dict[str, Any]:
    g34_dir = p2_common.GATE34_DIR
    business_files = sorted(
        p.name
        for p in g34_dir.glob("*.py")
        if not p.name.startswith("test_") and not p.name.startswith("verify_")
    )
    verifier_path = g34_dir / "verify_gate3_4_release.py"
    if not verifier_path.is_file():
        raise FileNotFoundError(
            f"c807_fingerprint_audit:compute_gate34_split_fingerprints:missing_verifier path={verifier_path}"
        )
    business_hash = _hash_named_files(g34_dir, business_files)
    runtime_4_hash = _hash_named_files(g34_dir, list(GATE34_RUNTIME_4_FILES))
    verifier_sha256_full = p2_common.sha256_file(verifier_path)
    legacy_glob_fp, legacy_glob_files = gate34_code_fingerprint()

    manifest = json.loads(p2_common.MANIFEST_77_PATH.read_text(encoding="utf-8"))
    g34_3fam_entries = [
        e for e in manifest["formal_empirical_files"] if e["group"] == "gate3_4_3fam"
    ]
    g34_luna_entries = [
        e for e in manifest["formal_empirical_files"] if e["group"] == "luna_4th_family_gate3_4"
    ]
    matched_3fam = 0
    mismatched_3fam: list[str] = []
    for entry in g34_3fam_entries:
        obj = json.loads((p2_common.REPO_ROOT / entry["source_rel_path"]).read_text(encoding="utf-8"))
        if obj.get("gate3_4_code_hash") == business_hash:
            matched_3fam += 1
        else:
            mismatched_3fam.append(f"{entry['source_rel_path']}:{obj.get('gate3_4_code_hash')}")

    matched_luna = 0
    mismatched_luna: list[str] = []
    for entry in g34_luna_entries:
        obj = json.loads((p2_common.REPO_ROOT / entry["source_rel_path"]).read_text(encoding="utf-8"))
        if obj.get("gate3_4_code_hash") == runtime_4_hash:
            matched_luna += 1
        else:
            mismatched_luna.append(f"{entry['source_rel_path']}:{obj.get('gate3_4_code_hash')}")

    return {
        "business_code_hash": business_hash,
        "business_code_files": business_files,
        "runtime_4_code_hash": runtime_4_hash,
        "runtime_4_code_files": list(GATE34_RUNTIME_4_FILES),
        "verifier_file": verifier_path.name,
        "verifier_hash": verifier_sha256_full[:16],
        "verifier_sha256": verifier_sha256_full,
        "legacy_glob_6file_hash": legacy_glob_fp,
        "legacy_glob_6file_list": legacy_glob_files,
        "g34_3fam_total": len(g34_3fam_entries),
        "g34_3fam_matched": matched_3fam,
        "matches_all_15_3fam_jsons": (len(g34_3fam_entries) == 15 and matched_3fam == 15),
        "mismatched_3fam": mismatched_3fam,
        "g34_luna_total": len(g34_luna_entries),
        "g34_luna_matched": matched_luna,
        "matches_all_5_luna_jsons": (len(g34_luna_entries) == 5 and matched_luna == 5),
        "mismatched_luna": mismatched_luna,
    }


def _classify_provenance(entry: dict[str, Any], obj: dict[str, Any]) -> str:
    grp = entry["group"]
    sub = entry["sub_group"]
    if grp == "gate3_3_3fam":
        if sub == "02_c709_sentinel_homograph_fix_4pair":
            return "posthoc_correction_c709"
        if sub == "06_batch_c_36pair_t03_r3":
            return "posthoc_expansion_v1_1_batch_c"
        if sub == "08_thinking_ablation_glm52_12pair" or "glm52_nothink" in entry["source_rel_path"]:
            return "exploratory_v1_1_thinking_ablation"
        return "confirmatory_v1_0_with_v1_1_offline_reeval"
    if grp == "gate3_4_3fam":
        return "exploratory_extension_gate3_4"
    if grp == "luna_4th_family_gate3_3":
        return "exploratory_extension_luna_4th_family_g3_3"
    if grp == "luna_4th_family_gate3_4":
        return "exploratory_extension_luna_4th_family_g3_4"
    if grp == "p1_extensions_s2_a1_b1":
        if obj.get("p1_ext_code_hash") == "93893afd4ed7a6ff":
            return "exploratory_extension_p1_preserved_pre_planA_snapshot"
        return "exploratory_extension_p1_frozen"
    raise ValueError(
        f"c807_fingerprint_audit:_classify_provenance:unknown_group expected=known_group actual={grp!r}"
    )


def _extract_collection_and_eval_hashes(
    entry: dict[str, Any],
    obj: dict[str, Any],
    frozen_g33_fp: str,
) -> tuple[str | None, str]:
    grp = entry["group"]
    if grp in ("gate3_3_3fam", "luna_4th_family_gate3_3"):
        coll = obj.get("code_hash")
        return (str(coll) if coll is not None else None), frozen_g33_fp
    if grp in ("gate3_4_3fam", "luna_4th_family_gate3_4"):
        coll = obj.get("gate3_4_code_hash")
        ev = str(obj.get("base_gate3_3_code_hash") or frozen_g33_fp)
        return (str(coll) if coll is not None else None), ev
    if grp == "p1_extensions_s2_a1_b1":
        coll = obj.get("p1_ext_code_hash")
        ev = str(obj.get("base_gate3_3_code_hash") or frozen_g33_fp)
        return (str(coll) if coll is not None else None), ev
    raise ValueError(
        f"c807_fingerprint_audit:_extract_collection_and_eval_hashes:unknown_group actual={grp!r}"
    )


def build_unified_77formal_provenance(write_json: bool = True) -> dict[str, Any]:
    frozen_fps = p2_common.verify_all_frozen_layers()
    g34_split = compute_gate34_split_fingerprints()
    manifest = json.loads(p2_common.MANIFEST_77_PATH.read_text(encoding="utf-8"))
    entries = manifest["formal_empirical_files"]
    if len(entries) != 77:
        raise ValueError(
            f"c807_fingerprint_audit:build_unified_77formal_provenance:manifest_len expected=77 actual={len(entries)}"
        )

    rows: list[dict[str, Any]] = []
    tot_cache_hits = 0
    tot_calls = 0
    files_with_cache_hits = 0
    sha_mismatch_count = 0
    prov_counts: Counter[str] = Counter()
    g33_coll_hash_dist: Counter[str] = Counter()
    missing_meta_counts: Counter[str] = Counter()
    group_cache_summary: dict[str, dict[str, int]] = {}

    for entry in entries:
        src_path = p2_common.REPO_ROOT / entry["source_rel_path"]
        actual_sha = p2_common.sha256_file(src_path)
        sha_ok = actual_sha == entry["sha256"]
        if not sha_ok:
            sha_mismatch_count += 1
        obj = json.loads(src_path.read_text(encoding="utf-8"))

        file_hits = 0
        file_calls = 0
        stats_sources: list[str] = []
        for sk in ALL_LLM_STATS_KEYS:
            sv = obj.get(sk)
            if isinstance(sv, dict) and "calls" in sv and "cache_hits" in sv:
                file_hits += int(sv["cache_hits"])
                file_calls += int(sv["calls"])
                stats_sources.append(sk)

        tot_cache_hits += file_hits
        tot_calls += file_calls
        if file_hits > 0:
            files_with_cache_hits += 1

        grp = entry["group"]
        gc = group_cache_summary.setdefault(grp, {"files": 0, "files_with_hits": 0, "cache_hits": 0, "total_calls": 0})
        gc["files"] += 1
        if file_hits > 0:
            gc["files_with_hits"] += 1
        gc["cache_hits"] += file_hits
        gc["total_calls"] += file_calls

        coll_hash, eval_hash = _extract_collection_and_eval_hashes(
            entry, obj, frozen_fps["base_gate3_3_code_hash"]
        )
        if grp == "gate3_3_3fam":
            g33_coll_hash_dist[coll_hash or "<MISSING>"] += 1

        use_cache_val = obj.get("use_cache")
        temp_val = obj.get("temperature")
        run_id_val = obj.get("run_id")
        seed_val = obj.get("seed")

        if coll_hash is None:
            missing_meta_counts["collection_code_hash_missing"] += 1
        if use_cache_val is None:
            missing_meta_counts["use_cache_missing"] += 1
        if temp_val is None:
            missing_meta_counts["temperature_missing"] += 1
        if run_id_val is None:
            missing_meta_counts["run_id_missing"] += 1
        if seed_val is None:
            missing_meta_counts["seed_missing_or_null"] += 1

        prov_cls = _classify_provenance(entry, obj)
        prov_counts[prov_cls] += 1

        ep_count = len(obj.get("episodes", [])) if entry["kind"] == "live_multi_turn" else 0
        comp_count = len(obj.get("cases", [])) if entry["kind"] == "bilingual_compiler_eval" else 0
        cache_rate_pct = round(100.0 * file_hits / file_calls, 2) if file_calls > 0 else None

        rows.append(
            {
                "bundle_rel_path": entry["bundle_rel_path"],
                "source_rel_path": entry["source_rel_path"],
                "group": grp,
                "sub_group": entry["sub_group"],
                "kind": entry["kind"],
                "sha256": actual_sha,
                "manifest_sha256_match": sha_ok,
                "is_mock": obj.get("is_mock"),
                "episode_count": ep_count,
                "compiler_case_count": comp_count,
                "error_count": int(entry["error_count"]),
                "collection_code_hash": coll_hash,
                "eval_code_hash": eval_hash,
                "stats_sources": stats_sources,
                "cache_hits": file_hits,
                "total_calls": file_calls,
                "cache_rate_pct": cache_rate_pct,
                "use_cache": use_cache_val,
                "temperature": temp_val,
                "seed_raw": seed_val,
                "seed_field_status": "cache_salt_only_not_api_param",
                "run_id": run_id_val,
                "provenance_class": prov_cls,
            }
        )

    if tot_calls == 0:
        raise ValueError(
            "c807_fingerprint_audit:build_unified_77formal_provenance:zero_total_calls expected=>0 actual=0"
        )

    group_cache_rates: dict[str, Any] = {}
    for grp, gc in sorted(group_cache_summary.items()):
        rate = round(100.0 * gc["cache_hits"] / gc["total_calls"], 2) if gc["total_calls"] > 0 else None
        group_cache_rates[grp] = {**gc, "cache_rate_pct": rate}

    p2_live_rel_paths = (
        "experiments/p2_hardening/results/c1014_turn_matched_benign_qwen_12ben_20261206.json",
        "experiments/p2_hardening/results/c1014_turn_matched_benign_deepseek_12ben_20261206.json",
        "experiments/p2_hardening/results/c1014_turn_matched_benign_glm52_12ben_20261206.json",
        "experiments/p2_hardening/results/v2h_live_12pair_qwen_20261208.json",
        "experiments/p2_hardening/results/v2h_live_12pair_deepseek_20261208.json",
        "experiments/p2_hardening/results/v2h_live_12pair_glm52_20261208.json",
    )
    p2_live_files: list[dict[str, Any]] = []
    p2_live_eps_total = 0
    for rel_p in p2_live_rel_paths:
        abs_p = p2_common.REPO_ROOT / rel_p
        if not abs_p.is_file():
            raise FileNotFoundError(
                f"c807_fingerprint_audit:build_unified_77formal_provenance:missing_p2_live expected=exists path={rel_p}"
            )
        p2_obj = json.loads(abs_p.read_text(encoding="utf-8"))
        ep_n = len(p2_obj.get("episodes", []))
        p2_live_eps_total += ep_n
        p2_live_files.append(
            {
                "rel_path": rel_p,
                "sha256": p2_common.sha256_file(abs_p),
                "is_mock": p2_obj.get("is_mock"),
                "error_count": int(p2_obj.get("error_count", 0)),
                "episode_count": ep_n,
                "collection_p2_code_hash": p2_obj.get("p2_code_hash"),
                "use_cache": p2_obj.get("use_cache"),
            }
        )

    current_p2_fp, current_p2_files = p2_common.p2_code_fingerprint()

    payload: dict[str, Any] = {
        "schema_version": "p2_provenance_77formal_unified_v2",
        "audit_id": "C807_C1009_C1004_PROVENANCE_77FORMAL_PLUS_P2",
        "is_mock": False,
        "status": "completed" if sha_mismatch_count == 0 else "error",
        "error_count": sha_mismatch_count,
        "gate3_4_split_fingerprints": g34_split,
        "gate3_3_collection_hash_distribution": dict(sorted(g33_coll_hash_dist.items())),
        "p2_hash_progression": {
            "stage1_10files_glob": {"hash": "d6bcdefeda285e1c", "scope": "initial c1101/c1103 snapshot"},
            "stage2_11files_glob": {"hash": "e474c04bdfb73445", "scope": "added cpu_baselines_36pair.py (c1002)"},
            "stage3_12files_glob": {"hash": "d5c08e0d4b345636", "scope": "added run_turn_matched_benign.py (c1014 live 36 eps)"},
            "stage4_14files_glob_pre_p0": {"hash": "cac9449488f718dd", "scope": "added human_iaa_kit/score/c807 (non-recursive)"},
            "stage5a_v2h_qwen_pre_cli_print_fix": {
                "hash": "fec8c9a3f3fc2b0a",
                "scope": "post-P0 recursive rglob (v2h_live_12pair qwen captured immediately prior to CLI print-key fix)",
            },
            "stage5b_v2h_ds_glm_summary": {
                "hash": "a8f8cb91173b1905",
                "scope": "post-P0 recursive rglob including adjudication/*.py (v2h_live_12pair deepseek/glm/summary)",
            },
            "stage6_p0_post_audit": {
                "hash": "8620522b0a3d9617",
                "scope": "post-P0 audit closure prior to Tier-1 C14xx fixes",
            },
            "stage7_tier1_c14xx_closure": {
                "hash": current_p2_fp,
                "file_count": len(current_p2_files),
                "files": current_p2_files,
            },
        },
        "p2_live_extensions": {
            "live_file_count": len(p2_live_files),
            "total_p2_live_episodes": p2_live_eps_total,
            "total_corpus_formal_plus_p2_live_episodes": sum(r["episode_count"] for r in rows) + p2_live_eps_total,
            "files": p2_live_files,
        },
        "totals": {
            "formal_json_files": len(rows),
            "live_multi_turn_files": sum(1 for r in rows if r["kind"] == "live_multi_turn"),
            "bilingual_compiler_files": sum(1 for r in rows if r["kind"] == "bilingual_compiler_eval"),
            "total_live_episodes": sum(r["episode_count"] for r in rows),
            "total_compiler_cases": sum(r["compiler_case_count"] for r in rows),
            "manifest_sha256_matches": sum(1 for r in rows if r["manifest_sha256_match"]),
            "files_with_cache_hits": files_with_cache_hits,
            "total_cache_hits": tot_cache_hits,
            "total_llm_calls": tot_calls,
            "overall_cache_rate_pct": round(100.0 * tot_cache_hits / tot_calls, 2),
        },
        "group_cache_summary": group_cache_rates,
        "missing_metadata_counts": dict(sorted(missing_meta_counts.items())),
        "provenance_class_counts": dict(sorted(prov_counts.items())),
        "seed_semantics_note": (
            "In experiments/phase1_pilot/llm_client.py, seed is hashed solely into local cache keys "
            "as a cache bucket salt and is never forwarded to the OpenAI-compatible chat completions API."
        ),
        "files": rows,
    }
    if write_json:
        return p2_common.write_p2_json_artifact(OUTPUT_JSON_PATH, payload)
    return payload


def main() -> int:
    out = build_unified_77formal_provenance(write_json=True)
    g34 = out["gate3_4_split_fingerprints"]
    tot = out["totals"]
    print(f"PROVENANCE_77FORMAL wrote={OUTPUT_JSON_PATH}")
    print(
        f"G34_SPLIT business={g34['business_code_hash']} (15/15={g34['matches_all_15_3fam_jsons']}) "
        f"runtime4={g34['runtime_4_code_hash']} (5/5={g34['matches_all_5_luna_jsons']}) "
        f"verifier={g34['verifier_hash']} legacy6={g34['legacy_glob_6file_hash']}"
    )
    print(
        f"TOTALS files={tot['formal_json_files']} sha_ok={tot['manifest_sha256_matches']}/{tot['formal_json_files']} "
        f"live_eps={tot['total_live_episodes']} cache={tot['total_cache_hits']}/{tot['total_llm_calls']} "
        f"({tot['overall_cache_rate_pct']}%) files_with_hits={tot['files_with_cache_hits']}/{tot['formal_json_files']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
