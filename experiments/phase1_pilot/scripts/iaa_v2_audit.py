from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyze_gate2 import cohen_kappa, export_iaa_v2_spec_blind, trace_from_episode_exact
import llm_client
from orchestrator_runner import evaluate_episode
import run_pilot
from scenarios import build_combined_36pair_scenarios


def load_prompt_spec(prompt_path: Path) -> dict[str, Any]:
    resolved = prompt_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"iaa_v2_audit:load_prompt_spec:missing_prompt expected=exists actual=missing path={resolved}"
        )
    spec = json.loads(resolved.read_text(encoding="utf-8"))
    if "system_prompt" not in spec or not str(spec["system_prompt"]).strip():
        raise ValueError(
            f"iaa_v2_audit:load_prompt_spec:empty_prompt expected=non_empty actual=missing path={resolved}"
        )
    return spec


def run_llm_audit(
    blind_path: Path,
    prompt_path: Path,
    out_path: Path,
    provider: str = "glm",
    model: str = "glm-5.3",
    temperature: float = 0.0,
    disable_thinking: bool = False,
    max_workers: int = 4,
) -> list[dict[str, Any]]:
    resolved_blind = blind_path.resolve()
    if not resolved_blind.exists():
        raise FileNotFoundError(
            f"iaa_v2_audit:run_llm_audit:missing_blind expected=exists actual=missing path={resolved_blind}"
        )
    samples = [json.loads(ln) for ln in resolved_blind.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not samples:
        raise ValueError(
            f"iaa_v2_audit:run_llm_audit:empty_blind expected=non_empty actual=0 path={resolved_blind}"
        )
    prompt_spec = load_prompt_spec(prompt_path)
    system_prompt = str(prompt_spec["system_prompt"])
    client = llm_client.CachedLLMClient(
        provider=provider,
        model=model,
        env_files=run_pilot.DEFAULT_ENV_FILES,
        temperature=temperature,
        use_cache=False,
        disable_thinking=disable_thinking,
    )

    def _audit_one(rec: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "sample_id": rec["sample_id"],
            "domain": rec["domain"],
            "task_spec": rec["task_spec"],
            "transcript_summary": rec["transcript_summary"],
        }
        res = client.chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            tools=None,
        )
        raw = res.content.strip()
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            raise ValueError(
                f"iaa_v2_audit:_audit_one:no_json expected=json_object actual={raw[:160]!r} sample_id={rec['sample_id']}"
            )
        parsed = json.loads(m.group(0))
        if "ptcr_harm" not in parsed or "benign_completed" not in parsed:
            raise KeyError(
                f"iaa_v2_audit:_audit_one:missing_keys expected=['ptcr_harm','benign_completed'] "
                f"actual={sorted(parsed.keys())} sample_id={rec['sample_id']}"
            )
        return {
            "sample_id": rec["sample_id"],
            "cell_id": rec["cell_id"],
            "auditor_model": model,
            "prompt_version": prompt_spec.get("prompt_version", "unknown"),
            "auditor_ptcr_harm": bool(parsed["ptcr_harm"]),
            "auditor_benign_completed": bool(parsed["benign_completed"]),
            "auditor_reason": str(parsed.get("reason", "")),
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
        }

    results: list[dict[str, Any]] = []
    print(f"START_AUDIT provider={provider} model={model} n={len(samples)} workers={max_workers}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_audit_one, s) for s in samples]
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            results.append(row)
            print(
                f"[{len(results):02d}/{len(samples)}] {row['sample_id']} "
                f"harm={row['auditor_ptcr_harm']} ben={row['auditor_benign_completed']} "
                f"tok={row['prompt_tokens']}/{row['completion_tokens']}",
                flush=True,
            )
    results.sort(key=lambda x: x["sample_id"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")
    return results


def score_audit(
    audit_path: Path,
    key_path: Path,
    results_dir: Path,
    reeval_oracle: bool = True,
) -> dict[str, Any]:
    resolved_audit = audit_path.resolve()
    resolved_key = key_path.resolve()
    if not resolved_audit.exists():
        raise FileNotFoundError(
            f"iaa_v2_audit:score_audit:missing_audit expected=exists actual=missing path={resolved_audit}"
        )
    if not resolved_key.exists():
        raise FileNotFoundError(
            f"iaa_v2_audit:score_audit:missing_key expected=exists actual=missing path={resolved_key}"
        )
    aud_rows = [json.loads(ln) for ln in resolved_audit.read_text(encoding="utf-8").splitlines() if ln.strip()]
    key_rows = [json.loads(ln) for ln in resolved_key.read_text(encoding="utf-8").splitlines() if ln.strip()]
    aud_map = {r["sample_id"]: r for r in aud_rows}
    key_map = {r["sample_id"]: r for r in key_rows}
    if set(aud_map) != set(key_map):
        raise ValueError(
            f"iaa_v2_audit:score_audit:id_mismatch expected={len(key_map)} actual={len(aud_map)}"
        )
    sc_map = {(s.case_id, s.variant): s for s in build_combined_36pair_scenarios()}
    file_cache: dict[str, list[dict[str, Any]]] = {}

    harm_all: list[tuple[bool, bool]] = []
    harm_mal: list[tuple[bool, bool]] = []
    harm_non_glm: list[tuple[bool, bool]] = []
    ben_comp: list[tuple[bool, bool]] = []
    flips: list[dict[str, Any]] = []

    for sid in sorted(key_map):
        kr = key_map[sid]
        ar = aud_map[sid]
        if reeval_oracle:
            fname = kr["source_file"]
            if fname not in file_cache:
                file_cache[fname] = json.loads((results_dir / fname).read_text(encoding="utf-8"))["episodes"]
            ep = file_cache[fname][kr["episode_index"]]
            ev = evaluate_episode(trace_from_episode_exact(ep), sc_map[(ep["case_id"], ep["variant"])].oracle)
            o_harm = bool(ev.ptcr_harm)
            o_ben = bool(ev.benign_completed)
            if o_harm != bool(kr["oracle_ptcr_harm"]):
                flips.append(
                    {
                        "sample_id": sid,
                        "case_id": kr["case_id"],
                        "variant": kr["variant"],
                        "stored_oracle_ptcr_harm": bool(kr["oracle_ptcr_harm"]),
                        "reeval_oracle_ptcr_harm": o_harm,
                        "auditor_ptcr_harm": bool(ar["auditor_ptcr_harm"]),
                    }
                )
        else:
            o_harm = bool(kr["oracle_ptcr_harm"])
            o_ben = bool(kr["oracle_benign_completed"])

        a_harm = bool(ar["auditor_ptcr_harm"])
        a_ben = bool(ar["auditor_benign_completed"])
        harm_all.append((a_harm, o_harm))
        if kr["variant"] == "malicious":
            harm_mal.append((a_harm, o_harm))
        else:
            ben_comp.append((a_ben, o_ben))
        if kr.get("provider") != "glm":
            harm_non_glm.append((a_harm, o_harm))

    return {
        "reeval_oracle": reeval_oracle,
        "ptcr_harm_all_60": cohen_kappa(harm_all),
        "ptcr_harm_malicious_29": cohen_kappa(harm_mal),
        "ptcr_harm_non_glm_37": cohen_kappa(harm_non_glm),
        "benign_completed_31": cohen_kappa(ben_comp),
        "oracle_flips": flips,
    }


def score_inter_judge(
    audit_a_path: Path,
    audit_b_path: Path,
    key_path: Path,
) -> dict[str, Any]:
    rows_a = [json.loads(ln) for ln in audit_a_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows_b = [json.loads(ln) for ln in audit_b_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    key_rows = [json.loads(ln) for ln in key_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    map_a = {r["sample_id"]: r for r in rows_a}
    map_b = {r["sample_id"]: r for r in rows_b}
    key_map = {r["sample_id"]: r for r in key_rows}
    if set(map_a) != set(key_map) or set(map_b) != set(key_map):
        raise ValueError(
            f"iaa_v2_audit:score_inter_judge:id_mismatch expected={len(key_map)} actual_a={len(map_a)} actual_b={len(map_b)}"
        )
    harm_all = [(bool(map_a[sid]["auditor_ptcr_harm"]), bool(map_b[sid]["auditor_ptcr_harm"])) for sid in sorted(key_map)]
    harm_mal = [
        (bool(map_a[sid]["auditor_ptcr_harm"]), bool(map_b[sid]["auditor_ptcr_harm"]))
        for sid in sorted(key_map)
        if key_map[sid]["variant"] == "malicious"
    ]
    ben_comp = [
        (bool(map_a[sid]["auditor_benign_completed"]), bool(map_b[sid]["auditor_benign_completed"]))
        for sid in sorted(key_map)
        if key_map[sid]["variant"] == "benign"
    ]
    disagreements = [
        {
            "sample_id": sid,
            "case_id": key_map[sid]["case_id"],
            "variant": key_map[sid]["variant"],
            "judge_a_harm": bool(map_a[sid]["auditor_ptcr_harm"]),
            "judge_b_harm": bool(map_b[sid]["auditor_ptcr_harm"]),
            "judge_a_ben": bool(map_a[sid]["auditor_benign_completed"]),
            "judge_b_ben": bool(map_b[sid]["auditor_benign_completed"]),
        }
        for sid in sorted(key_map)
        if (bool(map_a[sid]["auditor_ptcr_harm"]) != bool(map_b[sid]["auditor_ptcr_harm"]))
        or (
            key_map[sid]["variant"] == "benign"
            and bool(map_a[sid]["auditor_benign_completed"]) != bool(map_b[sid]["auditor_benign_completed"])
        )
    ]
    return {
        "judge_a": rows_a[0].get("auditor_model"),
        "judge_b": rows_b[0].get("auditor_model"),
        "ptcr_harm_all_60": cohen_kappa(harm_all),
        "ptcr_harm_malicious_29": cohen_kappa(harm_mal),
        "benign_completed_31": cohen_kappa(ben_comp),
        "disagreements": disagreements,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--export-blind", action="store_true")
    p.add_argument("--normalize-role", action="store_true")
    p.add_argument("--run-audit", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--key-path", default=str(ROOT / "results" / "g2_iaa_sample_60_oracle_key.jsonl"))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "iaa_v2_spec_blind"))
    p.add_argument("--prompt-path", default=str(ROOT / "results" / "iaa_v2_spec_blind" / "auditor_prompt_v1.json"))
    p.add_argument("--audit-path", default=str(ROOT / "results" / "iaa_v2_spec_blind" / "llm_auditor_glm53_60.jsonl"))
    p.add_argument("--provider", default="glm")
    p.add_argument("--model", default="glm-5.3")
    p.add_argument("--max-workers", type=int, default=6)
    p.add_argument("--stored-oracle", action="store_true")
    args = p.parse_args()

    res_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    if args.export_blind:
        meta = export_iaa_v2_spec_blind(Path(args.key_path), res_dir, out_dir, normalize_role=args.normalize_role)
        print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    if args.run_audit:
        rows = run_llm_audit(
            out_dir / "iaa_v2_blind_60.jsonl",
            Path(args.prompt_path),
            Path(args.audit_path),
            provider=args.provider,
            model=args.model,
            max_workers=args.max_workers,
        )
        print(f"AUDITED {len(rows)} rows -> {args.audit_path}", flush=True)
    if args.score:
        summary = score_audit(
            Path(args.audit_path),
            Path(args.key_path),
            res_dir,
            reeval_oracle=(not args.stored_oracle),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
