from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

P2_DIR = Path(__file__).resolve().parent
P2_RESULTS_DIR = P2_DIR / "results"
EXPERIMENTS_DIR = P2_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent
PILOT_ROOT = EXPERIMENTS_DIR / "phase1_pilot"
GATE34_DIR = PILOT_ROOT / "gate3_4"
EXT_DIR = EXPERIMENTS_DIR / "p1_extensions"
MANIFEST_77_PATH = (
    EXPERIMENTS_DIR / "verified_final_data" / "00_summary_and_manifest" / "manifest_all_77_formal_20261206.json"
)
EXPECTED_P1_EXT_FP = "89476796c666c909"
RESERVED_PROVENANCE_KEYS: frozenset[str] = frozenset(
    {
        "p2_code_hash",
        "p2_code_files",
        "frozen_fingerprints",
        "timestamp_utc",
        "timestamp_ymdh_utc",
    }
)
VALID_ARTIFACT_STATUSES: frozenset[str] = frozenset(
    {
        "completed",
        "error",
        "ready_for_human_annotation",
        "ready_for_human_adjudication",
        "pending_human_coders_zero_fabricated_labels",
    }
)

for _p in (PILOT_ROOT, GATE34_DIR, EXT_DIR, P2_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common_runtime


def verify_all_frozen_layers() -> dict[str, str]:
    fps = common_runtime.verify_frozen_fingerprints()
    p1_fp, _ = common_runtime.ext_code_fingerprint()
    if p1_fp != EXPECTED_P1_EXT_FP:
        raise RuntimeError(
            f"p2_common:verify_all_frozen_layers:p1_drift "
            f"expected={EXPECTED_P1_EXT_FP} actual={p1_fp} dir={EXT_DIR}"
        )
    return {**fps, "p1_ext_code_hash": p1_fp}


def repo_rel_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"p2_common:repo_rel_path:outside_repo expected_under={REPO_ROOT} actual={resolved}"
        ) from exc


def p2_code_fingerprint(directory: Path = P2_DIR) -> tuple[str, list[str]]:
    if not directory.is_dir():
        raise FileNotFoundError(
            f"p2_common:p2_code_fingerprint:missing_dir expected=existing_dir actual=missing path={directory}"
        )
    files = sorted(
        p.relative_to(directory).as_posix()
        for p in directory.rglob("*.py")
        if "__pycache__" not in p.parts
        and not p.name.startswith("test_")
        and not p.name.startswith("verify_")
    )
    if not files:
        raise FileNotFoundError(
            f"p2_common:p2_code_fingerprint:empty_dir expected=non_empty_business_py actual=0 path={directory}"
        )
    h = hashlib.sha256()
    for rel_name in files:
        h.update(rel_name.encode("utf-8"))
        h.update(b"\0")
        h.update((directory / rel_name).read_bytes())
    return h.hexdigest()[:16], files


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(
            f"p2_common:sha256_file:missing_file expected=existing_file actual=missing path={path}"
        )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_timestamp_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")


def utc_timestamp_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_p2_json_artifact(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise TypeError(
            f"p2_common:write_p2_json_artifact:payload_type expected=dict actual={type(payload).__name__} path={path}"
        )
    forbidden = sorted(set(payload.keys()) & RESERVED_PROVENANCE_KEYS)
    if forbidden:
        raise ValueError(
            f"p2_common:write_p2_json_artifact:reserved_provenance_keys_in_payload "
            f"expected=absent actual={forbidden} path={path}"
        )
    status_val = payload.get("status", "completed")
    if not isinstance(status_val, str) or status_val not in VALID_ARTIFACT_STATUSES:
        raise ValueError(
            f"p2_common:write_p2_json_artifact:invalid_status "
            f"expected={sorted(VALID_ARTIFACT_STATUSES)} actual={status_val!r} path={path}"
        )
    err_val = payload.get("error_count", 0)
    if isinstance(err_val, bool) or not isinstance(err_val, int) or err_val < 0:
        raise ValueError(
            f"p2_common:write_p2_json_artifact:invalid_error_count "
            f"expected=non_negative_int actual={err_val!r} path={path}"
        )
    p2_fp, p2_files = p2_code_fingerprint()
    frozen_fps = verify_all_frozen_layers()
    enriched: dict[str, Any] = {
        **payload,
        "is_mock": bool(payload.get("is_mock", False)),
        "status": status_val,
        "error_count": err_val,
        "timestamp_utc": utc_timestamp_iso(),
        "timestamp_ymdh_utc": utc_timestamp_compact(),
        "p2_code_hash": p2_fp,
        "p2_code_files": p2_files,
        "frozen_fingerprints": frozen_fps,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(enriched, ensure_ascii=False, indent=2), encoding="utf-8")
    return enriched
