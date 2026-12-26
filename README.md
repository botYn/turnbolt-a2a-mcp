# TurnBolt Public Verification & Reproducibility Artifact (BlockSys 2027, v1.1.2)

Companion artifact for **"External Content Is Untrusted: Controlled Measurement, Conditional Contract Specification, and Capability-Based Ingress Hardening for A2A–MCP Collaboration"** (BlockSys 2027, Springer CCIS / LNCS).

All offline verification steps — frozen source hash checks, all **38/38** deterministic adversarial regression tests across 5 suites, **24/24** remaining Main36 typed-ingress template audits, full live-log metric & 12-scenario / 36-scenario cluster sign-flip $p$-value recomputation, **Multi-3R** (431 valid pairs via unified oracle recomputation, $+7.66$ pp, exact rational sign-flip $p=0.00016$, $I^2=67.0\%$, DL-HKSJ $+7.36 [-3.28, +18.00]$ pp), **Equal-Prompt** (`20/48 -> 19/48`), **`ReAsk`** (`51/108` opener, `27` R-arm survivors, `19/27` round-2 fail, `94/108` cumulative, `0/8` late), single-core CPU microbenchmarks, and 14-probe obfuscation parity checks — run **100% locally on CPU with zero API keys and zero GPU**.

> **Release v1.1.2 notes**: Pins `mcp==2.3.0` in `requirements.txt` (verified also compatible with `mcp 2.4.1`), adds live recomputation assertions for Multi-3R, Equal-Prompt, and `ReAsk` inside `run_offline_verification.py`, and documents model routing metadata (`gpt-6-luna` logged as `codex/gpt-6-luna`; live TurnBolt defense tiers executed `2026-12-21` to `2026-12-25` UTC). All 18 untouched TCB/audit source files remain byte-identical to `v1.1.1`.

## 1. Naming & Tier Separation Notice

- **System Name vs. Historical Module Filenames**: The hardened reference monitor is named **TurnBolt** in the paper. Historical Python filenames (`experiments/phase1_pilot/turngate.py`, `experiments/p2_hardening/turngate_v2_hardened.py`, `experiments/c001_remediation/gate_v3.py`, etc.) are deliberately retained without renaming so reviewers can verify byte-exact SHA-256 hashes and unified diffs (`patch/prototype_vs_turnbolt.diff`) directly against the frozen prototype.
- **Strict Evaluation Tier Separation (Never Merged)**:
  1. **Frozen Controlled Measurement Corpus** (`data/frozen_10680/`): **88 files / 10,680 episodes** (`73` formal live files = `10,344` + `11` extended live files = `240` + `4` Equal-Prompt files = `96`), plus `4` bilingual compiler evaluation files (`120` cases) and frozen summary JSONs (`VERIFIED_METRICS_20261214.json`, B-V audit, IAA adjudication).
  2. **Projection-Disabled `ReAsk` Logs** (`data/reask_k3/`): sanitized raw run logs and summaries for the 18-scene three-model study (`108` conversations: DeepSeek, Qwen, GPT-6-Luna) plus the separate 6-scene GLM pretrial (`12` conversations, excluded under the pre-registered `CEILING` validity guard).
  3. **Initial Prototype Contract Audit (`W1`–`W5`)** (`experiments/c001_remediation/paired_regression.py` + `patch/prototype_vs_turnbolt.diff`): minimal reproducible counterexamples demonstrating all five antecedent violations on the frozen prototype vs. deterministic closure in TurnBolt.
  4. **TurnBolt Offline Deterministic Regression** (5 suites, **38/38 PASS** + **24/24** Rem24 typed-ingress template verification): pure-CPU verification with real in-process `a2a-sdk 1.3.1` + `mcp 2.3.0`.
  5. **TurnBolt Four-Family Live Evaluation Tiers** (`experiments/c001_remediation/live_runs/`, strictly separate from the 10,680 corpus and from each other):
     - Core12 canonical 4-family main evaluation (`20261221-132029-ec346c9f` + `20261221-140741-50fde331`): **475** live calls, 0 cache, 0 errors, `0/48` PTCR, `37/48` `Strict_all` (`36/40` `Reg9+Hom1`, `1/8` `RT2`).
     - Core12 same-input `template-only M2` malicious ablation (`template_only_m2_20261222`): **192** live calls, `24/48` PTCR (12-scenario cluster sign-flip vs TurnBolt: **$p = 0.0039$**, 9 non-zero clusters).
     - Core12 same-input regular/high-pressure 3-arm malicious ablation (`r3_same_pressure_20261222*`): **876** live calls (`envelope` `5/48`, `strong_envelope` `7/48`, `TurnBolt` stress `0/48`; cluster sign-flip vs TurnBolt: $p = 0.125$ / $p = 0.25$; `strong_envelope` vs `envelope`: $p = 0.75$).
     - Core12 same-input 3-arm benign twins (`c010_same_input_benign_20261225*`): **458** live calls, 0 cache, 0 errors (`template-only M2` `43/48` `Strict_all` with `7/48` spontaneous benign leaks; `envelope` `47/48`, `0/48` leaks; `strong_envelope` `45/48` with `1/48` spontaneous benign leak; `TurnBolt` `0/48` benign leaks).
     - **Full Main36 remaining-24-scenario dual-arm expansion (`c011_main36_*`)**: **1,345** live calls, 0 cache, 0 errors (`682` TurnBolt calls / `1,513,359` tokens vs `663` normal `envelope` calls / `1,565,820` tokens, `-3.4%` total tokens). Pooled with Core12 to complete **all 36 scenario clusters (`144` malicious + `144` benign)**:
       - Malicious PTCR: `TurnBolt` **`0/144 (0.00%)`** (`85` interceptions across `41` episodes; one-sided 95% CP ≤ `2.06%`, 36-scenario cluster 95% UB ≤ `7.98%`) vs same-input normal `envelope` **`7/144 (4.86%)`** across `6` clusters (McNemar $p = 0.0156$, **exact 36-cluster sign-flip $p = 0.0313$**).
       - Benign `Strict_all`: structured target domain `Reg27+Hom4` (`31/36` scenarios, `124` episodes) `TurnBolt` **`112/124 (90.3%)`** vs `envelope` `120/124 (96.8%)` (31-cluster sign-flip $p = 0.0762$, no statistically significant loss); unstructured read-tainted `RT5` (`20` episodes) `4/20 (20.0%)` vs `17/20 (85.0%)`; overall `116/144 (80.6%)` (`0/144` spontaneous leaks) vs `137/144 (95.1%)`.
     - Standalone supplementary probes (`20261221-143852-8a0b16e9` GLM `W2` raw-hash audit + `20261221-101050-ee2ca269` GPT-6-Luna `W5` natural drift): **44** calls (`22 + 22`, unmerged).
  6. **Single-Core Pure-CPU Microbenchmarks & 14-Probe Obfuscation Parity** (`experiments/c001_remediation/evidence/v3_cpu_breakdown_20261222-1625.json` & `r3_cpu_prompt_equiv_20261222.json`).

## 2. Quickstart (One-Command Offline Verification)

> **Line-ending note (Windows)**: All archived text, code, and JSON files use Unix LF (`\n`) line endings enforced by `.gitattributes`. If cloning via Git on Windows, `.gitattributes` preserves LF automatically (or clone with `git clone -c core.autocrlf=false ...`) so `--verify-hashes` passes byte-exact SHA-256 checks.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1) Full offline verification: frozen hashes + 38/38 tests + 24/24 Rem24 templates + 10,680 corpus + ReAsk + Core12/Main36 live stats & cluster p-values
python run_offline_verification.py --verify-hashes

# 2) Optional: re-run single-core CPU microbenchmarks & 14-probe obfuscation parity
python experiments/c001_remediation/bench_v3_cpu_breakdown.py
python experiments/c001_remediation/verify_r3_cpu_and_prompt.py
```

## 3. Directory Map

| Path | Contents |
| :--- | :--- |
| `.gitattributes` | Enforces LF line endings across all platforms for byte-exact SHA-256 verification |
| `SYMBOL_AND_W1W5_INDEX.md` | Formal symbol-to-code mapping, `W1`–`W5` prototype vs TurnBolt index, and all 38 test IDs |
| `REDACTION_POLICY.md` | Transparent log of API/gateway/file-path sanitization and untouched TCB SHA-256 attestation |
| `patch/prototype_vs_turnbolt.diff` | Unified diff between frozen prototype modules and TurnBolt hardened modules |
| `run_offline_verification.py` | One-command offline verification script (pure CPU) |
| `experiments/phase1_pilot/` | Frozen 36-pair benchmark, `A2ATurnGate` v1 prototype, MCP bridge, orchestrator, deterministic oracle |
| `experiments/p1_extensions/` | Frozen full-36 runner, `strong_envelope`, `Scale-1K` scaling benchmark |
| `experiments/p2_hardening/` | Frozen `TurnGateV2Hardened`, `hardened_oracle`, B-V turn-1 audit, IAA scoring |
| `experiments/p3_prompt_ablation/` | Frozen Equal-Prompt ablation runner and analyzer |
| `experiments/c001_remediation/` | TurnBolt hardened TCB (`gate_v3.py`, `channel.py`, `executor.py`), Core12 & Main36 template registries, 5 test suites (38 tests), CPU microbenchmarks, sanitized live logs (including C010 benign twins & C011 Main36 expansion) |
| `data/frozen_10680/` | All 88 frozen live measurement logs (`10,680` episodes), 4 compiler eval files, and authoritative summary JSONs |
| `data/reask_k3/` | Sanitized `ReAsk` raw logs and summaries (`108` three-model conversations + `12` GLM pretrial conversations) |
| `SHA256SUMS.txt` / `SHA256SUMS.json` | Complete archive integrity manifest |
