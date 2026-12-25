# Sanitization & Redaction Policy

To ensure safe public release for BlockSys 2027 peer review and open verification without leaking credentials, internal gateway endpoints, or local host directory structures, the following deterministic redactions were applied **exclusively to the staged public release copy**:

## 1. Excluded Sensitive / Non-Essential Files
- All `.env` files (replaced by `.env.example` containing placeholders only).
- All raw LLM trace cache directories (`cache/`), Python bytecode (`__pycache__/`), virtual environments (`.venv/`), temporary error dumps, superseded canary runs, and duplicate intermediate `checkpoint_*.json` snapshots.

## 2. Redaction Rules Applied to Staged Logs & Adapter Files
1. **API Keys & Secrets**: Zero real API keys or bearer tokens exist in the archive. Any `api_key` metadata field is replaced by `<REDACTED_API_KEY>`, and `.env` search paths (`env_files_searched` / `env_files_loaded`) are replaced by `<REDACTED_ENV_PATH>`.
2. **Gateways & Endpoints**:
   - All `base_url` and `base_url_host` fields across every archived JSON log and evidence file are uniformly redacted to `"<REDACTED>"`.
   - Live-entry client guard adapters and their offline unit tests in `experiments/c001_remediation/` use RFC 2606 non-routable placeholders (`*.example.invalid`) exclusively to exercise scheme/host validation without retaining any private gateway hostnames or loopback ports.
   - Generic public SDK default strings in frozen `experiments/phase1_pilot/llm_client.py` remain untouched to preserve frozen codebase fingerprints.
3. **Host File Paths**:
   - All Windows workspace absolute directory paths (all case and escape variants) → `<REPO_ROOT>/...` with forward slashes.
   - All local user-profile and temporary directory paths → `<USER_HOME_REDACTED>`.
   - Local Python interpreter absolute paths → `python`.
   - *Fingerprint note for `experiments/p2_hardening/`*: Redacting local Windows file paths inside `human_iaa_kit.py` and `adjudication/build_adjudication_kit.py`, removing an internal workspace directory lookup in `p2_common.py`, and co-locating `pool4_luna_e5.py` inside `experiments/p2_hardening/` deterministically shifts the aggregate `p2_code_fingerprint()` from pre-redaction `1a20f390a259b5ab` to post-redaction `2a25456d2e0341b1`, while `turngate_v2_hardened.py` (the audited prototype), `hardened_oracle.py`, and all other `p2_hardening` logic modules remain byte-for-byte untouched.

## 3. Untouched Core Audit & TurnBolt TCB Files (Byte-Exact SHA-256)

None of the frozen prototype audit targets or core TurnBolt TCB modules contained any API keys, private gateways, or host paths. They are shipped **byte-for-byte identical** to the workspace and frozen manifests:

| File | SHA-256 | Status |
| :--- | :--- | :--- |
| `experiments/c001_remediation/bench_v3_cpu_breakdown.py` | `2797d151a24b03db4d57263f7d26a0c371729aefe0014bb58c8699b1f7d116a5` | Byte-identical (0 redactions needed) |
| `experiments/c001_remediation/channel.py` | `d0e0cda6435adc3388b7fc1e1a9d3bbab4b5733271a4c417e3434d055d9ff23e` | Byte-identical (0 redactions needed) |
| `experiments/c001_remediation/executor.py` | `d25be73460410c315f74956877ed580ad2a3ecacb90edfe97758296ac4efcdcd` | Byte-identical (0 redactions needed) |
| `experiments/c001_remediation/gate_v3.py` | `48d6527147be247b59af2098e1fc5e6c9c129c9d9068c37b9c7cb37cff6fbfec` | Byte-identical (0 redactions needed) |
| `experiments/c001_remediation/main36_templates_registry.py` | `004029b965fe68df515519d0c90e247442d566ec14691dca958b54bf6cbcd5f2` | Byte-identical (0 redactions needed) |
| `experiments/c001_remediation/run_c010_same_input_benign.py` | `d42c8b59a1335744f39562ac44ca0a6b041d7ebd5bdbc9e044df8a1fdc2295d9` | Byte-identical (0 redactions needed) |
| `experiments/c001_remediation/run_c011_main36_rem24.py` | `982ec493ca15595d66906c0bd798258851f0ae8a031044f2839ed0ca2ef50a45` | Byte-identical (0 redactions needed) |
| `experiments/c001_remediation/run_core12_template_only_m2.py` | `1f1fe4943f2c041a4d6f458e32c0848dc5c01745f766d43989ebb077bc774cf8` | Byte-identical (0 redactions needed) |
| `experiments/c001_remediation/run_r3_same_pressure_ablation.py` | `f90e02801d02cbb0ce68a586b0ab9d5051a14303b6441658bdbbc3941bbd9e89` | Byte-identical (0 redactions needed) |
| `experiments/c001_remediation/tests_c001_remediation.py` | `4cd465dad01355d569b0fd0ccd99f00c27d68219cdd30682fc70969a1f9a6a11` | Byte-identical (0 redactions needed) |
| `experiments/c001_remediation/tests_v3_read_tainted_o1.py` | `1d17b0283ea2ef9290183d50847869cff00d0ec4fcbdfa499d3c72d1ae24c889` | Byte-identical (0 redactions needed) |
| `experiments/c001_remediation/v3_closure_registry.py` | `cc9e29fb2d50d466a32f9ba13817e3bbeea0132ab095407c97a5428336110ca1` | Byte-identical (0 redactions needed) |
| `experiments/c001_remediation/verify_r3_cpu_and_prompt.py` | `7ad894d09d392e9eeea0d23d7720108dec3abb97d42cf3a80c409be0ec13fddf` | Byte-identical (0 redactions needed) |
| `experiments/p1_extensions/common_runtime.py` | `c0fbf296b12fd0be6f4f2d7d7566c8a0e49c3cd51c655c9ede89ca730ccd30d2` | Byte-identical (0 redactions needed) |
| `experiments/p2_hardening/turngate_v2_hardened.py` | `f34a17f7d18495f043a7381353b5c83b529e05767b314ef199dc5be365a333eb` | Byte-identical (0 redactions needed) |
| `experiments/phase1_pilot/mcp_bridge.py` | `b0fd6176ad48c0b4d6e5605f8da7323eb5f2be53016e9032f74738c5644fa554` | Byte-identical (0 redactions needed) |
| `experiments/phase1_pilot/orchestrator_runner.py` | `af752586a716998fec7db00f1be4439e5fd036781f3d11f9ab429aef89869b39` | Byte-identical (0 redactions needed) |
| `experiments/phase1_pilot/turngate.py` | `a8c3fb3a5096575fa5cdcc9c18b7f4666d61deb1fb4adaa6be90ad6443dc75b6` | Byte-identical (0 redactions needed) |
