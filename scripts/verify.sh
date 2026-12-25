#!/usr/bin/env bash
# Mandatory 6-Gate Local Verification Pipeline for hospwtp-silicon (100% local, $0 CI spend).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "ERROR: python3 not found" >&2
  exit 1
fi

echo "=== Gate 1/6: Read-only pinned dataset SHA-256 & LF verification (data/manifest.json) ==="
"$PY" scripts/fetch_data.py --verify

echo ""
echo "=== Gate 2/6: Build raw ARM64+NEON Mach-O binary & verify hygiene ==="
"$PY" silicon/build_hospwtp.py
BIN_BYTES=$(stat -f%z dist/hospwtp_arm64)
if (( BIN_BYTES > 65536 )); then
  echo "FAIL: dist/hospwtp_arm64 is $BIN_BYTES B (> 65536 B)" >&2
  exit 1
fi
NM_RAW="$(nm -u dist/hospwtp_arm64 2>&1)"
NM_OUT="$(printf '%s\n' "$NM_RAW" | grep -vi "no symbols" | grep -v '^[[:space:]]*$' || true)"
if [[ -n "$NM_OUT" ]]; then
  echo "FAIL: external symbols found in dist/hospwtp_arm64: $NM_OUT" >&2
  exit 1
fi
codesign -vvv dist/hospwtp_arm64
NEON_CNT=$(otool -tvj dist/hospwtp_arm64 | grep -c '\.2d')
echo "  OK dist/hospwtp_arm64: ${BIN_BYTES} B, 0 external symbols, codesign valid, ${NEON_CNT} NEON .2d opcodes"

echo ""
echo "=== Gate 3/6: Compile matched Scalar-C (-fno-tree-vectorize) & NEON-Intrinsics C baselines ==="
mkdir -p build
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native -Wall -Wextra -Werror baselines/c/hospwtp_c.c -lm -o build/hospwtp_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/hospwtp_c_simd.c -lm -o build/hospwtp_c_simd
echo "  OK build/hospwtp_c & build/hospwtp_c_simd compiled cleanly (-Wall -Wextra -Werror)"

echo ""
echo "=== Gate 4/6: Strict pytest hygiene, safety exit codes, aliasing, ln_2d ULP & Class-A parity ==="
"$PY" -m pytest -v tests/test_binary_hygiene.py tests/test_parity.py

echo ""
echo "=== Gate 5/6: Verify benchmark receipts (tied to binary SHA-256s), assets, Ruff & LF ==="
"$PY" - <<'PY'
import hashlib, json, os, pathlib, subprocess

root = pathlib.Path(".")
bench = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))


def _is_sha256(val: object) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


# 1. Pure-Python ARM64 Mach-O emitter is bit-for-bit deterministic across all Apple Silicon hosts
arm_live_sha = hashlib.sha256((root / "dist" / "hospwtp_arm64").read_bytes()).hexdigest()
arm_rec = bench["binary_receipts"]["arm64"]
assert arm_live_sha == arm_rec["sha256"], (
    f"Receipt SHA-256 mismatch for dist/hospwtp_arm64: live={arm_live_sha} != receipt={arm_rec['sha256']}"
)
assert arm_rec["cntfrq_hz"] > 0

# 2. Clang -mcpu=native C baselines depend on host Apple Silicon CPU & clang build:
# enforce exact binary SHA-256 tie when host CPU + clang match the benchmark receipt, and
# verify live executable + valid receipt metadata on other Apple Silicon hosts.
host_cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
host_clang = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
env = bench.get("environment", {})
same_toolchain = host_cpu == env.get("cpu") and host_clang == env.get("clang")

for key, rel in (
    ("neon_c", "build/hospwtp_c_simd"),
    ("scalar_c", "build/hospwtp_c"),
):
    bin_path = root / rel
    assert bin_path.exists() and bin_path.stat().st_size > 0 and os.access(bin_path, os.X_OK), (
        f"Missing or non-executable compiled C baseline: {rel}"
    )
    rec = bench["binary_receipts"][key]
    assert _is_sha256(rec.get("sha256")), f"Invalid receipt SHA-256 for {key}"
    assert rec["cntfrq_hz"] > 0
    if same_toolchain:
        live_sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()
        assert live_sha == rec["sha256"], f"Receipt SHA-256 mismatch for {rel}: live={live_sha} != receipt={rec['sha256']}"

for arr_key in ("hosp_out", "pair_out"):
    for pair_key in (
        "arm64_vs_neon_c",
        "arm64_vs_scalar_c",
        "arm64_vs_python",
        "neon_c_vs_python",
        "scalar_c_vs_python",
    ):
        assert bench["parity"][arr_key][pair_key]["parity_class"] == "A", f"Parity fail: {arr_key}.{pair_key}"

assert bench["direct_binary_ln_2d_ulp_vs_decimal50"]["arm64"]["max_ulp"] <= 3.0
assert bench["direct_binary_ln_2d_ulp_vs_decimal50"]["neon_c"]["max_ulp"] <= 3.0
png = root / "assets" / "hospwtp_benchmark.png"
jpg = root / "assets" / "header.jpg"
assert png.exists() and png.stat().st_size > 20_000, "Missing/invalid assets/hospwtp_benchmark.png"
assert jpg.exists() and jpg.stat().st_size > 15_000, "Missing/invalid assets/header.jpg"
for rel in (
    "data/cms_hospitals_2026.csv",
    "data/cms_hsaf_2025_acute.csv",
    "data/manifest.json",
    "data/benchmark_results.json",
):
    raw = (root / rel).read_bytes()
    assert b"\r" not in raw, f"Non-LF line ending detected in {rel}"
tie_note = (
    "all 3 binary SHA-256s tied"
    if same_toolchain
    else f"dist/hospwtp_arm64 SHA-256 tied; C baselines verified live on {host_cpu} ({host_clang})"
)
print(f"  OK benchmark_results.json ({tie_note}) + hospwtp_benchmark.png ({png.stat().st_size:,} B) + header.jpg ({jpg.stat().st_size:,} B), all LF clean")
PY
if [[ -x "$ROOT/.venv/bin/ruff" ]]; then
  "$ROOT/.venv/bin/ruff" check silicon scripts tests
elif command -v ruff >/dev/null 2>&1; then
  ruff check silicon scripts tests
elif command -v uvx >/dev/null 2>&1; then
  uvx ruff check silicon scripts tests
else
  echo "FAIL: ruff (or uvx) is required for Gate 5 lint check" >&2
  exit 1
fi

echo ""
echo "=== Gate 6/6: Zero-spend local CI guard (no .github/workflows) ==="
if [[ -d ".github/workflows" ]]; then
  echo "FAIL: .github/workflows must not exist (CI is strictly local)" >&2
  exit 1
fi
echo "BILLABLE: none"
echo ""
echo "ALL 6 VERIFICATION GATES PASSED."
