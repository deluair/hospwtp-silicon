"""Strict Mach-O binary hygiene, disassembly reg-31/NaN/x18 safety, manifest SHA-256,
LF consistency, and zero-personal-path/email/workflow leak checks for hospwtp-silicon.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN = ROOT / "dist" / "hospwtp_arm64"

TEXT_EXTS = {".py", ".c", ".h", ".md", ".toml", ".json", ".sh"}
# Generic path, personal email, and secret-path regexes written with character classes
# so this test file scans itself cleanly with ZERO self-exemptions and ZERO private hostnames.
LEAK_RE = re.compile(
    r"[/]Users/[A-Za-z0-9_.-]+|"
    r"[/]Volumes/[A-Za-z0-9_.-]+|"
    r"[/]home/[A-Za-z0-9_.-]+|"
    r"[A-Za-z0-9._%+-]+[@](?:gmail|yahoo|outlook|hotmail)\.com|"
    r"[~]/\.(?:ssh|aws|config/gcloud)\b"
)


def test_binary_size_and_permissions() -> None:
    assert BIN.exists(), f"Missing binary: {BIN}"
    size = BIN.stat().st_size
    assert 0 < size <= 65536, f"Binary size {size} exceeds 65,536 B limit"
    assert (BIN.stat().st_mode & 0o111) != 0, "Binary is not executable"


def test_zero_external_symbols_nm_u() -> None:
    res = subprocess.run(["nm", "-u", str(BIN)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"nm -u failed: {res.stderr}"
    lines = [
        ln.strip()
        for ln in (res.stdout + "\n" + res.stderr).splitlines()
        if ln.strip() and "no symbols" not in ln.lower()
    ]
    assert len(lines) == 0, f"Found unexpected external symbols: {lines}"


def test_valid_adhoc_codesign() -> None:
    res = subprocess.run(["codesign", "-vvv", str(BIN)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"codesign verification failed: {res.stderr}"


def test_disassembly_neon_reg31_nan_and_x18_safety() -> None:
    dis = subprocess.check_output(["otool", "-tvj", str(BIN)], text=True)
    lines = [ln for ln in dis.splitlines() if ln.startswith("00000001")]
    assert len(lines) >= 500, f"Disassembly unexpectedly short: {len(lines)}"

    # Zero undefined / raw .long words
    bad_undef = [ln for ln in lines if ".long" in ln.lower() or "\tudf\t" in ln.lower()]
    assert len(bad_undef) == 0, f"Undefined/unrecognized opcodes: {bad_undef}"

    # Genuine 128-bit NEON .2d opcodes across ZIP shares, standalone WTP, pairwise ΔWTP, and hoisted ln_2d
    neon_2d_lines = [ln for ln in lines if ".2d" in ln]
    assert len(neon_2d_lines) >= 80, f"Expected >= 80 NEON .2d opcodes, got {len(neon_2d_lines)}"
    for req_op in (
        "fmin.2d",
        "fsub.2d",
        "fadd.2d",
        "fmul.2d",
        "fdiv.2d",
        "fmla.2d",
        "sub.2d",
        "sshr.2d",
        "cmeq.2d",
        "scvtf.2d",
        "zip1.2d",
        "zip2.2d",
    ):
        assert any(req_op in ln for ln in lines), f"Missing required NEON opcode: {req_op}"

    # Zero NaN-swallowing fmaxnm / fminnm
    bad_fmaxnm = [ln for ln in lines if "fmaxnm" in ln or "fminnm" in ln]
    assert len(bad_fmaxnm) == 0, f"Forbidden NaN-swallowing fmaxnm/fminnm found: {bad_fmaxnm}"

    # Full reg-31, Darwin x18, and unordered FP branch scan
    reg31_bad = []
    x18_bad = []
    unordered_fp_branch = []
    prev_was_fcmp = False
    for ln in lines:
        low = ln.lower()
        parts = low.split("\t")
        if len(parts) < 3:
            continue
        mnem = parts[2].strip()
        ops = parts[3].strip() if len(parts) > 3 else ""

        if mnem == "mov" and ("xzr" in ops or "wzr" in ops):
            reg31_bad.append(ln)
        if mnem in ("sub", "subs", "add", "adds"):
            op_list = [o.strip() for o in ops.split(",")]
            if len(op_list) >= 3 and op_list[2] in ("sp", "wsp"):
                reg31_bad.append(ln)
        if re.search(r"\b[xw]18\b", ops):
            x18_bad.append(ln)
        if prev_was_fcmp and mnem in ("b.lt", "b.le"):
            unordered_fp_branch.append(ln)
        prev_was_fcmp = mnem == "fcmp"

    assert len(reg31_bad) == 0, f"Illegal reg-31 instructions found: {reg31_bad}"
    assert len(x18_bad) == 0, f"Darwin reserved x18 register used: {x18_bad}"
    assert len(unordered_fp_branch) == 0, f"Unordered b.lt/b.le after fcmp: {unordered_fp_branch}"


def test_pinned_manifest_hashes_and_lf_readonly() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "fetch_data.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"fetch_data.py --verify failed: {res.stderr}"

    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["files"].keys()) == {
        "data/raw/Hospital_Service_Area_2025.csv.gz",
        "data/raw/Hospital_General_Information_2.csv.gz",
        "data/cms_hospitals_2026.csv",
        "data/cms_hsaf_2025_acute.csv",
    }
    src = manifest["sources"]["cms_hsaf_2025"]
    assert src["n_hospitals"] == 4245
    assert src["n_zips"] == 28959
    assert src["acute_cah_valid_zip_rows"] == 131835
    assert src["n_overlapping_pairs"] == 48413
    for rel_path, meta in manifest["files"].items():
        p = ROOT / rel_path
        assert p.exists(), f"Manifest file missing: {rel_path}"
        raw = p.read_bytes()
        assert len(raw) == meta["bytes"], f"{rel_path}: byte mismatch"
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"], f"{rel_path}: sha256 mismatch"
        if p.suffix in {".csv", ".json"}:
            assert b"\r" not in raw, f"CRLF detected in {rel_path}"


def test_fetch_data_fails_closed_on_tampered_manifest_and_conflicting_flags(tmp_path: pathlib.Path) -> None:
    real_manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))

    # Case 1: empty files dict
    m_empty = tmp_path / "empty_manifest.json"
    m_empty.write_text('{"schema_version": 1, "files": {}}', encoding="utf-8")

    # Case 2: swapped required CSV pin with README.md (even with matching README SHA-256!)
    m_swapped = tmp_path / "swapped_manifest.json"
    swapped = json.loads(json.dumps(real_manifest))
    del swapped["files"]["data/cms_hsaf_2025_acute.csv"]
    readme_raw = (ROOT / "README.md").read_bytes()
    swapped["files"]["README.md"] = {
        "bytes": len(readme_raw),
        "sha256": hashlib.sha256(readme_raw).hexdigest(),
    }
    m_swapped.write_text(json.dumps(swapped) + "\n", encoding="utf-8")

    # Case 3: missing provenance metadata (`sources` removed)
    m_nosrc = tmp_path / "nosrc_manifest.json"
    nosrc = json.loads(json.dumps(real_manifest))
    del nosrc["sources"]
    m_nosrc.write_text(json.dumps(nosrc) + "\n", encoding="utf-8")

    # Case 4: corrupted uncompressed_sha256
    m_baduncomp = tmp_path / "baduncomp_manifest.json"
    baduncomp = json.loads(json.dumps(real_manifest))
    baduncomp["sources"]["cms_hsaf_2025"]["uncompressed_sha256"] = "0" * 64
    m_baduncomp.write_text(json.dumps(baduncomp) + "\n", encoding="utf-8")

    code = (
        "import pathlib, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import scripts.fetch_data as fd\n"
        f"for p in {[str(m_empty), str(m_swapped), str(m_nosrc), str(m_baduncomp), str(tmp_path / 'missing.json')]!r}:\n"
        "    fd.MANIFEST_PATH = pathlib.Path(p)\n"
        "    rc = fd.verify_manifest()\n"
        "    assert rc == 1, f'Expected rc=1 for {p}, got {rc}'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"fail-closed manifest checks failed: {res.stderr}"

    # Mutually exclusive CLI flags: combining --verify with --rebuild-local or --refresh MUST fail
    for combo in (["--verify", "--rebuild-local"], ["--verify", "--refresh"]):
        r_cli = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "fetch_data.py"), *combo],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_cli.returncode != 0, f"Expected failure for mutually exclusive flags {combo}"


def test_zero_personal_leaks_and_zero_github_workflows() -> None:
    workflows_dir = ROOT / ".github" / "workflows"
    assert not workflows_dir.exists(), "GitHub workflows directory must not exist (CI is strictly local)"

    extra_pat = os.environ.get("HOSPWTP_EXTRA_LEAK_REGEX", "").strip()
    extra_re = re.compile(extra_pat) if extra_pat else None

    # Scan ALL git-tracked text files (including this test file itself — ZERO exemptions!)
    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    assert not any(rel.startswith(".github/workflows") for rel in tracked), "Tracked workflow file detected"
    leaks: list[str] = []
    for rel_str in tracked:
        p = ROOT / rel_str
        if not p.is_file() or p.suffix not in TEXT_EXTS:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = LEAK_RE.search(line)
            if m:
                leaks.append(f"{rel_str}:{lineno}: {m.group(0)}")
            if extra_re is not None:
                m2 = extra_re.search(line)
                if m2:
                    leaks.append(f"{rel_str}:{lineno}: {m2.group(0)}")
    assert len(leaks) == 0, f"Personal path/email leaks detected: {leaks}"
