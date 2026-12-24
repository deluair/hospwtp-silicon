"""Strict mathematical parity, deterministic exit-code safety, aliasing protection,
direct binary `ln_2d` ULP verification, monopoly-ZIP `s -> 1` cap sensitivity, and
full real CMS HSAF 2025 Class-A parity tests across ARM64, NEON-C, Scalar-C, and Python.
"""

from __future__ import annotations

import decimal
import hashlib
import math
import os
import pathlib
import resource
import signal
import struct
import subprocess

import numpy as np
import pytest

from silicon.oracle import (
    DEFAULT_SCAPS,
    load_cms_hsaf_arrays,
    pack_input_bin,
    pack_ln_probe_bin,
    read_output_bin,
    run_python_oracle,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN_ARM64 = ROOT / "dist" / "hospwtp_arm64"
BIN_NEON_C = ROOT / "build" / "hospwtp_c_simd"
BIN_SCALAR_C = ROOT / "build" / "hospwtp_c"
ALL_BINS = [
    pytest.param(BIN_ARM64, id="arm64"),
    pytest.param(BIN_NEON_C, id="neon_c"),
    pytest.param(BIN_SCALAR_C, id="scalar_c"),
]


def _make_small_valid_bin(path: pathlib.Path, **overrides) -> pathlib.Path:
    # 3 hospitals across 3 ZIPs (ZIP 0: mono h0; ZIP 1: h0+h1; ZIP 2: h0+h1+h2)
    params = dict(
        H=3,
        zip_off=np.array([0, 1, 3, 6], dtype=np.uint32),
        row_hosp=np.array([0, 0, 1, 0, 1, 2], dtype=np.uint32),
        row_cases=np.array([100.0, 60.0, 40.0, 50.0, 30.0, 20.0], dtype=np.float64),
        s_cap=DEFAULT_SCAPS,
        wtp_thresh_pct=5.0,
        hhi_post_thresh=1800.0,
        dhhi_thresh=100.0,
    )
    params.update(overrides)
    return pack_input_bin(path, **params)


# =============================================================================
# 1. Exact Deterministic Exit-Code & Safety Tests Across ALL 3 Native Binaries
# =============================================================================


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_1_wrong_argc(exe: pathlib.Path) -> None:
    r0 = subprocess.run([str(exe)], capture_output=True, check=False)
    assert r0.returncode == 1
    r1 = subprocess.run([str(exe), "only_one_arg"], capture_output=True, check=False)
    assert r1.returncode == 1


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_2_missing_or_short_input(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    r_miss = subprocess.run(
        [str(exe), str(tmp_path / "does_not_exist.bin"), str(tmp_path / "out.bin")],
        capture_output=True,
        check=False,
    )
    assert r_miss.returncode == 2

    short_p = tmp_path / "short.bin"
    short_p.write_bytes(b"short")
    r_short = subprocess.run(
        [str(exe), str(short_p), str(tmp_path / "out.bin")],
        capture_output=True,
        check=False,
    )
    assert r_short.returncode == 2


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_3_corrupt_header_and_truncated_payload(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    valid = _make_small_valid_bin(tmp_path / "valid.bin")
    raw = bytearray(valid.read_bytes())

    cases: list[tuple[str, bytes]] = []
    # Bad magic
    b = bytearray(raw)
    b[0] ^= 0xFF
    cases.append(("bad_magic", bytes(b)))
    # Bad version
    b = bytearray(raw)
    struct.pack_into("<I", b, 8, 2)
    cases.append(("bad_ver", bytes(b)))
    # Bad mode
    b = bytearray(raw)
    struct.pack_into("<I", b, 12, 2)
    cases.append(("bad_mode", bytes(b)))
    # Non-zero reserved
    b = bytearray(raw)
    struct.pack_into("<Q", b, 56, 1)
    cases.append(("bad_res", bytes(b)))
    # H==0, Z==0, M==0, C==0, C==9
    for off, val, name in [
        (16, 0, "h0"),
        (20, 0, "z0"),
        (24, 0, "m0"),
        (28, 0, "c0"),
        (28, 9, "c9"),
    ]:
        b = bytearray(raw)
        struct.pack_into("<I", b, off, val)
        cases.append((name, bytes(b)))
    # Truncated payload & trailing garbage
    cases.append(("truncated", bytes(raw[:-8])))
    cases.append(("trailing", bytes(raw) + b"\x00" * 8))

    for name, payload in cases:
        inp = tmp_path / f"bad_{name}.bin"
        inp.write_bytes(payload)
        r = subprocess.run(
            [str(exe), str(inp), str(tmp_path / f"o_{name}.bin")],
            capture_output=True,
            check=False,
        )
        assert r.returncode == 3, f"{exe.name} case={name}: expected rc=3, got {r.returncode}"


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_4_aliasing_path_symlink_hardlink_and_open_failure(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    inp = _make_small_valid_bin(tmp_path / "in.bin")
    orig_sha = hashlib.sha256(inp.read_bytes()).hexdigest()

    # 1. Exact same path string
    r_same = subprocess.run([str(exe), str(inp), str(inp)], capture_output=True, check=False)
    assert r_same.returncode == 4
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == orig_sha

    # 2. Symlink resolving to same (st_dev, st_ino)
    sym = tmp_path / "alias_sym.bin"
    sym.symlink_to(inp)
    r_sym = subprocess.run([str(exe), str(inp), str(sym)], capture_output=True, check=False)
    assert r_sym.returncode == 4
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == orig_sha

    # 3. Hardlink resolving to same (st_dev, st_ino)
    hlink = tmp_path / "alias_hardlink.bin"
    os.link(inp, hlink)
    r_hl = subprocess.run([str(exe), str(inp), str(hlink)], capture_output=True, check=False)
    assert r_hl.returncode == 4
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == orig_sha

    # 4. Output open failure (target is a directory or missing parent dir)
    r_dir = subprocess.run([str(exe), str(inp), str(tmp_path)], capture_output=True, check=False)
    assert r_dir.returncode == 4
    r_nodir = subprocess.run(
        [str(exe), str(inp), str(tmp_path / "nonexistent_dir" / "out.bin")],
        capture_output=True,
        check=False,
    )
    assert r_nodir.returncode == 4


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_5_output_write_error(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    inp = _make_small_valid_bin(tmp_path / "in_fsize.bin")
    outp = tmp_path / f"out_fsize_{exe.name}.bin"

    def _limit_fsize() -> None:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (16, 16))

    r = subprocess.run(
        [str(exe), str(inp), str(outp)],
        preexec_fn=_limit_fsize,
        capture_output=True,
        check=False,
    )
    assert r.returncode == 5, f"{exe.name}: expected rc=5 on EFBIG write error, got {r.returncode}"


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_7_nan_inf_and_domain_guards(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    bad_cases: list[tuple[str, dict]] = [
        ("cases_nan", {"row_cases": np.array([100.0, math.nan, 40.0, 50.0, 30.0, 20.0])}),
        ("cases_pinf", {"row_cases": np.array([100.0, math.inf, 40.0, 50.0, 30.0, 20.0])}),
        ("cases_ninf", {"row_cases": np.array([100.0, -math.inf, 40.0, 50.0, 30.0, 20.0])}),
        ("cases_zero", {"row_cases": np.array([100.0, 0.0, 40.0, 50.0, 30.0, 20.0])}),
        ("cases_neg", {"row_cases": np.array([100.0, -5.0, 40.0, 50.0, 30.0, 20.0])}),
        ("scap_nan", {"s_cap": np.array([0.95, math.nan, 0.999])}),
        ("scap_inf", {"s_cap": np.array([0.95, math.inf, 0.999])}),
        ("scap_zero", {"s_cap": np.array([0.0, 0.99, 0.999])}),
        ("scap_one", {"s_cap": np.array([0.95, 1.0, 0.999])}),
        ("scap_gt1", {"s_cap": np.array([0.95, 1.01, 0.999])}),
        ("thresh_nan", {"wtp_thresh_pct": math.nan}),
        ("thresh_inf", {"hhi_post_thresh": math.inf}),
        ("thresh_neg", {"dhhi_thresh": -1.0}),
        ("zip_off_nz", {"zip_off": np.array([1, 1, 3, 6], dtype=np.uint32)}),
        ("zip_off_empty", {"zip_off": np.array([0, 0, 3, 6], dtype=np.uint32)}),
        ("zip_off_end", {"zip_off": np.array([0, 1, 3, 5], dtype=np.uint32)}),
        ("hosp_oob", {"row_hosp": np.array([0, 0, 3, 0, 1, 2], dtype=np.uint32)}),
        ("hosp_dup", {"row_hosp": np.array([0, 1, 1, 0, 1, 2], dtype=np.uint32)}),
        ("hosp_unsorted", {"row_hosp": np.array([0, 1, 0, 0, 1, 2], dtype=np.uint32)}),
    ]
    for name, ov in bad_cases:
        inp = _make_small_valid_bin(tmp_path / f"dom_{name}.bin", **ov)
        r = subprocess.run(
            [str(exe), str(inp), str(tmp_path / f"o_{name}.bin")],
            capture_output=True,
            check=False,
        )
        assert r.returncode == 7, f"{exe.name} case={name}: expected rc=7, got {r.returncode}"

    # Also test mode=1 ln_2d probe domain guards (NaN, +-Inf, 0, negative)
    for lname, xbad in [
        ("ln_nan", np.array([0.5, math.nan])),
        ("ln_pinf", np.array([0.5, math.inf])),
        ("ln_ninf", np.array([0.5, -math.inf])),
        ("ln_zero", np.array([0.5, 0.0])),
        ("ln_neg", np.array([0.5, -1.0])),
    ]:
        inp = pack_ln_probe_bin(tmp_path / f"{lname}.bin", xbad)
        r = subprocess.run(
            [str(exe), str(inp), str(tmp_path / f"o_{lname}.bin")],
            capture_output=True,
            check=False,
        )
        assert r.returncode == 7, f"{exe.name} case={lname}: expected rc=7, got {r.returncode}"

    # Finite-input arithmetic overflow & 1/(1 - s_a) division-by-zero guards -> exit(7), NEVER exit(0) with Inf/NaN!
    for ov_name, ov_cases in [
        ("sa_rounds_to_1", np.array([1e17, 1.0], dtype=np.float64)),
        ("hhi_overflow_1e305", np.array([1e305, 1e305], dtype=np.float64)),
        ("nz_overflow_1e308", np.array([1e308, 1e308], dtype=np.float64)),
    ]:
        inp = pack_input_bin(
            tmp_path / f"ov_{ov_name}.bin",
            H=2,
            zip_off=np.array([0, 2], dtype=np.uint32),
            row_hosp=np.array([0, 1], dtype=np.uint32),
            row_cases=ov_cases,
        )
        outp = tmp_path / f"o_ov_{ov_name}_{exe.name}.bin"
        r = subprocess.run([str(exe), str(inp), str(outp)], capture_output=True, check=False)
        assert r.returncode == 7, f"{exe.name} case={ov_name}: expected rc=7, got {r.returncode}"
        assert not outp.exists(), f"{exe.name} case={ov_name}: output file must not be written on exit 7"


# =============================================================================
# 2. Direct Binary `ln_2d` ULP Verification vs 50-Digit Decimal (Normals + Subnormals)
# =============================================================================


@pytest.mark.parametrize("exe", ALL_BINS)
def test_direct_binary_ln_2d_ulp_vs_decimal50(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Invoke binary directly in mode=1 across normals AND subnormals down to 2^-1074 (<= 3.0 ULP)."""
    rng = np.random.default_rng(2025)
    sub_bits = rng.integers(1, 1 << 52, size=500, dtype=np.uint64)
    subnormals = np.frombuffer(sub_bits.tobytes(), dtype="<f8").copy()
    xs = np.concatenate(
        [
            np.array(
                [
                    5e-324,  # 2^-1074 (smallest positive IEEE-754 subnormal)
                    math.nextafter(5e-324, 1.0),
                    1e-310,
                    math.nextafter(2.0**-1022, 0.0),  # largest subnormal
                    2.0**-1022,  # smallest normal
                    1e-12,
                    1e-6,
                    0.001,
                    0.01,
                    0.05,
                    0.5,
                    1.0 / math.sqrt(2.0),
                    1.0,
                    1.014865304,
                    math.sqrt(2.0),
                    math.e,
                    1.7976931348623157e308,  # DBL_MAX
                ],
                dtype=np.float64,
            ),
            subnormals,
            np.geomspace(1e-308, 1e308, 1201),
            np.linspace(1e-4, 0.9999, 1000),
            np.linspace(0.95, 1.05, 500),
        ]
    )
    inp = pack_ln_probe_bin(tmp_path / f"ln_probe_{exe.name}.bin", xs)
    out = tmp_path / f"ln_probe_out_{exe.name}.bin"
    r = subprocess.run([str(exe), str(inp), str(out)], capture_output=True, text=True, check=True)
    assert "hospwtp_ln_ok" in r.stdout
    res = read_output_bin(out)
    got = res["y"]
    assert np.all(np.isfinite(got))

    with decimal.localcontext() as ctx:
        ctx.prec = 50
        ref = np.array([float(decimal.Decimal.from_float(float(v)).ln()) for v in xs], dtype=np.float64)

    # Exact ln(1.0) == 0.0 and explicit subnormal spot checks
    assert float(got[xs == 1.0][0]) == 0.0
    assert float(got[0]) == pytest.approx(float(ref[0]), rel=1e-15)  # 5e-324 (2^-1074)
    assert float(got[2]) == pytest.approx(float(ref[2]), rel=1e-15)  # 1e-310

    mask = ref != 0.0
    ulps = np.abs(got[mask] - ref[mask]) / np.abs(np.spacing(ref[mask]))
    max_ulp = float(np.max(ulps))
    assert max_ulp <= 3.0, f"{exe.name} direct binary ln_2d max ULP {max_ulp:.3f} exceeds 3.0 ULP budget"


# =============================================================================
# 3. Edge Cases: Monopoly s -> 1 Guard, Zero-Pair Market, Duopoly Identities (ALL 3 Binaries)
# =============================================================================


@pytest.mark.parametrize("exe", ALL_BINS)
def test_monopoly_guard_and_exact_analytical_identities(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    # 1. Pure monopoly ZIPs (k_z = 1 everywhere -> P = 0 pairs, s = 1.0 capped cleanly!)
    inp_mono = pack_input_bin(
        tmp_path / f"mono_{exe.name}.bin",
        H=2,
        zip_off=np.array([0, 1, 2], dtype=np.uint32),
        row_hosp=np.array([0, 1], dtype=np.uint32),
        row_cases=np.array([500.0, 250.0], dtype=np.float64),
        s_cap=np.array([0.95, 0.99, 0.999], dtype=np.float64),
    )
    outp = tmp_path / f"mono_out_{exe.name}.bin"
    subprocess.run([str(exe), str(inp_mono), str(outp)], check=True, capture_output=True)
    res = read_output_bin(outp)
    assert res["P"] == 0 and res["E"] == 0
    assert res["n_mono_zips"] == 2
    assert np.all(np.isfinite(res["hosp_out"]))
    assert res["hosp_out"][0, 1] == pytest.approx(10000.0, rel=1e-14)
    assert res["hosp_out"][1, 1] == pytest.approx(10000.0, rel=1e-14)
    for c_idx, sc in enumerate((0.95, 0.99, 0.999)):
        assert res["hosp_out"][0, 2 + c_idx] == pytest.approx(-500.0 * math.log(1.0 - sc), rel=1e-14)

    # 2. Symmetric 2-hospital duopoly ZIP (s_a = 0.5, s_b = 0.5, N = 200) across ALL 3 binaries:
    inp_duo = pack_input_bin(
        tmp_path / f"duo_{exe.name}.bin",
        H=2,
        zip_off=np.array([0, 2], dtype=np.uint32),
        row_hosp=np.array([0, 1], dtype=np.uint32),
        row_cases=np.array([100.0, 100.0], dtype=np.float64),
        s_cap=np.array([0.95, 0.99, 0.999], dtype=np.float64),
    )
    out_duo = tmp_path / f"duo_out_{exe.name}.bin"
    subprocess.run([str(exe), str(inp_duo), str(out_duo)], check=True, capture_output=True)
    res_duo = read_output_bin(out_duo)
    assert res_duo["P"] == 1
    po = res_duo["pair_out"][0]
    assert po[0] == pytest.approx(1.0, rel=1e-15)
    assert po[1] == pytest.approx(1.0, rel=1e-15)
    assert po[2] == pytest.approx(5000.0, rel=1e-15)
    assert po[3] == pytest.approx(5000.0, rel=1e-15)
    assert po[4] == pytest.approx(10000.0, rel=1e-15)
    assert res_duo["n_ftc_flagged"] == 1 and res_duo["n_wtp_flagged"] == 1 and res_duo["n_both_flagged"] == 1
    for c_idx, sc in enumerate((0.95, 0.99, 0.999)):
        expected_dw = -200.0 * math.log(1.0 - sc) - 400.0 * math.log(2.0)
        assert po[6 + c_idx] == pytest.approx(expected_dw, rel=1e-14)
    assert po[6] < po[7] < po[8]


# =============================================================================
# 4. Full Real CMS HSAF 2025 Class-A Parity Across All 4,245 Hospitals & 48,413 Pairs
# =============================================================================


def test_real_cms_hsaf_2025_class_a_parity(tmp_path: pathlib.Path) -> None:
    _, arr = load_cms_hsaf_arrays(ROOT)
    py = run_python_oracle(arr["H"], arr["zip_off"], arr["row_hosp"], arr["row_cases"])
    inp = pack_input_bin(tmp_path / "cms2025.bin", arr["H"], arr["zip_off"], arr["row_hosp"], arr["row_cases"])

    outs: dict[str, dict] = {}
    for name, exe in [("arm64", BIN_ARM64), ("neon_c", BIN_NEON_C), ("scalar_c", BIN_SCALAR_C)]:
        outp = tmp_path / f"cms2025_{name}.bin"
        r = subprocess.run([str(exe), str(inp), str(outp)], capture_output=True, text=True, check=True)
        assert "hospwtp_ok" in r.stdout
        res = read_output_bin(outp)
        outs[name] = res

        assert res["cntfrq_hz"] > 0
        assert res["ticks"] > 0
        assert res["P"] == py["P"] == 48413
        assert res["E"] == py["E"] == 432352
        assert res["n_mono_zips"] == py["n_mono_zips"] == 5879
        assert res["n_ftc_flagged"] == py["n_ftc_flagged"] == 7271
        assert res["n_wtp_flagged"] == py["n_wtp_flagged"] == 3021
        assert res["n_both_flagged"] == py["n_both_flagged"] == 3014
        assert np.array_equal(res["pair_ids"], py["pair_ids"])
        assert np.array_equal(res["pair_flags"], py["pair_flags"])
        assert np.all(np.isfinite(res["hosp_out"]))
        assert np.all(np.isfinite(res["pair_out"]))

        h_rel = float(
            np.max(np.abs(res["hosp_out"] - py["hosp_out"]) / np.maximum(np.abs(py["hosp_out"]), 1.0))
        )
        p_rel = float(
            np.max(np.abs(res["pair_out"] - py["pair_out"]) / np.maximum(np.abs(py["pair_out"]), 1.0))
        )
        assert h_rel < 1e-12, f"{name} hosp_out Class-A parity failed: {h_rel}"
        assert p_rel < 1e-12, f"{name} pair_out Class-A parity failed: {p_rel}"

    # Verify ARM64 vs NEON-C sub-1e-14 parity
    an_h = float(
        np.max(
            np.abs(outs["arm64"]["hosp_out"] - outs["neon_c"]["hosp_out"])
            / np.maximum(np.abs(outs["neon_c"]["hosp_out"]), 1.0)
        )
    )
    an_p = float(
        np.max(
            np.abs(outs["arm64"]["pair_out"] - outs["neon_c"]["pair_out"])
            / np.maximum(np.abs(outs["neon_c"]["pair_out"]), 1.0)
        )
    )
    assert an_h < 1e-14 and an_p < 1e-14
