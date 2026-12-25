#!/usr/bin/env python3
"""Interleaved multi-rep benchmark harness, direct binary `ln_2d` ULP audit, JSON receipts & dark-mode plot.

Generates:
  - `data/benchmark_results.json` (LF-normalized receipt with binary SHA-256s, live CNTFRQ_EL0,
    interleaved compute-only timings, direct binary `ln_2d` 50-digit Decimal ULP audit,
    Class-A parity metrics, monopoly-cap sensitivity sweep, and top U.S. merger pairs)
  - `assets/hospwtp_benchmark.png` (3-panel dark-mode publication figure rendered strictly from
    `data/benchmark_results.json` + pinned CMS HSAF 2025 output)
"""

from __future__ import annotations

import decimal
import hashlib
import json
import math
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
from datetime import UTC, datetime

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.oracle import (  # noqa: E402
    DEFAULT_DHHI_THRESH,
    DEFAULT_HHI_POST_THRESH,
    DEFAULT_SCAPS,
    DEFAULT_WTP_THRESH_PCT,
    load_cms_hsaf_arrays,
    pack_input_bin,
    pack_ln_probe_bin,
    read_output_bin,
    run_python_oracle,
)

BIN_ARM64 = ROOT / "dist" / "hospwtp_arm64"
BIN_NEON_C = ROOT / "build" / "hospwtp_c_simd"
BIN_SCALAR_C = ROOT / "build" / "hospwtp_c"


def _sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _cmd_out(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True).strip()


def _run_native(exe: pathlib.Path, inp: pathlib.Path, outp: pathlib.Path) -> dict:
    subprocess.run([str(exe), str(inp), str(outp)], capture_output=True, text=True, check=True)
    return read_output_bin(outp)


def _measure_direct_ln_2d_ulp(td: pathlib.Path) -> dict:
    rng = np.random.default_rng(2025)
    sub_bits = rng.integers(1, 1 << 52, size=500, dtype=np.uint64)
    subnormals = np.frombuffer(sub_bits.tobytes(), dtype="<f8").copy()
    xs = np.concatenate(
        [
            np.array(
                [
                    5e-324,  # 2^-1074
                    math.nextafter(5e-324, 1.0),
                    1e-310,
                    math.nextafter(2.0**-1022, 0.0),
                    2.0**-1022,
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
                    1.7976931348623157e308,
                ],
                dtype=np.float64,
            ),
            subnormals,
            np.geomspace(1e-308, 1e308, 1201),
            np.linspace(1e-4, 0.9999, 1000),
            np.linspace(0.95, 1.05, 500),
        ]
    )
    inp = pack_ln_probe_bin(td / "ln_ulp_in.bin", xs)
    res_arm = _run_native(BIN_ARM64, inp, td / "ln_ulp_arm.bin")
    res_nc = _run_native(BIN_NEON_C, inp, td / "ln_ulp_nc.bin")
    res_sc = _run_native(BIN_SCALAR_C, inp, td / "ln_ulp_sc.bin")

    with decimal.localcontext() as ctx:
        ctx.prec = 50
        ref = np.array([float(decimal.Decimal.from_float(float(v)).ln()) for v in xs], dtype=np.float64)

    mask = ref != 0.0
    out: dict[str, dict] = {}
    for name, res in (("arm64", res_arm), ("neon_c", res_nc), ("scalar_c", res_sc)):
        got = res["y"]
        ulps = np.abs(got[mask] - ref[mask]) / np.abs(np.spacing(ref[mask]))
        rel = np.abs(got[mask] - ref[mask]) / np.abs(ref[mask])
        out[name] = {
            "n_points": int(len(xs)),
            "n_subnormal_points": int(np.sum(xs < 2.0**-1022)),
            "max_ulp": float(np.max(ulps)),
            "p99_ulp": float(np.percentile(ulps, 99)),
            "median_ulp": float(np.median(ulps)),
            "max_rel_err": float(np.max(rel)),
            "ln_one_exact": bool(float(got[xs == 1.0][0]) == 0.0),
            "ln_min_subnormal_5e324": float(got[0]),
            "ln_min_subnormal_ref": float(ref[0]),
        }
    return out


def _ieee_ulp_diff(a_arr: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 ULP distance between two finite float64 arrays."""
    au = np.ascontiguousarray(a_arr, dtype=np.float64).view(np.uint64)
    bu = np.ascontiguousarray(b_arr, dtype=np.float64).view(np.uint64)
    sign = np.uint64(1 << 63)
    ao = np.where((au & sign) != 0, (~au).astype(np.uint64), au | sign)
    bo = np.where((bu & sign) != 0, (~bu).astype(np.uint64), bu | sign)
    return np.where(ao >= bo, ao - bo, bo - ao)


def _diff_stats(a_arr: np.ndarray, b_arr: np.ndarray) -> dict:
    abs_d = np.abs(a_arr - b_arr)
    rel_floored = abs_d / np.maximum(np.abs(b_arr), 1.0)
    nz = b_arr != 0.0
    max_rel_nz = float(np.max(abs_d[nz] / np.abs(b_arr[nz]))) if np.any(nz) else 0.0
    ulps = _ieee_ulp_diff(a_arr, b_arr)
    n_diff = int(np.sum(a_arr != b_arr))
    max_abs = float(np.max(abs_d))
    max_rel_f = float(np.max(rel_floored))
    pclass = "A" if max_rel_f < 1e-12 else ("B" if max_rel_f < 1e-9 else "C")
    return {
        "max_abs": max_abs,
        "max_rel": max_rel_f,
        "max_rel_floored": max_rel_f,
        "max_rel_nonzero": max_rel_nz,
        "max_ulp": int(np.max(ulps)) if ulps.size else 0,
        "n_differing": n_diff,
        "n_total": int(a_arr.size),
        "parity_class": pclass,
    }


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= np.mean(rx)
    ry -= np.mean(ry)
    denom = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0.0 else 0.0


def _short_hosp_name(raw_name: str) -> str:
    """Derive concise, readable chart label dynamically from CMS facility name (zero hardcoding)."""
    words = raw_name.strip().split()
    drop_tail = {"HOSPITAL", "MEDICAL", "CENTER", "CENTERS", "HEALTHCARE", "SYSTEM", "INC", "SERVICES", "REGIONAL"}
    cleaned = [w for w in words if w != "-"]
    while len(cleaned) > 2 and cleaned[-1] in drop_tail:
        cleaned.pop()
    label = " ".join(cleaned[:3]).title()
    for abbr in ("Uf", "Hca", "Uch", "Nc", "St"):
        label = label.replace(f"{abbr} ", f"{abbr.upper()} " if abbr != "St" else "St. ")
        if label.startswith(f"{abbr}-"):
            label = f"{abbr.upper()}-" + label[len(abbr) + 1 :]
    if len(label) > 22:
        label = label[:21].rstrip() + "…"
    return label


def _format_pair_label(rec: dict, sep: str = "+\n") -> str:
    a = _short_hosp_name(rec["hospital_a"])
    b = _short_hosp_name(rec["hospital_b"])
    st = rec["state_a"] if rec["state_a"] == rec["state_b"] else f"{rec['state_a']}/{rec['state_b']}"
    return f"{a} {sep}{b} ({st})"


def run_benchmarks_and_plot(reps: int = 12) -> dict:
    hospitals, arr = load_cms_hsaf_arrays(ROOT)
    H, Z, M = int(arr["H"]), int(arr["Z"]), int(arr["M"])
    zip_off = arr["zip_off"]
    row_hosp = arr["row_hosp"]
    row_cases = arr["row_cases"]

    engine_map: dict[str, pathlib.Path | None] = {
        "arm64": BIN_ARM64,
        "neon_c": BIN_NEON_C,
        "scalar_c": BIN_SCALAR_C,
        "python": None,
    }
    # Full S_3 permutation schedule over the 3 native engines (with Python trailing each round)
    # so every native engine equally often follows Python's large NumPy allocation (zero carry-over bias).
    s3_orders = [
        ("arm64", "neon_c", "scalar_c", "python"),
        ("neon_c", "arm64", "scalar_c", "python"),
        ("scalar_c", "arm64", "neon_c", "python"),
        ("scalar_c", "neon_c", "arm64", "python"),
        ("arm64", "scalar_c", "neon_c", "python"),
        ("neon_c", "scalar_c", "arm64", "python"),
    ]

    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        inp = pack_input_bin(
            td / "cms_hsaf_2025.bin",
            H,
            zip_off,
            row_hosp,
            row_cases,
            s_cap=DEFAULT_SCAPS,
            wtp_thresh_pct=DEFAULT_WTP_THRESH_PCT,
            hhi_post_thresh=DEFAULT_HHI_POST_THRESH,
            dhhi_thresh=DEFAULT_DHHI_THRESH,
        )

        # Warmup (1 round excluded from timing)
        print("Warming up all 4 engines...")
        for name, exe in engine_map.items():
            if exe is not None:
                _run_native(exe, inp, td / f"warm_{name}.bin")
            else:
                run_python_oracle(H, zip_off, row_hosp, row_cases)

        # Balanced S_3 interleaved equal-rep benchmark rounds (cancels post-Python cache carry-over)
        print(f"Benchmarking CMS HSAF 2025 full nationwide merger screen (reps={reps}, balanced S_3 order)...")
        times_ms: dict[str, list[float]] = {k: [] for k in ("arm64", "neon_c", "scalar_c", "python")}
        ticks_rec: dict[str, list[int]] = {k: [] for k in ("arm64", "neon_c", "scalar_c")}
        cntfrq_rec: dict[str, int] = {}
        round_orders: list[list[str]] = []
        last_res: dict[str, dict] = {}

        for r in range(reps):
            order_names = list(s3_orders[r % len(s3_orders)])
            round_orders.append(order_names)
            for name in order_names:
                exe = engine_map[name]
                if exe is not None:
                    res = _run_native(exe, inp, td / f"run_{name}_{r}.bin")
                    times_ms[name].append(res["elapsed_ms"])
                    ticks_rec[name].append(int(res["ticks"]))
                    cntfrq_rec[name] = int(res["cntfrq_hz"])
                    last_res[name] = res
                else:
                    py_res = run_python_oracle(H, zip_off, row_hosp, row_cases)
                    times_ms["python"].append(py_res["elapsed_ms"])
                    last_res["python"] = py_res
            print(
                f"  round {r + 1}/{reps} ({','.join(round_orders[-1])}): "
                f"arm64={times_ms['arm64'][-1]:.2f} ms, "
                f"neon_c={times_ms['neon_c'][-1]:.2f} ms, "
                f"scalar_c={times_ms['scalar_c'][-1]:.2f} ms, "
                f"python={times_ms['python'][-1]:.2f} ms"
            )

        # Direct binary ln_2d 50-digit Decimal ULP audit (normals + subnormals)
        ln_ulp = _measure_direct_ln_2d_ulp(td)

    arm = last_res["arm64"]
    nc = last_res["neon_c"]
    sc = last_res["scalar_c"]
    py = last_res["python"]

    # Hardware, disassembly & Mach-O load-command metadata
    dis = _cmd_out(["otool", "-tvj", str(BIN_ARM64)])
    dis_lines = [ln for ln in dis.splitlines() if ln.startswith("00000001")]
    neon_2d_lines = [ln for ln in dis_lines if ".2d" in ln]
    fp64_mnems = ("fadd", "fsub", "fmul", "fdiv", "fmla", "fmls", "fmin", "fmax", "fneg", "fsqrt", "scvtf", "faddp")
    neon_2d_fp64 = sum(
        1 for ln in neon_2d_lines if len(ln.split("\t")) >= 3 and ln.split("\t")[2].strip().split(".")[0] in fp64_mnems
    )
    neon_2d_int_perm = len(neon_2d_lines) - neon_2d_fp64
    otool_l_lines = _cmd_out(["otool", "-L", str(BIN_ARM64)]).splitlines()[1:]
    dylib_load_cmds = [ln.strip().split(" ")[0] for ln in otool_l_lines if ln.strip()]
    cpu_brand = _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"])
    clang_ver = _cmd_out(["clang", "--version"]).splitlines()[0]

    med_ms = {k: float(statistics.median(v)) for k, v in times_ms.items()}
    E_val = int(arm["E"])
    P_val = int(arm["P"])

    # Exact ZIP structure & cap-boundary diagnostics from raw CSR arrays
    zip_counts = np.diff(zip_off)
    n_two_hosp_zips = int(np.sum(zip_counts == 2))
    zip_ids = np.repeat(np.arange(Z, dtype=np.int64), zip_counts)
    N_per_zip = np.add.reduceat(row_cases, zip_off[:-1])
    row_s = row_cases / N_per_zip[zip_ids]
    multi_z_mask = zip_counts >= 2

    # Compute exact capped multi-hospital ZIPs and negative ZIP-pair contributions per s_cap
    capped_multi_zips_per_cap: list[int] = []
    neg_contribs_per_cap: list[int] = []
    neg_pairs_any_per_cap: list[int] = []
    for sc_val in DEFAULT_SCAPS:
        capped_z = 0
        neg_contribs = 0
        neg_pair_keys: set[tuple[int, int]] = set()
        for z_idx in np.flatnonzero(multi_z_mask):
            s0 = int(zip_off[z_idx])
            s1 = int(zip_off[z_idx + 1])
            sz = row_s[s0:s1]
            if float(np.max(sz)) >= float(sc_val):
                capped_z += 1
            hz = row_hosp[s0:s1]
            k = s1 - s0
            for i in range(k):
                sa_e = min(float(sz[i]), float(sc_val))
                for j in range(i + 1, k):
                    sb_e = min(float(sz[j]), float(sc_val))
                    sum_e = min(float(sz[i] + sz[j]), float(sc_val))
                    ratio = (1.0 - sum_e) / ((1.0 - sa_e) * (1.0 - sb_e))
                    if ratio > 1.0:
                        neg_contribs += 1
                        neg_pair_keys.add((int(hz[i]), int(hz[j])))
        capped_multi_zips_per_cap.append(capped_z)
        neg_contribs_per_cap.append(neg_contribs)
        neg_pairs_any_per_cap.append(len(neg_pair_keys))

    # Empirical summaries from ARM64 verified output
    hosp_out = arm["hosp_out"]  # [H, 5]: Q, HHI, WTP(0.95), WTP(0.99), WTP(0.999)
    pair_ids = arm["pair_ids"]  # [P, 2]
    pair_flags = arm["pair_flags"]  # [P]
    pair_out = arm["pair_out"]  # [P, 12]: Dab, Dba, preHHI, dHHI, postHHI, shared_zips, dWTP(3), pct_dWTP(3)

    names_arr = hospitals["facility_name"].to_numpy()
    cities_arr = hospitals["city"].to_numpy()
    states_arr = hospitals["state"].to_numpy()
    fids_arr = hospitals["facility_id"].to_numpy()

    def _pair_record(idx: int) -> dict:
        a = int(pair_ids[idx, 0])
        b = int(pair_ids[idx, 1])
        po = pair_out[idx]
        return {
            "facility_id_a": str(fids_arr[a]),
            "hospital_a": str(names_arr[a]),
            "city_a": str(cities_arr[a]),
            "state_a": str(states_arr[a]),
            "discharges_a": int(round(hosp_out[a, 0])),
            "facility_id_b": str(fids_arr[b]),
            "hospital_b": str(names_arr[b]),
            "city_b": str(cities_arr[b]),
            "state_b": str(states_arr[b]),
            "discharges_b": int(round(hosp_out[b, 0])),
            "shared_zips": int(round(po[5])),
            "diversion_a_to_b": float(po[0]),
            "diversion_b_to_a": float(po[1]),
            "pre_hhi": float(po[2]),
            "delta_hhi": float(po[3]),
            "post_hhi": float(po[4]),
            "delta_wtp_095": float(po[6]),
            "delta_wtp_099": float(po[7]),
            "delta_wtp_0999": float(po[8]),
            "pct_delta_wtp_095": float(po[9]),
            "pct_delta_wtp_099": float(po[10]),
            "pct_delta_wtp_0999": float(po[11]),
            "guidelines_hhi_screen_flagged": bool(pair_flags[idx] & 1),
            "wtp_5pct_flagged": bool(pair_flags[idx] & 2),
        }

    top_abs_idx = np.argsort(pair_out[:, 7])[::-1][:15]
    top_abs_pairs = [_pair_record(int(i)) for i in top_abs_idx]

    qa_all = hosp_out[pair_ids[:, 0], 0]
    qb_all = hosp_out[pair_ids[:, 1], 0]
    large_mask = (qa_all >= 2000.0) & (qb_all >= 2000.0)
    large_idx = np.flatnonzero(large_mask)
    top_pct_large_idx = large_idx[np.argsort(pair_out[large_idx, 10])[::-1][:10]]
    top_pct_large_pairs = [_pair_record(int(i)) for i in top_pct_large_idx]

    # Sensitivity sweep across s_cap in {0.95, 0.99, 0.999}
    sensitivity = []
    for c_idx, sc_val in enumerate(DEFAULT_SCAPS):
        dw = pair_out[:, 6 + c_idx]
        pct = pair_out[:, 9 + c_idx]
        wtp_h = hosp_out[:, 2 + c_idx]
        is_ftc = (pair_flags & 1) != 0
        is_5 = pct >= 5.0
        is_10 = pct >= 10.0
        sensitivity.append(
            {
                "s_cap": float(sc_val),
                "total_standalone_wtp": float(np.sum(wtp_h)),
                "median_hospital_wtp": float(np.median(wtp_h)),
                "n_pairs_pct_wtp_ge_5": int(np.sum(is_5)),
                "n_pairs_pct_wtp_ge_10": int(np.sum(is_10)),
                "n_pairs_both_hhi_screen_and_wtp_ge_5": int(np.sum(is_ftc & is_5)),
                "n_capped_multi_hosp_zips": capped_multi_zips_per_cap[c_idx],
                "n_neg_zip_pair_contribs": neg_contribs_per_cap[c_idx],
                "n_pairs_with_any_neg_contrib": neg_pairs_any_per_cap[c_idx],
                "n_pairs_negative_dwtp": int(np.sum(dw < 0.0)),
                "median_pct_dwtp": float(np.median(pct)),
                "p90_pct_dwtp": float(np.percentile(pct, 90)),
                "p99_pct_dwtp": float(np.percentile(pct, 99)),
                "max_abs_dwtp": float(np.max(dw)),
                "max_pct_dwtp": float(np.max(pct)),
            }
        )

    # Rank correlations & direction of %dWTP change when raising s_cap 0.99 -> 0.999
    top20_95 = set(np.argsort(pair_out[:, 6])[::-1][:20].tolist())
    top20_99 = set(np.argsort(pair_out[:, 7])[::-1][:20].tolist())
    top20_999 = set(np.argsort(pair_out[:, 8])[::-1][:20].tolist())
    pct_dec_99_999 = int(np.sum(pair_out[:, 11] < pair_out[:, 10]))
    pct_inc_99_999 = int(np.sum(pair_out[:, 11] > pair_out[:, 10]))

    # Guidelines HHI-threshold descriptive screen quadrants at ref cap s_cap = 0.99
    is_ftc = (pair_flags & 1) != 0
    is_wtp5 = (pair_flags & 2) != 0
    quadrants = {
        "neither": int(np.sum(~is_ftc & ~is_wtp5)),
        "guidelines_hhi_screen_only": int(np.sum(is_ftc & ~is_wtp5)),
        "wtp_5pct_only": int(np.sum(~is_ftc & is_wtp5)),
        "both_hhi_screen_and_wtp_5pct": int(np.sum(is_ftc & is_wtp5)),
    }

    bench = {
        "schema_version": 2,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "cpu": cpu_brand,
            "os": f"macOS {platform.mac_ver()[0]}",
            "arch": platform.machine(),
            "clang": clang_ver,
            "python": platform.python_version(),
        },
        "dataset": {
            "source": "CMS Hospital Service Area (CY 2025, Medicare FFS + Medicare Advantage) + CMS Hospital General Information (Oct 2026)",
            "H_hospitals": H,
            "Z_zips": Z,
            "M_zip_hosp_rows": M,
            "C_monopoly_caps": int(len(DEFAULT_SCAPS)),
            "s_caps": [float(x) for x in DEFAULT_SCAPS],
            "P_overlapping_pairs": P_val,
            "E_pair_zip_cooccurrences": E_val,
            "n_monopoly_zips": int(arm["n_mono_zips"]),
            "n_two_hospital_zips": n_two_hosp_zips,
            "total_discharges": int(round(arm["total_discharges"])),
            "median_hospital_hhi": float(np.median(hosp_out[:, 1])),
            "mean_hospital_hhi": float(np.mean(hosp_out[:, 1])),
            "discharge_weighted_mean_hhi": float(
                np.sum(hosp_out[:, 0] * hosp_out[:, 1]) / np.sum(hosp_out[:, 0])
            ),
        },
        "binary_receipts": {
            "arm64": {
                "path": "dist/hospwtp_arm64",
                "bytes": int(BIN_ARM64.stat().st_size),
                "instructions": len(dis_lines),
                "neon_2d_opcodes": len(neon_2d_lines),
                "neon_2d_fp64_arith": neon_2d_fp64,
                "neon_2d_int_perm": neon_2d_int_perm,
                "dylib_load_commands": dylib_load_cmds,
                "sha256": _sha256(BIN_ARM64),
                "cntfrq_hz": cntfrq_rec["arm64"],
            },
            "neon_c": {
                "path": "build/hospwtp_c_simd",
                "bytes": int(BIN_NEON_C.stat().st_size),
                "sha256": _sha256(BIN_NEON_C),
                "cntfrq_hz": cntfrq_rec["neon_c"],
            },
            "scalar_c": {
                "path": "build/hospwtp_c",
                "bytes": int(BIN_SCALAR_C.stat().st_size),
                "sha256": _sha256(BIN_SCALAR_C),
                "cntfrq_hz": cntfrq_rec["scalar_c"],
            },
        },
        "benchmarks": {
            "reps": reps,
            "order_protocol": "balanced_s3_permutations_per_round",
            "round_orders": round_orders,
            "timing_scope_note": "Native binaries exclude open/mmap, validation, and MAP_ANON workspace allocations from CNTVCT_EL0 timing; Python/NumPy allocates intermediate arrays inside perf_counter_ns. Scalar-C calls libm log() while ARM64 and NEON-C use identical degree-19 branch-free ln_2d.",
            "workload": f"CMS HSAF 2025 Nationwide Screen ({H:,} hospitals, {Z:,} ZIPs, {P_val:,} pairs, {E_val:,} co-occ x {len(DEFAULT_SCAPS)} caps)",
            "rounds_ms": times_ms,
            "rounds_ticks": ticks_rec,
            "median_ms": med_ms,
            "min_ms": {k: float(min(v)) for k, v in times_ms.items()},
            "throughput_coocc_per_sec": {
                k: float((E_val * len(DEFAULT_SCAPS)) / (med_ms[k] / 1000.0)) for k in med_ms
            },
            "speedup": {
                "arm64_vs_neon_c": float(med_ms["neon_c"] / med_ms["arm64"]),
                "arm64_vs_scalar_c": float(med_ms["scalar_c"] / med_ms["arm64"]),
                "arm64_vs_python": float(med_ms["python"] / med_ms["arm64"]),
            },
        },
        "parity": {
            "hosp_out": {
                "arm64_vs_neon_c": _diff_stats(arm["hosp_out"], nc["hosp_out"]),
                "arm64_vs_scalar_c": _diff_stats(arm["hosp_out"], sc["hosp_out"]),
                "arm64_vs_python": _diff_stats(arm["hosp_out"], py["hosp_out"]),
                "neon_c_vs_python": _diff_stats(nc["hosp_out"], py["hosp_out"]),
                "scalar_c_vs_python": _diff_stats(sc["hosp_out"], py["hosp_out"]),
            },
            "pair_out": {
                "arm64_vs_neon_c": _diff_stats(arm["pair_out"], nc["pair_out"]),
                "arm64_vs_scalar_c": _diff_stats(arm["pair_out"], sc["pair_out"]),
                "arm64_vs_python": _diff_stats(arm["pair_out"], py["pair_out"]),
                "neon_c_vs_python": _diff_stats(nc["pair_out"], py["pair_out"]),
                "scalar_c_vs_python": _diff_stats(sc["pair_out"], py["pair_out"]),
            },
        },
        "direct_binary_ln_2d_ulp_vs_decimal50": ln_ulp,
        "screening_summary_ref_099": {
            "guidelines_hhi_screen_thresholds": {
                "post_hhi_gt": DEFAULT_HHI_POST_THRESH,
                "delta_hhi_gt": DEFAULT_DHHI_THRESH,
                "pct_delta_wtp_ge": DEFAULT_WTP_THRESH_PCT,
            },
            "n_hhi_screen_flagged": int(arm["n_ftc_flagged"]),
            "n_wtp_flagged": int(arm["n_wtp_flagged"]),
            "n_both_flagged": int(arm["n_both_flagged"]),
            "quadrants": quadrants,
            "top20_overlap_095_vs_099": int(len(top20_95 & top20_99)),
            "top20_overlap_099_vs_0999": int(len(top20_99 & top20_999)),
            "spearman_dwtp_095_vs_099": _spearman_corr(pair_out[:, 6], pair_out[:, 7]),
            "spearman_dwtp_099_vs_0999": _spearman_corr(pair_out[:, 7], pair_out[:, 8]),
            "spearman_pct_dwtp_095_vs_099": _spearman_corr(pair_out[:, 9], pair_out[:, 10]),
            "spearman_pct_dwtp_099_vs_0999": _spearman_corr(pair_out[:, 10], pair_out[:, 11]),
            "n_pairs_pct_dwtp_decreased_099_to_0999": pct_dec_99_999,
            "n_pairs_pct_dwtp_increased_099_to_0999": pct_inc_99_999,
        },
        "sensitivity_s_cap": sensitivity,
        "top_15_pairs_by_abs_dwtp": top_abs_pairs,
        "top_10_large_pairs_by_pct_dwtp": top_pct_large_pairs,
    }

    out_json = ROOT / "data" / "benchmark_results.json"
    out_json.write_bytes((json.dumps(bench, indent=2) + "\n").encode("utf-8"))
    print(f"Wrote {out_json.relative_to(ROOT)} ({out_json.stat().st_size:,} B)")

    render_benchmark_chart(bench, pair_out, pair_flags, ROOT / "assets" / "hospwtp_benchmark.png")
    return bench


def render_benchmark_chart(
    bench: dict,
    pair_out: np.ndarray,
    pair_flags: np.ndarray,
    out_png: pathlib.Path,
) -> None:
    """Render 3-panel publication dark-mode chart strictly from `bench` and verified ARM64 output."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "xtick.color": "#94A3B8",
            "ytick.color": "#94A3B8",
            "text.color": "#E2E8F0",
        }
    )

    fig = plt.figure(figsize=(18.0, 5.8), dpi=160, facecolor="#0B0F17")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.05, 1.0], wspace=0.28, left=0.055, right=0.98, top=0.82, bottom=0.14)

    ds = bench["dataset"]
    bm = bench["benchmarks"]
    arm_rec = bench["binary_receipts"]["arm64"]

    fig.suptitle(
        f"CMS HSAF 2025 Nationwide Hospital Merger Descriptive Screen ({ds['H_hospitals']:,} Hospitals, {ds['P_overlapping_pairs']:,} Overlapping Pairs)",
        fontsize=14.3,
        fontweight="bold",
        color="#F8FAFC",
        y=0.955,
    )
    fig.text(
        0.5,
        0.892,
        f"Capps–Dranove–Satterthwaite Semiparametric ΔWTP + Patient Diversion + 2023 Guidelines HHI-Threshold Screen  •  "
        f"Raw ARM64 NEON ({arm_rec['bytes'] / 1024:.2f} KiB, {arm_rec['neon_2d_opcodes']} .2d ops, 0 libc) on {bench['environment']['cpu']}",
        ha="center",
        fontsize=9.6,
        color="#94A3B8",
    )

    # ---------------- Panel A: ΔHHI vs %ΔWTP (s_cap=0.99) Screening Map ----------------
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#0F172A")
    dhhi = pair_out[:, 3]
    pct99 = pair_out[:, 10]
    is_ftc = (pair_flags & 1) != 0
    is_wtp = (pair_flags & 2) != 0
    m_neither = ~is_ftc & ~is_wtp
    m_ftc_only = is_ftc & ~is_wtp
    m_both = is_ftc & is_wtp
    m_wtp_only = ~is_ftc & is_wtp

    ax1.scatter(dhhi[m_neither], pct99[m_neither], s=3.5, alpha=0.22, color="#475569", edgecolors="none", label=f"Below thresholds ({int(np.sum(m_neither)):,})", rasterized=True)
    ax1.scatter(dhhi[m_ftc_only], pct99[m_ftc_only], s=5.5, alpha=0.45, color="#F59E0B", edgecolors="none", label=f"HHI screen only ({int(np.sum(m_ftc_only)):,})", rasterized=True)
    if np.any(m_wtp_only):
        ax1.scatter(dhhi[m_wtp_only], pct99[m_wtp_only], s=14.0, alpha=0.9, color="#38BDF8", edgecolors="none", label=f"%ΔWTP ≥ 5% only ({int(np.sum(m_wtp_only)):,})", zorder=4)
    ax1.scatter(dhhi[m_both], pct99[m_both], s=7.0, alpha=0.68, color="#F43F5E", edgecolors="none", label=f"HHI screen + %ΔWTP ≥ 5% ({int(np.sum(m_both)):,})", zorder=5, rasterized=True)

    ax1.axvline(100.0, color="#F59E0B", ls="--", lw=1.0, alpha=0.8)
    ax1.axhline(5.0, color="#38BDF8", ls="--", lw=1.0, alpha=0.8)

    # Annotate top hypothetical pairs dynamically from benchmark_results.json (zero hardcoded names!)
    top_abs = bench["top_15_pairs_by_abs_dwtp"]
    top_pct = bench["top_10_large_pairs_by_pct_dwtp"]
    callouts = [
        (top_abs[0], _format_pair_label(top_abs[0], sep="+\n"), (-125, -34)),
        (top_abs[1], _format_pair_label(top_abs[1], sep="+\n"), (-125, 10)),
        (top_pct[0], _format_pair_label(top_pct[0], sep="+\n"), (-135, -6)),
    ]
    for rec, lbl, offset in callouts:
        ax1.scatter([rec["delta_hhi"]], [rec["pct_delta_wtp_099"]], s=36, color="#FACC15", edgecolor="#0B0F17", lw=0.8, zorder=7)
        ax1.annotate(
            lbl,
            xy=(rec["delta_hhi"], rec["pct_delta_wtp_099"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.5,
            color="#F8FAFC",
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#FACC15", lw=0.9),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#1E293B", edgecolor="#475569", lw=0.6, alpha=0.92),
            zorder=8,
        )

    ax1.set_title("A. Patient-Weighted ΔHHI Screen vs. %ΔWTP (Hypothetical Pairs)", fontsize=10.2, fontweight="bold", color="#F8FAFC", pad=10)
    ax1.set_xlabel("Patient-Weighted ΔHHI (0–10,000 scale)", fontsize=9.2, color="#CBD5E1")
    ax1.set_ylabel("Merger Bargaining Leverage Gain %ΔWTP (s_cap = 0.99)", fontsize=9.2, color="#CBD5E1")
    ax1.set_xlim(-80, 5200)
    ax1.set_ylim(-5, 195)
    ax1.grid(color="#1E293B", lw=0.6)
    ax1.legend(loc="upper left", fontsize=7.5, facecolor="#0B0F17", edgecolor="#334155", framealpha=0.92, markerscale=1.6)

    # ---------------- Panel B: Monopoly Share-Cap Sensitivity Sweep ----------------
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#0F172A")
    sens = bench["sensitivity_s_cap"]
    top5 = top_abs[:5]
    short_labels = [_format_pair_label(rec, sep="/\n") for rec in top5]
    y_pos = np.arange(len(top5))
    h = 0.25
    vals_95 = [p["pct_delta_wtp_095"] for p in top5]
    vals_99 = [p["pct_delta_wtp_099"] for p in top5]
    vals_999 = [p["pct_delta_wtp_0999"] for p in top5]

    ax2.barh(y_pos + h, vals_95, height=h, color="#38BDF8", label=f"s_cap = 0.95 ({sens[0]['n_pairs_pct_wtp_ge_5']:,} ≥5%)")
    ax2.barh(y_pos, vals_99, height=h, color="#10B981", label=f"s_cap = 0.99 ({sens[1]['n_pairs_pct_wtp_ge_5']:,} ≥5%)")
    ax2.barh(y_pos - h, vals_999, height=h, color="#A78BFA", label=f"s_cap = 0.999 ({sens[2]['n_pairs_pct_wtp_ge_5']:,} ≥5%)")

    for idx_b in range(len(top5)):
        ax2.text(vals_999[idx_b] + 2.5, y_pos[idx_b] - h, f"{vals_999[idx_b]:.0f}%", va="center", fontsize=7.4, color="#C4B5FD")
        ax2.text(vals_99[idx_b] + 2.5, y_pos[idx_b], f"{vals_99[idx_b]:.0f}%", va="center", fontsize=7.4, color="#6EE7B7", fontweight="bold")
        ax2.text(vals_95[idx_b] + 2.5, y_pos[idx_b] + h, f"{vals_95[idx_b]:.0f}%", va="center", fontsize=7.4, color="#7DD3FC")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_labels, fontsize=7.6, color="#E2E8F0")
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(vals_999) * 1.28)
    ax2.set_xlabel("%ΔWTP Across Monopoly Share Caps (Top-5 by ΔWTP)", fontsize=9.0, color="#CBD5E1")
    ax2.set_title("B. Monopoly Share-Cap Sensitivity (s_cap ∈ {0.95, 0.99, 0.999})", fontsize=10.2, fontweight="bold", color="#F8FAFC", pad=10)
    ax2.grid(axis="x", color="#1E293B", lw=0.6)
    ax2.legend(loc="upper right", fontsize=7.5, facecolor="#0B0F17", edgecolor="#334155", framealpha=0.92)

    # ---------------- Panel C: Interleaved Compute Latency ----------------
    ax3 = fig.add_subplot(gs[0, 2], facecolor="#0F172A")
    med = bm["median_ms"]
    sp = bm["speedup"]
    eng_labels = [
        f"Raw ARM64 NEON\n({arm_rec['bytes'] / 1024:.1f} KiB, 0 libc)",
        "NEON-C Intrinsics\n(clang -O3)",
        "Scalar C (libm log)\n(-fno-tree-vectorize)",
        "Python NumPy\n(incl. array alloc)",
    ]
    eng_vals = [med["arm64"], med["neon_c"], med["scalar_c"], med["python"]]
    eng_cols = ["#10B981", "#38BDF8", "#F59E0B", "#94A3B8"]
    x_pos = np.arange(len(eng_labels))

    bars = ax3.bar(x_pos, eng_vals, width=0.56, color=eng_cols, edgecolor="#0B0F17", lw=0.8, zorder=3)
    ax3.set_yscale("log")
    ax3.set_ylim(1.0, max(eng_vals) * 3.2)
    ax3.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} ms"))
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(eng_labels, fontsize=7.7, color="#E2E8F0")
    ax3.set_ylabel("Median Compute Latency (ms, log scale)", fontsize=9.0, color="#CBD5E1")
    ax3.set_title(f"C. Rotated Interleaved Latency (reps={bm['reps']}, Class-A)", fontsize=10.2, fontweight="bold", color="#F8FAFC", pad=10)
    ax3.grid(axis="y", color="#1E293B", lw=0.6, zorder=1)

    notes = [
        f"{eng_vals[0]:.2f} ms\n(baseline)",
        f"{eng_vals[1]:.2f} ms\n({sp['arm64_vs_neon_c']:.2f}×)",
        f"{eng_vals[2]:.2f} ms\n({sp['arm64_vs_scalar_c']:.2f}×)",
        f"{eng_vals[3]:.1f} ms\n({sp['arm64_vs_python']:.1f}×)",
    ]
    for bar, note, col in zip(bars, notes, eng_cols, strict=True):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.15,
            note,
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color=col,
        )

    ulp_arm = bench["direct_binary_ln_2d_ulp_vs_decimal50"]["arm64"]["max_ulp"]
    p_rel = bench["parity"]["pair_out"]["arm64_vs_python"]["max_rel_floored"]
    fig.text(
        0.5,
        0.02,
        f"Source: CMS HSAF 2025 (Medicare FFS + MA) & Hospital General Info (Oct 2026)  •  "
        f"Class-A parity vs Python: max rel {p_rel:.2e}  •  Direct binary ln_2d max error: {ulp_arm:.2f} ULP (incl. subnormals)  •  "
        f"Native CNTVCT_EL0 (live CNTFRQ_EL0)",
        ha="center",
        fontsize=8.0,
        color="#64748B",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, facecolor="#0B0F17")
    plt.close(fig)
    print(f"Wrote {out_png.relative_to(ROOT)} ({out_png.stat().st_size:,} B)")


if __name__ == "__main__":
    run_benchmarks_and_plot(reps=12)
