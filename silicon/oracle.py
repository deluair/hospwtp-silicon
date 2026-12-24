"""Binary I/O packing/unpacking and independent Python/NumPy reference oracle for hospwtp-silicon."""

from __future__ import annotations

import pathlib
import struct
import time

import numpy as np
import pandas as pd

IN_MAGIC = b"HOSPWTPI"
OUT_MAGIC = b"HOSPWTPO"
HEADER_IN_FMT = "<8sIIIIII3dQ"  # 64 bytes
HEADER_OUT_FMT = "<8sIIIIIIQQQQQQQQdQQQ"  # 128 bytes
assert struct.calcsize(HEADER_IN_FMT) == 64
assert struct.calcsize(HEADER_OUT_FMT) == 128

DEFAULT_SCAPS = np.array([0.95, 0.99, 0.999], dtype=np.float64)
DEFAULT_WTP_THRESH_PCT = 5.0
DEFAULT_HHI_POST_THRESH = 1800.0
DEFAULT_DHHI_THRESH = 100.0


def load_cms_hsaf_arrays(root: pathlib.Path) -> tuple[pd.DataFrame, dict[str, np.ndarray | int]]:
    """Load pinned CMS HSAF 2025 + Hospital General Info CSVs into CSR arrays."""
    hospitals = pd.read_csv(root / "data" / "cms_hospitals_2026.csv", dtype={"facility_id": str, "zip_code": str})
    hsaf = pd.read_csv(root / "data" / "cms_hsaf_2025_acute.csv", dtype={"zip_code": str, "facility_id": str})

    H = len(hospitals)
    zip_idx = hsaf["zip_idx"].to_numpy(dtype=np.uint32)
    Z = int(zip_idx[-1]) + 1 if len(zip_idx) > 0 else 0
    counts = np.bincount(zip_idx, minlength=Z).astype(np.uint32)
    zip_off = np.zeros(Z + 1, dtype=np.uint32)
    np.cumsum(counts, out=zip_off[1:])

    row_hosp = hsaf["hosp_idx"].to_numpy(dtype=np.uint32)
    row_cases = hsaf["total_cases"].to_numpy(dtype=np.float64)
    return hospitals, {
        "H": H,
        "Z": Z,
        "M": len(row_hosp),
        "zip_off": zip_off,
        "row_hosp": row_hosp,
        "row_cases": row_cases,
    }


def pack_input_bin(
    path: pathlib.Path,
    H: int,
    zip_off: np.ndarray,
    row_hosp: np.ndarray,
    row_cases: np.ndarray,
    s_cap: np.ndarray = DEFAULT_SCAPS,
    wtp_thresh_pct: float = DEFAULT_WTP_THRESH_PCT,
    hhi_post_thresh: float = DEFAULT_HHI_POST_THRESH,
    dhhi_thresh: float = DEFAULT_DHHI_THRESH,
) -> pathlib.Path:
    """Pack CSR hospital-ZIP discharge table into 8-byte-aligned HOSPWTPI binary format."""
    z_off = np.ascontiguousarray(zip_off, dtype="<u4")
    r_hosp = np.ascontiguousarray(row_hosp, dtype="<u4")
    r_cases = np.ascontiguousarray(row_cases, dtype="<f8")
    caps = np.ascontiguousarray(s_cap, dtype="<f8")

    Z = len(z_off) - 1
    M = len(r_hosp)
    C = len(caps)
    hdr = struct.pack(
        HEADER_IN_FMT,
        IN_MAGIC,
        1,  # version
        0,  # mode = full merger screening engine
        int(H),
        int(Z),
        int(M),
        int(C),
        float(wtp_thresh_pct),
        float(hhi_post_thresh),
        float(dhhi_thresh),
        0,  # reserved
    )
    pad_z = b"\x00" * ((8 - ((len(z_off) * 4) % 8)) % 8)
    pad_m = b"\x00" * ((8 - ((len(r_hosp) * 4) % 8)) % 8)
    payload = hdr + caps.tobytes() + z_off.tobytes() + pad_z + r_hosp.tobytes() + pad_m + r_cases.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def pack_ln_probe_bin(path: pathlib.Path, x: np.ndarray) -> pathlib.Path:
    """Pack direct `ln_2d` ULP diagnostic input binary (mode=1)."""
    x_arr = np.ascontiguousarray(x, dtype="<f8")
    hdr = struct.pack(
        HEADER_IN_FMT,
        IN_MAGIC,
        1,
        1,  # mode = direct ln_2d ULP probe
        0,
        0,
        len(x_arr),
        0,
        0.0,
        0.0,
        0.0,
        0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + x_arr.tobytes())
    return path


def read_output_bin(path: pathlib.Path) -> dict:
    """Read HOSPWTPO binary output (supports both mode=0 screening and mode=1 ln_2d ULP probe)."""
    raw = path.read_bytes()
    if len(raw) < 128:
        raise ValueError(f"Output too short: {len(raw)} bytes")
    (
        magic,
        version,
        mode,
        H,
        Z,
        M,
        C,
        P,
        E,
        ticks,
        cntfrq_hz,
        n_ftc_flagged,
        n_wtp_flagged,
        n_both_flagged,
        n_mono_zips,
        total_discharges,
        hosp_stride,
        pair_stride,
        reserved,
    ) = struct.unpack_from(HEADER_OUT_FMT, raw, 0)
    if magic != OUT_MAGIC or version != 1 or reserved != 0:
        raise ValueError(f"Invalid HOSPWTPO header: magic={magic!r}, version={version}, reserved={reserved}")

    elapsed_ns = (ticks * 1_000_000_000) / cntfrq_hz if cntfrq_hz > 0 else 0.0
    elapsed_ms = elapsed_ns / 1_000_000.0

    if mode == 1:
        expected = 128 + M * 8
        if len(raw) != expected:
            raise ValueError(f"mode=1 output byte mismatch: {len(raw)} != {expected}")
        y = np.frombuffer(raw, dtype="<f8", count=M, offset=128).copy()
        return {
            "mode": 1,
            "M": M,
            "ticks": ticks,
            "cntfrq_hz": cntfrq_hz,
            "elapsed_ns": elapsed_ns,
            "elapsed_ms": elapsed_ms,
            "y": y,
        }

    off = 128
    hosp_bytes = H * hosp_stride * 8
    pair_ids_bytes = P * 8
    pair_flags_bytes = P * 8
    pair_out_bytes = P * pair_stride * 8
    expected = off + hosp_bytes + pair_ids_bytes + pair_flags_bytes + pair_out_bytes
    if len(raw) != expected:
        raise ValueError(f"mode=0 output byte mismatch: {len(raw)} != {expected}")

    hosp_out = np.frombuffer(raw, dtype="<f8", count=H * hosp_stride, offset=off).reshape(H, hosp_stride).copy()
    off += hosp_bytes
    pair_ids = np.frombuffer(raw, dtype="<u4", count=P * 2, offset=off).reshape(P, 2).copy()
    off += pair_ids_bytes
    pair_flags = np.frombuffer(raw, dtype="<u8", count=P, offset=off).copy()
    off += pair_flags_bytes
    pair_out = np.frombuffer(raw, dtype="<f8", count=P * pair_stride, offset=off).reshape(P, pair_stride).copy()

    return {
        "mode": 0,
        "H": H,
        "Z": Z,
        "M": M,
        "C": C,
        "P": P,
        "E": E,
        "ticks": ticks,
        "cntfrq_hz": cntfrq_hz,
        "elapsed_ns": elapsed_ns,
        "elapsed_ms": elapsed_ms,
        "n_ftc_flagged": n_ftc_flagged,
        "n_wtp_flagged": n_wtp_flagged,
        "n_both_flagged": n_both_flagged,
        "n_mono_zips": n_mono_zips,
        "total_discharges": total_discharges,
        "hosp_stride": hosp_stride,
        "pair_stride": pair_stride,
        "hosp_out": hosp_out,
        "pair_ids": pair_ids,
        "pair_flags": pair_flags,
        "pair_out": pair_out,
    }


def run_python_oracle(
    H: int,
    zip_off: np.ndarray,
    row_hosp: np.ndarray,
    row_cases: np.ndarray,
    s_cap: np.ndarray = DEFAULT_SCAPS,
    wtp_thresh_pct: float = DEFAULT_WTP_THRESH_PCT,
    hhi_post_thresh: float = DEFAULT_HHI_POST_THRESH,
    dhhi_thresh: float = DEFAULT_DHHI_THRESH,
) -> dict:
    """Independent Python/NumPy reference oracle matching the exact mathematical specification."""
    z_off = np.asarray(zip_off, dtype=np.int64)
    r_hosp = np.asarray(row_hosp, dtype=np.int64)
    r_cases = np.asarray(row_cases, dtype=np.float64)
    caps = np.asarray(s_cap, dtype=np.float64)

    Z = len(z_off) - 1
    M = len(r_hosp)
    C = len(caps)
    hosp_stride = 2 + C
    pair_stride = 6 + 2 * C
    c_ref = 1 if C > 1 else 0

    t0 = time.perf_counter_ns()

    # Pass 1: Standalone hospital totals, patient-weighted HHI, and WTP across all C caps
    counts = np.diff(z_off)
    n_mono_zips = int(np.sum(counts == 1))
    zip_ids = np.repeat(np.arange(Z, dtype=np.int64), counts)
    N_per_zip = np.add.reduceat(r_cases, z_off[:-1])
    total_discharges = float(np.sum(N_per_zip))

    row_N = N_per_zip[zip_ids]
    row_s = r_cases / row_N
    hhi_per_zip = 10000.0 * np.add.reduceat(row_s * row_s, z_off[:-1])
    row_hhi_z = hhi_per_zip[zip_ids]

    hosp_Q = np.bincount(r_hosp, weights=r_cases, minlength=H).astype(np.float64)
    hosp_hhi_num = np.bincount(r_hosp, weights=r_cases * row_hhi_z, minlength=H).astype(np.float64)
    hosp_HHI = np.where(hosp_Q > 0.0, hosp_hhi_num / np.where(hosp_Q > 0.0, hosp_Q, 1.0), 0.0)

    hosp_out = np.zeros((H, hosp_stride), dtype=np.float64)
    hosp_out[:, 0] = hosp_Q
    hosp_out[:, 1] = hosp_HHI
    for c_idx in range(C):
        seff = np.minimum(row_s, caps[c_idx])
        wtp_contrib = -row_N * np.log(1.0 - seff)
        hosp_out[:, 2 + c_idx] = np.bincount(r_hosp, weights=wtp_contrib, minlength=H)

    # Pass 2: All-overlapping-pairs ZIP-by-ZIP co-occurrence sweep in exact deterministic order
    # Pre-build all (a, b, z_row_a, z_row_b) co-occurrence arrays in deterministic ZIP order
    multi_z = np.flatnonzero(counts >= 2)
    E = int(np.sum(counts * (counts - 1) // 2))

    if E == 0:
        t1 = time.perf_counter_ns()
        elapsed_ns = float(t1 - t0)
        return {
            "mode": 0,
            "H": H,
            "Z": Z,
            "M": M,
            "C": C,
            "P": 0,
            "E": 0,
            "ticks": t1 - t0,
            "cntfrq_hz": 1_000_000_000,
            "elapsed_ns": elapsed_ns,
            "elapsed_ms": elapsed_ns / 1_000_000.0,
            "n_ftc_flagged": 0,
            "n_wtp_flagged": 0,
            "n_both_flagged": 0,
            "n_mono_zips": n_mono_zips,
            "total_discharges": total_discharges,
            "hosp_stride": hosp_stride,
            "pair_stride": pair_stride,
            "hosp_out": hosp_out,
            "pair_ids": np.zeros((0, 2), dtype=np.uint32),
            "pair_flags": np.zeros(0, dtype=np.uint64),
            "pair_out": np.zeros((0, pair_stride), dtype=np.float64),
        }

    idx_a = np.empty(E, dtype=np.int64)
    idx_b = np.empty(E, dtype=np.int64)
    pos = 0
    for z in multi_z:
        s0 = int(z_off[z])
        s1 = int(z_off[z + 1])
        k = s1 - s0
        ii, jj = np.triu_indices(k, k=1)
        m_cnt = len(ii)
        idx_a[pos : pos + m_cnt] = s0 + ii
        idx_b[pos : pos + m_cnt] = s0 + jj
        pos += m_cnt

    ha = r_hosp[idx_a]
    hb = r_hosp[idx_b]
    keys = (ha.astype(np.uint64) << 32) | hb.astype(np.uint64)

    # First-appearance deterministic pair ordering matching C/ARM64 single-pass hash discovery
    uniq_keys, first_idx, inv_sorted = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    P = len(order)
    rank = np.empty(P, dtype=np.int64)
    rank[order] = np.arange(P, dtype=np.int64)
    pid = rank[inv_sorted]
    ordered_keys = uniq_keys[order]

    pair_ids = np.empty((P, 2), dtype=np.uint32)
    pair_ids[:, 0] = (ordered_keys >> 32).astype(np.uint32)
    pair_ids[:, 1] = (ordered_keys & 0xFFFFFFFF).astype(np.uint32)

    sa = row_s[idx_a]
    sb = row_s[idx_b]
    qa = r_cases[idx_a]
    qb = r_cases[idx_b]
    Nz = row_N[idx_a]

    prod = sa * sb
    N_prod = Nz * prod
    div_ab_num = np.bincount(pid, weights=N_prod / (1.0 - sa), minlength=P)
    div_ba_num = np.bincount(pid, weights=N_prod / (1.0 - sb), minlength=P)
    dhhi_num = np.bincount(pid, weights=(qa + qb) * (20000.0 * prod), minlength=P)
    shared_zips = np.bincount(pid, minlength=P).astype(np.float64)

    pair_out = np.zeros((P, pair_stride), dtype=np.float64)
    pa = pair_ids[:, 0].astype(np.int64)
    pb = pair_ids[:, 1].astype(np.int64)
    Qa = hosp_Q[pa]
    Qb = hosp_Q[pb]
    Qab = Qa + Qb

    pair_out[:, 0] = div_ab_num / Qa
    pair_out[:, 1] = div_ba_num / Qb
    pre_hhi = (hosp_hhi_num[pa] + hosp_hhi_num[pb]) / Qab
    dhhi = dhhi_num / Qab
    post_hhi = pre_hhi + dhhi
    pair_out[:, 2] = pre_hhi
    pair_out[:, 3] = dhhi
    pair_out[:, 4] = post_hhi
    pair_out[:, 5] = shared_zips

    sum_s = sa + sb
    for c_idx in range(C):
        sc = caps[c_idx]
        num = 1.0 - np.minimum(sum_s, sc)
        den = (1.0 - np.minimum(sa, sc)) * (1.0 - np.minimum(sb, sc))
        dw_z = -Nz * np.log(num / den)
        dw_pair = np.bincount(pid, weights=dw_z, minlength=P)
        pair_out[:, 6 + c_idx] = dw_pair
        denom_wtp = hosp_out[pa, 2 + c_idx] + hosp_out[pb, 2 + c_idx]
        pair_out[:, 6 + C + c_idx] = np.where(denom_wtp > 0.0, 100.0 * dw_pair / np.where(denom_wtp > 0.0, denom_wtp, 1.0), 0.0)

    is_ftc = (post_hhi > hhi_post_thresh) & (dhhi > dhhi_thresh)
    is_wtp = pair_out[:, 6 + C + c_ref] >= wtp_thresh_pct
    is_both = is_ftc & is_wtp
    pair_flags = is_ftc.astype(np.uint64) | (is_wtp.astype(np.uint64) << 1) | (is_both.astype(np.uint64) << 2)

    t1 = time.perf_counter_ns()
    elapsed_ns = float(t1 - t0)
    return {
        "mode": 0,
        "H": H,
        "Z": Z,
        "M": M,
        "C": C,
        "P": P,
        "E": E,
        "ticks": t1 - t0,
        "cntfrq_hz": 1_000_000_000,
        "elapsed_ns": elapsed_ns,
        "elapsed_ms": elapsed_ns / 1_000_000.0,
        "n_ftc_flagged": int(np.sum(is_ftc)),
        "n_wtp_flagged": int(np.sum(is_wtp)),
        "n_both_flagged": int(np.sum(is_both)),
        "n_mono_zips": n_mono_zips,
        "total_discharges": total_discharges,
        "hosp_stride": hosp_stride,
        "pair_stride": pair_stride,
        "hosp_out": hosp_out,
        "pair_ids": pair_ids,
        "pair_flags": pair_flags,
        "pair_out": pair_out,
    }
