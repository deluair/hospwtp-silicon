#!/usr/bin/env python3
"""Fetch, pin, and verify primary-source CMS Hospital Service Area (2025) & Hospital General Information data.

Default mode (`--verify` or no flags) is strictly READ-ONLY and fails closed (exit 1)
if `data/manifest.json` is missing, empty, corrupt, or any pinned file fails byte,
SHA-256, or LF line-ending verification.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import pathlib
import sys
import urllib.request
from collections import defaultdict
from datetime import UTC, datetime

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"

HSAF_URL = (
    "https://data.cms.gov/sites/default/files/2026-06/"
    "5c0137be-b61d-4493-af6b-63a79b4a314c/Hospital_Service_Area_2025.csv"
)
HOSP_INFO_URL = (
    "https://data.cms.gov/provider-data/sites/default/files/resources/"
    "d3bf87c5505155f549d603688414f3c6_1793059553/Hospital_General_Information_2.csv"
)

RAW_HSAF_GZ = RAW_DIR / "Hospital_Service_Area_2025.csv.gz"
RAW_INFO_GZ = RAW_DIR / "Hospital_General_Information_2.csv.gz"
DERIVED_HOSPITALS = DATA_DIR / "cms_hospitals_2026.csv"
DERIVED_HSAF = DATA_DIR / "cms_hsaf_2025_acute.csv"

INCLUDED_HOSPITAL_TYPES = (
    "Acute Care Hospitals",
    "Critical Access Hospitals",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _gzip_deterministic(raw: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=0) as gz:
        gz.write(raw)
    return buf.getvalue()


def _download(url: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) hospwtp-silicon/1.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def _write_lf_csv(path: pathlib.Path, fieldnames: list[str], rows: list[dict]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = buf.getvalue().encode("utf-8")
    assert b"\r" not in raw, f"Unexpected CR in {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def build_dataset(*, download: bool = False) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_hsaf_csv = RAW_DIR / "Hospital_Service_Area_2025.csv"
    raw_info_csv = RAW_DIR / "Hospital_General_Information_2.csv"

    if download:
        print(f"Downloading CMS Hospital Service Area 2025: {HSAF_URL}")
        hsaf_bytes = _download(HSAF_URL)
        print(f"Downloading CMS Hospital General Information: {HOSP_INFO_URL}")
        info_bytes = _download(HOSP_INFO_URL)
        RAW_HSAF_GZ.write_bytes(_gzip_deterministic(hsaf_bytes))
        RAW_INFO_GZ.write_bytes(_gzip_deterministic(info_bytes))
    elif raw_hsaf_csv.exists() and raw_info_csv.exists():
        hsaf_bytes = raw_hsaf_csv.read_bytes()
        info_bytes = raw_info_csv.read_bytes()
        RAW_HSAF_GZ.write_bytes(_gzip_deterministic(hsaf_bytes))
        RAW_INFO_GZ.write_bytes(_gzip_deterministic(info_bytes))
    elif RAW_HSAF_GZ.exists() and RAW_INFO_GZ.exists():
        hsaf_bytes = gzip.decompress(RAW_HSAF_GZ.read_bytes())
        info_bytes = gzip.decompress(RAW_INFO_GZ.read_bytes())
    else:
        print("ERROR: No local raw files found. Run with --refresh to download from data.cms.gov.", file=sys.stderr)
        return 1

    # 1. Parse CMS Hospital General Information (General Acute Care + Critical Access Hospitals)
    info_raw_count = 0
    acute_info: dict[str, dict[str, str]] = {}
    type_counts: dict[str, int] = defaultdict(int)
    reader_info = csv.DictReader(io.StringIO(info_bytes.decode("utf-8-sig")))
    for row in reader_info:
        info_raw_count += 1
        htype = row["Hospital Type"].strip()
        type_counts[htype] += 1
        if htype not in INCLUDED_HOSPITAL_TYPES:
            continue
        fid = row["Facility ID"].strip().zfill(6)
        acute_info[fid] = {
            "facility_id": fid,
            "facility_name": row["Facility Name"].strip(),
            "city": row["City/Town"].strip(),
            "state": row["State"].strip(),
            "zip_code": row["ZIP Code"].strip().zfill(5),
            "county": row["County/Parish"].strip(),
            "hospital_type": htype,
            "ownership": row["Hospital Ownership"].strip(),
            "overall_rating": row["Hospital overall rating"].strip(),
        }

    # 2. Parse CMS Hospital Service Area 2025 (unsuppressed valid 5-digit ZIP rows matched to Acute + CAH)
    hsaf_raw_rows = 0
    hsaf_unsupp_rows = 0
    zip_entries: dict[str, list[tuple[str, int, int, float]]] = defaultdict(list)
    active_fids: set[str] = set()
    reader_hsaf = csv.DictReader(io.StringIO(hsaf_bytes.decode("utf-8-sig")))
    for row in reader_hsaf:
        hsaf_raw_rows += 1
        c_str = row["TOTAL_CASES"].strip()
        if not c_str or c_str == "*":
            continue
        cases = int(c_str)
        if cases <= 0:
            continue
        hsaf_unsupp_rows += 1
        fid = row["MEDICARE_PROV_NUM"].strip().zfill(6)
        z = row["ZIP_CD_OF_RESIDENCE"].strip()
        if fid not in acute_info or len(z) != 5 or not z.isdigit():
            continue
        days_s = row["TOTAL_DAYS_OF_CARE"].strip()
        chg_s = row["TOTAL_CHARGES"].strip()
        days = int(days_s) if days_s and days_s != "*" else 0
        charges = float(chg_s) if chg_s and chg_s != "*" else 0.0
        zip_entries[z].append((fid, cases, days, charges))
        active_fids.add(fid)

    # Deterministic dense indexing: hospitals sorted by facility_id, ZIPs sorted lexicographically
    sorted_fids = sorted(active_fids)
    fid_to_idx = {fid: i for i, fid in enumerate(sorted_fids)}
    sorted_zips = sorted(zip_entries.keys())

    hosp_rows: list[dict] = []
    for idx, fid in enumerate(sorted_fids):
        rec = dict(acute_info[fid])
        rec["hosp_idx"] = str(idx)
        hosp_rows.append(rec)

    hsaf_rows: list[dict] = []
    total_discharges = 0
    n_mono_zips = 0
    n_coocc = 0
    unique_pairs: set[tuple[int, int]] = set()
    for z_idx, z in enumerate(sorted_zips):
        entries = sorted(zip_entries[z], key=lambda item: fid_to_idx[item[0]])
        k = len(entries)
        if k == 1:
            n_mono_zips += 1
        n_coocc += k * (k - 1) // 2
        h_indices = [fid_to_idx[e[0]] for e in entries]
        for i in range(k):
            for j in range(i + 1, k):
                unique_pairs.add((h_indices[i], h_indices[j]))
        for fid, cases, days, charges in entries:
            total_discharges += cases
            hsaf_rows.append(
                {
                    "zip_idx": str(z_idx),
                    "zip_code": z,
                    "hosp_idx": str(fid_to_idx[fid]),
                    "facility_id": fid,
                    "total_cases": str(cases),
                    "total_days": str(days),
                    "total_charges": f"{charges:.2f}",
                }
            )

    _write_lf_csv(
        DERIVED_HOSPITALS,
        [
            "hosp_idx",
            "facility_id",
            "facility_name",
            "city",
            "state",
            "zip_code",
            "county",
            "hospital_type",
            "ownership",
            "overall_rating",
        ],
        hosp_rows,
    )
    _write_lf_csv(
        DERIVED_HSAF,
        [
            "zip_idx",
            "zip_code",
            "hosp_idx",
            "facility_id",
            "total_cases",
            "total_days",
            "total_charges",
        ],
        hsaf_rows,
    )

    pinned_files = [
        RAW_HSAF_GZ,
        RAW_INFO_GZ,
        DERIVED_HOSPITALS,
        DERIVED_HSAF,
    ]
    files_meta: dict[str, dict] = {}
    for p in pinned_files:
        raw = p.read_bytes()
        rel = p.relative_to(ROOT).as_posix()
        files_meta[rel] = {
            "bytes": len(raw),
            "sha256": _sha256_bytes(raw),
        }

    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": {
            "cms_hsaf_2025": {
                "title": "CMS Hospital Service Area (CY 2025, modified 2026-07-06)",
                "url": HSAF_URL,
                "uncompressed_bytes": len(hsaf_bytes),
                "uncompressed_sha256": _sha256_bytes(hsaf_bytes),
                "raw_rows_total": hsaf_raw_rows,
                "unsuppressed_rows_total": hsaf_unsupp_rows,
                "acute_cah_valid_zip_rows": len(hsaf_rows),
                "n_zips": len(sorted_zips),
                "n_hospitals": len(sorted_fids),
                "n_monopoly_zips": n_mono_zips,
                "n_overlapping_pairs": len(unique_pairs),
                "n_pair_zip_cooccurrences": n_coocc,
                "total_discharges": total_discharges,
            },
            "cms_hospital_general_info": {
                "title": "CMS Hospital General Information (Provider Data Catalog xubh-q36u, modified 2026-10-26)",
                "url": HOSP_INFO_URL,
                "uncompressed_bytes": len(info_bytes),
                "uncompressed_sha256": _sha256_bytes(info_bytes),
                "raw_facilities_total": info_raw_count,
                "included_types": list(INCLUDED_HOSPITAL_TYPES),
                "matched_active_hospitals": len(sorted_fids),
            },
        },
        "files": files_meta,
    }
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    MANIFEST_PATH.write_bytes(manifest_bytes)
    print(
        f"Built pinned CMS 2025 HSAF dataset: H={len(sorted_fids):,} hospitals, "
        f"Z={len(sorted_zips):,} ZIPs, M={len(hsaf_rows):,} rows, "
        f"P={len(unique_pairs):,} overlapping pairs, E={n_coocc:,} co-occurrences, "
        f"{total_discharges:,} Medicare inpatient discharges."
    )
    return 0


def verify_manifest() -> int:
    if not MANIFEST_PATH.exists():
        print(f"FAIL: missing manifest {MANIFEST_PATH}", file=sys.stderr)
        return 1
    try:
        raw_manifest = MANIFEST_PATH.read_bytes()
        if b"\r" in raw_manifest:
            print("FAIL: CRLF line ending in data/manifest.json", file=sys.stderr)
            return 1
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except Exception as exc:
        print(f"FAIL: corrupt manifest JSON: {exc}", file=sys.stderr)
        return 1

    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) < 4:
        print("FAIL: manifest `files` section missing or empty (fail-closed)", file=sys.stderr)
        return 1

    for rel, meta in files.items():
        p = ROOT / rel
        if not p.exists():
            print(f"FAIL: pinned file missing: {rel}", file=sys.stderr)
            return 1
        data = p.read_bytes()
        if len(data) != meta.get("bytes"):
            print(f"FAIL: byte-size mismatch on {rel}: {len(data)} != {meta.get('bytes')}", file=sys.stderr)
            return 1
        digest = _sha256_bytes(data)
        if digest != meta.get("sha256"):
            print(f"FAIL: SHA-256 mismatch on {rel}: {digest} != {meta.get('sha256')}", file=sys.stderr)
            return 1
        if p.suffix in {".csv", ".json"} and b"\r" in data:
            print(f"FAIL: CRLF line ending detected in {rel}", file=sys.stderr)
            return 1

    src = manifest.get("sources", {}).get("cms_hsaf_2025", {})
    print(
        f"OK manifest verified ({len(files)} pinned files): "
        f"H={src.get('n_hospitals', 0):,}, Z={src.get('n_zips', 0):,}, "
        f"M={src.get('acute_cah_valid_zip_rows', 0):,}, P={src.get('n_overlapping_pairs', 0):,} pairs."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or refresh pinned CMS HSAF 2025 datasets.")
    parser.add_argument("--verify", action="store_true", help="Read-only verification of data/manifest.json (default)")
    parser.add_argument("--refresh", action="store_true", help="Download fresh files from data.cms.gov and rebuild")
    parser.add_argument("--rebuild-local", action="store_true", help="Rebuild derived CSVs & manifest from local raw files")
    args = parser.parse_args()

    if args.refresh:
        return build_dataset(download=True)
    if args.rebuild_local:
        return build_dataset(download=False)
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
