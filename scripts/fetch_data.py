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

REQUIRED_PINNED_FILES = frozenset(
    {
        "data/raw/Hospital_Service_Area_2025.csv.gz",
        "data/raw/Hospital_General_Information_2.csv.gz",
        "data/cms_hospitals_2026.csv",
        "data/cms_hsaf_2025_acute.csv",
    }
)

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


def _serialize_lf_csv(fieldnames: list[str], rows: list[dict]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = buf.getvalue().encode("utf-8")
    assert b"\r" not in raw, "Unexpected CR in generated CSV"
    return raw


def _derive_from_raw(hsaf_bytes: bytes, info_bytes: bytes) -> tuple[bytes, bytes, dict]:
    """Deterministically derive acute/CAH hospital catalog & HSAF CSV bytes + summary stats."""
    info_raw_count = 0
    acute_info: dict[str, dict[str, str]] = {}
    reader_info = csv.DictReader(io.StringIO(info_bytes.decode("utf-8-sig")))
    for row in reader_info:
        info_raw_count += 1
        htype = row["Hospital Type"].strip()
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

    hosp_csv_bytes = _serialize_lf_csv(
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
    hsaf_csv_bytes = _serialize_lf_csv(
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
    stats = {
        "info_raw_count": info_raw_count,
        "hsaf_raw_rows": hsaf_raw_rows,
        "hsaf_unsupp_rows": hsaf_unsupp_rows,
        "n_rows": len(hsaf_rows),
        "n_zips": len(sorted_zips),
        "n_hospitals": len(sorted_fids),
        "n_mono_zips": n_mono_zips,
        "n_pairs": len(unique_pairs),
        "n_coocc": n_coocc,
        "total_discharges": total_discharges,
    }
    return hosp_csv_bytes, hsaf_csv_bytes, stats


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

    hosp_csv_bytes, hsaf_csv_bytes, stats = _derive_from_raw(hsaf_bytes, info_bytes)
    DERIVED_HOSPITALS.parent.mkdir(parents=True, exist_ok=True)
    DERIVED_HOSPITALS.write_bytes(hosp_csv_bytes)
    DERIVED_HSAF.write_bytes(hsaf_csv_bytes)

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
                "raw_rows_total": stats["hsaf_raw_rows"],
                "unsuppressed_rows_total": stats["hsaf_unsupp_rows"],
                "acute_cah_valid_zip_rows": stats["n_rows"],
                "n_zips": stats["n_zips"],
                "n_hospitals": stats["n_hospitals"],
                "n_monopoly_zips": stats["n_mono_zips"],
                "n_overlapping_pairs": stats["n_pairs"],
                "n_pair_zip_cooccurrences": stats["n_coocc"],
                "total_discharges": stats["total_discharges"],
            },
            "cms_hospital_general_info": {
                "title": "CMS Hospital General Information (Provider Data Catalog xubh-q36u, modified 2026-10-26)",
                "url": HOSP_INFO_URL,
                "uncompressed_bytes": len(info_bytes),
                "uncompressed_sha256": _sha256_bytes(info_bytes),
                "raw_facilities_total": stats["info_raw_count"],
                "included_types": list(INCLUDED_HOSPITAL_TYPES),
                "matched_active_hospitals": stats["n_hospitals"],
            },
        },
        "files": files_meta,
    }
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    MANIFEST_PATH.write_bytes(manifest_bytes)
    print(
        f"Built pinned CMS 2025 HSAF dataset: H={stats['n_hospitals']:,} hospitals, "
        f"Z={stats['n_zips']:,} ZIPs, M={stats['n_rows']:,} rows, "
        f"P={stats['n_pairs']:,} overlapping pairs, E={stats['n_coocc']:,} co-occurrences, "
        f"{stats['total_discharges']:,} Medicare inpatient discharges."
    )
    return 0


def _is_sha256_hex(val: object) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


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

    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        print("FAIL: manifest schema_version missing or invalid", file=sys.stderr)
        return 1
    if not isinstance(manifest.get("generated_utc"), str) or not manifest["generated_utc"]:
        print("FAIL: manifest generated_utc missing", file=sys.stderr)
        return 1

    # 1. Enforce mandatory provenance metadata
    sources = manifest.get("sources")
    if not isinstance(sources, dict):
        print("FAIL: manifest `sources` section missing", file=sys.stderr)
        return 1
    hsaf_src = sources.get("cms_hsaf_2025")
    info_src = sources.get("cms_hospital_general_info")
    if not isinstance(hsaf_src, dict) or not isinstance(info_src, dict):
        print("FAIL: manifest missing required cms_hsaf_2025 or cms_hospital_general_info provenance", file=sys.stderr)
        return 1
    for sname, srec in (("cms_hsaf_2025", hsaf_src), ("cms_hospital_general_info", info_src)):
        if not isinstance(srec.get("title"), str) or not srec["title"]:
            print(f"FAIL: provenance title missing for {sname}", file=sys.stderr)
            return 1
        url = srec.get("url")
        if not isinstance(url, str) or not url.startswith("https://data.cms.gov/"):
            print(f"FAIL: invalid provenance URL for {sname}: {url!r}", file=sys.stderr)
            return 1
        if not isinstance(srec.get("uncompressed_bytes"), int) or srec["uncompressed_bytes"] <= 0:
            print(f"FAIL: invalid uncompressed_bytes for {sname}", file=sys.stderr)
            return 1
        if not _is_sha256_hex(srec.get("uncompressed_sha256")):
            print(f"FAIL: invalid uncompressed_sha256 for {sname}", file=sys.stderr)
            return 1

    # 2. Enforce EXACT required 4-file inventory (no swaps, no missing files, no extras)
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files.keys()) != REQUIRED_PINNED_FILES:
        print(
            f"FAIL: manifest `files` must match exact required 4-file inventory {sorted(REQUIRED_PINNED_FILES)}",
            file=sys.stderr,
        )
        return 1

    raw_blobs: dict[str, bytes] = {}
    for rel in sorted(REQUIRED_PINNED_FILES):
        meta = files[rel]
        if not isinstance(meta, dict):
            print(f"FAIL: corrupt file entry for {rel}", file=sys.stderr)
            return 1
        p = ROOT / rel
        if not p.exists():
            print(f"FAIL: pinned file missing: {rel}", file=sys.stderr)
            return 1
        data = p.read_bytes()
        if len(data) != meta.get("bytes"):
            print(f"FAIL: byte-size mismatch on {rel}: {len(data)} != {meta.get('bytes')}", file=sys.stderr)
            return 1
        digest = _sha256_bytes(data)
        if not _is_sha256_hex(meta.get("sha256")) or digest != meta["sha256"]:
            print(f"FAIL: SHA-256 mismatch on {rel}: {digest} != {meta.get('sha256')}", file=sys.stderr)
            return 1
        if p.suffix in {".csv", ".json"} and b"\r" in data:
            print(f"FAIL: CRLF line ending detected in {rel}", file=sys.stderr)
            return 1
        raw_blobs[rel] = data

    # 3. Decompress raw .csv.gz archives and verify uncompressed bytes + SHA-256
    try:
        hsaf_bytes = gzip.decompress(raw_blobs["data/raw/Hospital_Service_Area_2025.csv.gz"])
        info_bytes = gzip.decompress(raw_blobs["data/raw/Hospital_General_Information_2.csv.gz"])
    except Exception as exc:
        print(f"FAIL: failed to decompress raw CMS archives: {exc}", file=sys.stderr)
        return 1

    if len(hsaf_bytes) != hsaf_src["uncompressed_bytes"] or _sha256_bytes(hsaf_bytes) != hsaf_src["uncompressed_sha256"]:
        print("FAIL: uncompressed HSAF CSV bytes/SHA-256 mismatch against manifest", file=sys.stderr)
        return 1
    if len(info_bytes) != info_src["uncompressed_bytes"] or _sha256_bytes(info_bytes) != info_src["uncompressed_sha256"]:
        print("FAIL: uncompressed Hospital General Info CSV bytes/SHA-256 mismatch against manifest", file=sys.stderr)
        return 1

    # 4. Byte-for-byte deterministic re-derivation check of both derived CSVs + manifest counts
    expected_hosp_csv, expected_hsaf_csv, stats = _derive_from_raw(hsaf_bytes, info_bytes)
    if raw_blobs["data/cms_hospitals_2026.csv"] != expected_hosp_csv:
        print("FAIL: data/cms_hospitals_2026.csv does not match deterministic re-derivation from raw archive", file=sys.stderr)
        return 1
    if raw_blobs["data/cms_hsaf_2025_acute.csv"] != expected_hsaf_csv:
        print("FAIL: data/cms_hsaf_2025_acute.csv does not match deterministic re-derivation from raw archive", file=sys.stderr)
        return 1
    for field, actual in (
        ("raw_rows_total", stats["hsaf_raw_rows"]),
        ("unsuppressed_rows_total", stats["hsaf_unsupp_rows"]),
        ("acute_cah_valid_zip_rows", stats["n_rows"]),
        ("n_zips", stats["n_zips"]),
        ("n_hospitals", stats["n_hospitals"]),
        ("n_monopoly_zips", stats["n_mono_zips"]),
        ("n_overlapping_pairs", stats["n_pairs"]),
        ("n_pair_zip_cooccurrences", stats["n_coocc"]),
        ("total_discharges", stats["total_discharges"]),
    ):
        if hsaf_src.get(field) != actual:
            print(f"FAIL: manifest cms_hsaf_2025.{field} mismatch: {hsaf_src.get(field)} != {actual}", file=sys.stderr)
            return 1

    print(
        f"OK manifest verified (exact 4 pinned files + uncompressed archives + byte-for-byte CSV re-derivation): "
        f"H={stats['n_hospitals']:,}, Z={stats['n_zips']:,}, "
        f"M={stats['n_rows']:,}, P={stats['n_pairs']:,} pairs."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or refresh pinned CMS HSAF 2025 datasets.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--verify", action="store_true", help="Read-only verification of data/manifest.json (default)")
    mode_group.add_argument("--refresh", action="store_true", help="Download fresh files from data.cms.gov and rebuild")
    mode_group.add_argument("--rebuild-local", action="store_true", help="Rebuild derived CSVs & manifest from local raw files")
    args = parser.parse_args()

    if args.refresh:
        return build_dataset(download=True)
    if args.rebuild_local:
        return build_dataset(download=False)
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
