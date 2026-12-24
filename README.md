<p align="center">
  <img src="assets/header.jpg" alt="hospwtp-silicon — Capps-Dranove-Satterthwaite Hospital Merger WTP, Patient Diversion & FTC/DOJ ΔHHI in Raw ARM64 NEON" width="100%">
</p>

# `hospwtp-silicon`

**Capps–Dranove–Satterthwaite (2003) Semiparametric Hospital Merger Willingness-to-Pay ($\Delta\text{WTP}$), Exact Patient Diversion Ratios, Patient-Weighted $\Delta\text{HHI}$, Monopoly Share-Cap Sensitivity Sweep & FTC/DOJ 2023 Antitrust Screening in Raw Apple Silicon ARM64 NEON Machine Code.**

`dist/hospwtp_arm64` is a standalone, ad-hoc signed macOS ARM64 Mach-O executable (**16,634 bytes / 16.24 KiB**, **1,412 instructions**, **102 genuine 128-bit FP64 NEON `.2d` opcodes**) emitted directly from pure Python (`silicon/build_hospwtp.py`) with **zero C compiler, zero assembler, zero linker, and zero `libc`/`libm` imports**. All file I/O, `fstat64`/`stat64` `(st_dev, st_ino)` aliasing guards, anonymous virtual memory allocation, decimal stdout output, and process exit invoke XNU directly via `svc #0x80`.

<p align="center">
  <img src="assets/hospwtp_benchmark.png" alt="CMS HSAF 2025 Nationwide Hospital Merger Screen across 4,245 hospitals and 48,413 overlapping pairs, Monopoly Share-Cap Sensitivity, and Interleaved Compute Latency on Apple M5" width="100%">
</p>

---

## Primary-Source Federal Datasets & Pinned Provenance

Zero synthetic or mock data. Every empirical figure traces directly to two official CMS public-use releases verified read-only via `scripts/fetch_data.py --verify` and `data/manifest.json`:

1. **CMS Hospital Service Area Public Use File (`CY 2025`, modified `2026-07-06`)**
   - Source: `https://data.cms.gov/sites/default/files/2026-06/5c0137be-b61d-4493-af6b-63a79b4a314c/Hospital_Service_Area_2025.csv`
   - Raw file: **1,175,708** ZIP $\times$ Medicare provider rows (`27,441,995` uncompressed bytes), of which **151,238** rows are unsuppressed (`TOTAL_CASES >= 11` per CMS small-cell privacy suppression).
   - Joined to General Acute Care & Critical Access Hospitals with valid 5-digit residential ZIP codes (`data/cms_hsaf_2025_acute.csv`): **131,835** ZIP $\times$ hospital cells across **4,245** active hospitals, **28,959** U.S. residential ZIP codes (**5,879** single-hospital "monopoly" ZIPs), **48,413** unique overlapping hospital pairs, **432,352** pairwise ZIP co-occurrences, and **13,594,346** Medicare inpatient discharges.
2. **CMS Hospital General Information (`xubh-q36u`, modified `2026-10-26`)**
   - Source: `https://data.cms.gov/provider-data/sites/default/files/resources/d3bf87c5505155f549d603688414f3c6_1793059553/Hospital_General_Information_2.csv`
   - Raw catalog: **5,435** Medicare-certified facilities, restricted to the standard FTC/DOJ general acute-care inpatient product market (`Acute Care Hospitals` + `Critical Access Hospitals`), yielding **4,245** matched hospitals in `data/cms_hospitals_2026.csv` (facility name, city, state, county, type, ownership, CMS star rating).

### Pinned SHA-256 Receipts (`data/manifest.json`)

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `data/raw/Hospital_Service_Area_2025.csv.gz` | `5,109,944` | `53d63cbb0ccd806fd28981275b1353229bf51d5569cdb9712bbeaedfc5d32f77` |
| `data/raw/Hospital_General_Information_2.csv.gz` | `256,103` | `73396d4e696ef5384082a077e9727d5e447ccbcf9a778165ffd844f8a2896c68` |
| `data/cms_hospitals_2026.csv` (LF) | `527,955` | `c07cdbf33dda35e6a00311cd29cab7001e12f217308bc394cdd7a283e1ad479d` |
| `data/cms_hsaf_2025_acute.csv` (LF) | `5,470,252` | `c50ff1c30df74bfa065f69a228cc56a341da8565d0be9d525842b8671f00e0c1` |

### Methodological References
1. Capps, C., Dranove, D., & Satterthwaite, M. (2003). *Competition and Market Power in Option Demand Markets*. RAND Journal of Economics, 34(4), 737–763.
2. Gaynor, M., & Town, R. J. (2012). *Competition in Health Care Markets*. Handbook of Health Economics, Vol. 2, 499–637.
3. Gowrisankaran, G., Nevo, A., & Town, R. (2015). *Mergers When Prices Are Negotiated: Evidence from the Hospital Industry*. American Economic Review, 105(1), 172–203.
4. Kessler, D. P., & McClellan, M. B. (2000). *Is Hospital Competition Socially Wasteful?* Quarterly Journal of Economics, 115(2), 577–615.
5. U.S. Department of Justice & Federal Trade Commission (2023). *Merger Guidelines* (structural presumption: post-merger $\text{HHI} > 1{,}800$ and $\Delta\text{HHI} > 100$).

---

## Econometric Formulation & Apple Silicon NEON Architecture

Let $q_{zj} > 0$ be Medicare inpatient discharges from residential ZIP $z \in \{0, \dots, Z-1\}$ to hospital $j \in \{0, \dots, H-1\}$, $N_z = \sum_k q_{zk}$, $s_{zj} = q_{zj} / N_z$, and $Q_j = \sum_z q_{zj}$. All four stages execute inside `dist/hospwtp_arm64` (`16.24 KiB`):

1. **Pass 1A — ZIP Shares, ZIP-Level Concentration & Hospital-Level Patient-Weighted HHI:**
   $$\text{HHI}_z = 10{,}000 \sum_{k \in z} s_{zk}^2, \qquad \text{HHI}_j = \frac{\sum_z q_{zj}\,\text{HHI}_z}{Q_j}$$
   Vectorized 2-wide in 128-bit NEON `.2d` (`fadd.2d`, `fmul.2d`, `fmla.2d`, `faddp`).
2. **Pass 1B — Standalone Capps–Dranove–Satterthwaite WTP with Branchless Monopoly Cap Sweep:**
   $$\text{WTP}_j(s_{\text{cap}}) = \sum_z N_z \Big[-\ln\!\big(1 - \min(s_{zj}, s_{\text{cap}})\big)\Big], \qquad s_{\text{cap}} \in \{0.95,\; 0.99,\; 0.999\}$$
   Evaluated across all `131,835` rows using IEEE-754 NaN-propagating `fmin.2d` + inline zero-memory-load hoisted `_ln_2d_hoisted` (all 14 constants—mantissa-centering magic `0x3FE6A09E667F3BCD`, mask, `1.0`, Cody–Waite `LN2_HI`/`LN2_LO`, and degree-19 odd Taylor coefficients `1/19 .. 1/3`—permanently resident in `v16..v29`).
3. **Pass 2A — Sparse All-Overlapping-Pairs Co-Occurrence NEON Sweep (`48,413` Pairs, `432,352` Interactions):**
   For every overlapping hospital pair $(a, b)$ ($a < b$) sharing ZIP set $\mathcal{Z}_{ab}$, non-shared ZIP terms cancel identically in $\Delta\text{WTP}_{ab} = \text{WTP}_{a \cup b} - \text{WTP}_a - \text{WTP}_b$. Combining the three logarithms into a single well-conditioned ratio evaluates **two pairs per single inline `_ln_2d_hoisted` call**:
   $$\Delta\text{WTP}_{ab}(s_{\text{cap}}) = \sum_{z \in \mathcal{Z}_{ab}} -N_z \ln\!\left(\frac{1 - \min(s_{za} + s_{zb}, s_{\text{cap}})}{\big(1 - \min(s_{za}, s_{\text{cap}})\big)\big(1 - \min(s_{zb}, s_{\text{cap}})\big)}\right)$$
   Simultaneously accumulates exact bidirectional logit diversion ratios and patient-weighted $\Delta\text{HHI}_{ab}$ in 2-wide NEON `.2d` (`zip1.2d`/`zip2.2d` contiguous pair updates + 3-instruction Fibonacci hash lookup into cache-aligned 16-byte `{key, idx, pad}` slots):
   $$D_{a \to b} = \frac{1}{Q_a} \sum_{z \in \mathcal{Z}_{ab}} N_z \frac{s_{za} s_{zb}}{1 - s_{za}}, \qquad \Delta\text{HHI}_{ab} = \frac{\sum_{z \in \mathcal{Z}_{ab}} (q_{za} + q_{zb}) \cdot 20{,}000\, s_{za} s_{zb}}{Q_a + Q_b}$$
4. **Pass 2B — Combined Post-Merger HHI, `%ΔWTP` & FTC/DOJ 2023 Screening Flags:**
   $$\text{HHI}_{ab}^{\text{pre}} = \frac{\sum_z (q_{za} + q_{zb})\text{HHI}_z}{Q_a + Q_b}, \qquad \text{HHI}_{ab}^{\text{post}} = \text{HHI}_{ab}^{\text{pre}} + \Delta\text{HHI}_{ab}, \qquad \%\Delta\text{WTP}_{ab}(s_{\text{cap}}) = 100 \cdot \frac{\Delta\text{WTP}_{ab}(s_{\text{cap}})}{\text{WTP}_a(s_{\text{cap}}) + \text{WTP}_b(s_{\text{cap}})}$$
   Flags every pair exceeding the **FTC/DOJ 2023 Merger Guidelines** presumption ($\text{HHI}^{\text{post}} > 1{,}800$ and $\Delta\text{HHI} > 100$) and/or $\%\Delta\text{WTP}(0.99) \ge 5\%$.

---

## Empirical Findings — Nationwide CMS HSAF 2025 Screen

Across all **4,245** General Acute Care & Critical Access hospitals (`13,594,346` discharges), median hospital patient-weighted HHI is **`3,410`** (unweighted mean **`3,619`**, discharge-weighted mean **`3,854`**), reflecting substantial baseline concentration in U.S. inpatient markets. Every number below is read directly from `data/benchmark_results.json`:

### 1. FTC/DOJ 2023 Screening Quadrants & Monopoly Share-Cap Sensitivity (`48,413` Overlapping Pairs)

At the reference cap $s_{\text{cap}} = 0.99$:
- **FTC/DOJ 2023 HHI Presumption (`post-HHI > 1,800` & `ΔHHI > 100`):** **`7,271`** pairs (`15.0%`)
- **Capps–Dranove–Satterthwaite `%ΔWTP >= 5%`:** **`3,021`** pairs (`6.2%`), of which **`3,014`** (`99.8%`) also trigger the FTC/DOJ HHI presumption (only **`7`** pairs trigger `%ΔWTP >= 5%` without breaching HHI thresholds, while **`4,257`** pairs breach HHI thresholds with `%ΔWTP < 5%`)
- **Below both thresholds:** **`41,135`** pairs (`85.0%`)

| Monopoly Cap $s_{\text{cap}}$ | Total Standalone WTP | Median Hospital WTP | Pairs $\%\Delta\text{WTP} \ge 5\%$ | Pairs $\%\Delta\text{WTP} \ge 10\%$ | Both FTC HHI & $\%\Delta\text{WTP} \ge 5\%$ | Pairs with $\Delta\text{WTP} < 0$ | P90 / P99 $\%\Delta\text{WTP}$ | Max $\Delta\text{WTP}$ |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **`0.95`** | `18,634,469` | `1,442.1` | `2,884` | `1,209` | `2,881` | `15`\* | `2.97%` / `17.92%` | `79,184` |
| **`0.99`** (ref) | `18,959,381` | `1,458.0` | `3,021` | `1,306` | `3,014` | `0` | `3.07%` / `19.02%` | `100,226` |
| **`0.999`** | `19,378,972` | `1,480.7` | `3,131` | `1,399` | `3,113` | `0` | `3.14%` / `20.23%` | `115,808` |

\* *Boundary artifact at `s_cap = 0.95`:* In `81` multi-hospital ZIP codes where one hospital holds $s_{za} \ge 0.95$, hard clamping $\min(s, 0.95)$ caps both $\text{WTP}_{a\cup b}$ and $\text{WTP}_a$ at $-\ln(0.05)$ while $\text{WTP}_b > 0$, producing negative pair-ZIP terms in `15` pairs overall. At `s_cap = 0.99` and `0.999`, **zero** multi-hospital ZIPs hit $s_{za} \ge s_{\text{cap}}$ and **zero** pairs have negative $\Delta\text{WTP}$. Top-20 pair overlap is `15/20` (`0.95` vs `0.99`) and `16/20` (`0.99` vs `0.999`).

### 2. Top 10 U.S. Hospital Merger Pairs by Absolute $\Delta\text{WTP}$ (`s_cap = 0.99`)

| Rank | Hospital Pair (City, State) | Shared ZIPs | $\Delta\text{WTP}_{0.99}$ | $\%\Delta\text{WTP}$ (`0.95` / `0.99` / `0.999`) | Diversion $D_{a\to b}$ / $D_{b\to a}$ | Pre $\to$ Post HHI ($\Delta\text{HHI}$) |
| :---: | :--- | ---: | ---: | :---: | :---: | :---: |
| 1 | **Orlando Health** + **AdventHealth Orlando** (Orlando, FL) | `180` | `100,226` | `48.9%` / `61.7%` / `64.5%` | `0.627` / `0.530` | `5,043 → 7,075` (`+2,032`) |
| 2 | **St. Luke's Hospital** + **Lehigh Valley Hospital** (Bethlehem/Allentown, PA) | `109` | `86,903` | `72.1%` / `118.6%` / `156.9%` | `0.743` / `0.669` | `4,816 → 7,818` (`+3,002`) |
| 3 | **Novant Health Forsyth** + **North Carolina Baptist** (Winston-Salem, NC) | `120` | `61,963` | `67.6%` / `113.4%` / `143.2%` | `0.715` / `0.528` | `4,758 → 7,478` (`+2,720`) |
| 4 | **UF Health Shands** + **HCA Florida North Florida** (Gainesville, FL) | `85` | `55,606` | `72.9%` / `127.0%` / `178.8%` | `0.589` / `0.715` | `4,525 → 7,487` (`+2,962`) |
| 5 | **Naples Community** + **Physicians Regional – Pine Ridge** (Naples, FL) | `36` | `46,478` | `90.0%` / `121.2%` / `121.5%` | `0.748` / `0.884` | `5,014 → 8,559` (`+3,546`) |
| 6 | **Cox Medical Centers** + **Mercy Hospital Springfield** (Springfield, MO) | `106` | `44,795` | `87.0%` / `119.0%` / `138.7%` | `0.757` / `0.676` | `4,356 → 7,732` (`+3,377`) |
| 7 | **Deaconess Hospital** + **Ascension St. Vincent** (Evansville, IN) | `69` | `44,337` | `58.4%` / `109.6%` / `146.8%` | `0.623` / `0.818` | `5,406 → 7,940` (`+2,534`) |
| 8 | **UCH-Memorial** + **Centura Penrose–St. Francis** (Colorado Springs, CO) | `60` | `41,471` | `97.1%` / `133.0%` / `153.3%` | `0.817` / `0.777` | `4,815 → 8,596` (`+3,781`) |
| 9 | **Carilion Medical Center** + **LewisGale Medical Center** (Roanoke/Salem, VA) | `85` | `39,954` | `69.7%` / `112.1%` / `124.5%` | `0.577` / `0.740` | `4,692 → 7,397` (`+2,704`) |
| 10 | **Tallahassee Memorial** + **HCA Florida Capital** (Tallahassee, FL) | `47` | `37,962` | `94.3%` / `129.5%` / `140.1%` | `0.778` / `0.894` | `5,032 → 8,667` (`+3,635`) |

### 3. Top 5 Large-Hospital Duopolies ($Q_a, Q_b \ge 2{,}000$) by Proportional Bargaining Leverage (`%ΔWTP`, `s_cap = 0.99`)

| Rank | Hospital Pair (City, State) | Shared ZIPs | $\%\Delta\text{WTP}_{0.99}$ | $\Delta\text{WTP}_{0.99}$ | Diversion $D_{a\to b}$ / $D_{b\to a}$ | Pre $\to$ Post HHI ($\Delta\text{HHI}$) |
| :---: | :--- | ---: | ---: | ---: | :---: | :---: |
| 1 | **Billings Clinic** + **Intermountain St. Vincent** (Billings, MT) | `57` | **`149.63%`** | `25,576` | `0.693` / `0.818` | `4,991 → 8,489` (`+3,498`) |
| 2 | **Covenant Medical Center** + **University Medical Center** (Lubbock, TX) | `80` | **`136.58%`** | `36,479` | `0.704` / `0.815` | `4,762 → 8,174` (`+3,412`) |
| 3 | **Ascension Sacred Heart Bay** + **HCA Florida Gulf Coast** (Panama City, FL) | `32` | **`135.99%`** | `22,580` | `0.786` / `0.822` | `4,533 → 8,329` (`+3,796`) |
| 4 | **UCH-Memorial** + **Centura Penrose–St. Francis** (Colorado Springs, CO) | `60` | **`132.95%`** | `41,471` | `0.817` / `0.777` | `4,815 → 8,596` (`+3,781`) |
| 5 | **Tallahassee Memorial** + **HCA Florida Capital** (Tallahassee, FL) | `47` | **`129.48%`** | `37,962` | `0.778` / `0.894` | `5,032 → 8,667` (`+3,635`) |

---

## Interleaved Compute-Only Benchmarks, Direct `ln_2d` ULP & Class-A Parity

Strictly **equal-rep interleaved** timing (`reps = 7` rounds of `[ARM64, NEON-C, Scalar-C, Python]` after 1 warmup round; `open`/`mmap`, validation, and `MAP_ANON` workspace allocations strictly **outside** the `isb; mrs CNTVCT_EL0` timer; live `CNTFRQ_EL0` recorded per binary with overflow-safe ns conversion). Hardware: **Apple M5** (`macOS 27.3.1`, `arm64`, `Apple clang 21.0.0`, Python `3.14.4`).

| Engine | Binary Size | Live `CNTFRQ_EL0` | Median Latency (`reps=7`) | Min Latency | Cap-Coocc / Sec | Speedup (ARM64 vs Engine) | Parity vs Python (`hosp` / `pair`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Raw ARM64 NEON (`dist/hospwtp_arm64`)** | **`16,634 B`** (`0 libc`) | `24,000,000 Hz`\* | **`5.92 ms`** | `5.71 ms` | `219.1 M/s` | `1.00×` | Class A (`2.43e-15` / `5.01e-13`) |
| **NEON-C Intrinsics (`clang -O3`)** | `34,240 B` | `1,000,000,000 Hz`\* | **`5.72 ms`** | `5.49 ms` | `226.8 M/s` | `0.97×` | Class A (`2.43e-15` / `5.01e-13`) |
| **Scalar C (`-O3 -fno-tree-vectorize`)** | `34,200 B` | `1,000,000,000 Hz`\* | `8.81 ms` | `8.43 ms` | `147.2 M/s` | **`1.49×`** | Class A (`2.43e-15` / `5.01e-13`) |
| **Python NumPy Reference Oracle** | — | `perf_counter_ns` | `176.99 ms` | `173.69 ms` | `7.3 M/s` | **`29.89×`** | Reference |

\* *Live `CNTFRQ_EL0` virtualization note:* On Apple M5 (`macOS 27.3.1`), XNU exposes `CNTFRQ_EL0 = 1,000,000,000 Hz` (`1 GHz`) to binaries linked with newer `LC_BUILD_VERSION` SDK targets (`clang`) and virtualizes `CNTFRQ_EL0 = 24,000,000 Hz` (`24 MHz`) for macOS 14.0 `LC_BUILD_VERSION` targets (`dist/hospwtp_arm64`). Recording live `CNTFRQ_EL0` inside every binary header eliminates hardcoded-frequency drift completely.

- **ARM64 vs NEON-C parity:** `hosp_out` max relative diff **`0.00e+00`** (bit-for-bit identical across `21,225` values); `pair_out` max relative diff **`5.35e-16`** (`< 1 ULP` across `580,956` values).
- **Direct binary `ln_2d` ULP audit (`mode = 1` vs 50-digit `Decimal` across `2,211` points spanning `[1e-300, 1e+300]` + dense `1 - s ∈ [1e-4, 1)`):**
  - `dist/hospwtp_arm64`: **`max = 2.00 ULP`**, **`p99 = 1.00 ULP`**, **`median = 0.00 ULP`**, `max_rel_err = 3.41e-16`, `ln(1.0) == 0.0` exact (identical to NEON-C).

---

## Hardened Binary Contract & Local Verification

`dist/hospwtp_arm64`, `build/hospwtp_c_simd`, and `build/hospwtp_c` share identical deterministic exit codes tested across all three binaries in `tests/test_parity.py`:

| Exit Code | Condition |
| :---: | :--- |
| `0` | Success (`HOSPWTPO` binary output written atomically after compute) |
| `1` | Invalid CLI arguments (`argc != 3`) |
| `2` | Input file missing, unreadable, `fstat64`/`lseek`/`mmap` error, or `< 64 B` |
| `3` | Corrupt `HOSPWTPI` header (magic, version, mode, bounds, non-zero reserved, `E > 50M` overflow guard, or byte-length mismatch) |
| `4` | Input == output aliasing (exact path string OR matching `(st_dev, st_ino)` via symlink/hardlink before `O_TRUNC`), or output open failure |
| `5` | Output write error |
| `6` | Anonymous `SYS_mmap` workspace allocation failure |
| `7` | Data domain or IEEE-754 finiteness violation (`NaN` or `±Inf` via `0x7FF` exponent check, `s_cap ∉ (0, 1)`, negative thresholds, non-monotonic `zip_off`, out-of-range/duplicate/unsorted `row_hosp`, or `cases <= 0`) |

### Reproduce & Verify Locally (`$0` CI Spend)

```bash
uv sync --dev
bash scripts/verify.sh
```

`scripts/verify.sh` runs all 6 mandatory local gates: (1) read-only `data/manifest.json` SHA-256 & LF verification, (2) raw Mach-O build + `<= 65,536 B` + `nm -u` empty + `codesign -vvv` + NEON `.2d` disassembly check, (3) `-Wall -Wextra -Werror` compilation of matched Scalar-C and NEON-C baselines, (4) full 25-test `pytest` hygiene, safety, `ln_2d` ULP, and Class-A parity suite, (5) `benchmark_results.json` + chart + `ruff` lint + LF check, and (6) zero `.github/workflows` check (`BILLABLE: none`).

---

## Scope, Limitations & Where We Lose

1. **Medicare Inpatient Claims Only (Not Commercial Insurance):** CMS HSAF aggregates Medicare inpatient discharges (`MEDPAR`, primarily ages 65+ and disabled beneficiaries). Commercial-insurer hospital choice—where negotiated prices are actually set—differs systematically across obstetrics, pediatrics, behavioral health, and working-age employer networks, and outpatient/ambulatory surgery substitution is excluded.
2. **CMS Small-Cell Suppression (`< 11` Discharges):** CMS masks every ZIP $\times$ provider cell with fewer than `11` discharges (`1,024,470` of `1,175,708` raw rows). Omitting small-flow competitors inflates observed ZIP shares $s_{zj}$, overstates single-hospital ZIP counts (`5,879`), and biases both $\text{HHI}$ and $\Delta\text{WTP}$ upward in rural or fringe ZIPs where smaller nearby hospitals fall below the 11-discharge cutoff.
3. **No Clinical Case-Mix (DRG Severity), Travel-Time Covariates, or Negotiated Prices:** Semiparametric ZIP-level WTP assumes homogeneous patient choice probabilities within each 5-digit ZIP code. Full litigation-grade Capps–Dranove–Satterthwaite estimation conditions on patient-level DRG/MDC clinical categories, age, severity, and driving time (micro-level conditional logit) and links $\Delta\text{WTP}$ to insurer-hospital negotiated commercial prices.
4. **Facility-Level CCNs vs. Common-Ownership Health Systems:** CMS HSAF reports discharges by individual hospital CMS Certification Number (`CCN`), not corporate health system parent. Some flagged hospital pairs in the nationwide all-pairs sweep may already belong to the same health system or share an existing joint operating agreement; real merger enforcement must first map CCNs to common-ownership systems before computing incremental $\Delta\text{WTP}$ and $\Delta\text{HHI}$.
5. **Monopoly ZIP Regularization (`s -> 1`) Sensitivity:** Because $-\ln(1 - s) \to +\infty$ as $s \to 1$, both single-hospital ZIPs (`5,879`) and two-hospital duopoly ZIPs (`~5,004–5,858` where $s_a + s_b = 1$) require an explicit cap $s_{\text{cap}} < 1$. While rank ordering of top horizontal duopolies is stable (`16/20` top-20 overlap between `0.99` and `0.999`), absolute $\Delta\text{WTP}$ and $\%\Delta\text{WTP}$ magnitudes scale monotonically with $-\ln(1 - s_{\text{cap}})$, and an aggressive hard cap (`s_cap = 0.95`) produces a known boundary artifact (`15` pairs with negative $\Delta\text{WTP}$) when a dominant hospital already exceeds `0.95` in a multi-hospital ZIP.
6. **Antitrust Screening Metric, Not Structural Price-Effect Estimate:** $\Delta\text{WTP}$, diversion ratios, and $\Delta\text{HHI}$ are first-stage horizontal antitrust screens. They do not estimate post-merger price increases, Nash-in-Nash insurer bargaining weights, marginal cost efficiencies, quality investments, or entry/repositioning responses.
7. **Where We Lose (Engineering Tradeoffs):**
   - **vs. Hand-Tuned `clang -O3` NEON-C (`5.92 ms` vs. `5.72 ms`, `0.97×`):** Our raw Python-emitted Mach-O binary is within `~3.4%` (`0.20 ms`) of `Apple clang 21.0.0 -O3` with `<arm_neon.h>`, losing slightly because `clang` inlines `ht_find_or_insert` and interleaves hash-probe integer loads with NEON vector arithmetic across loop iterations, whereas `dist/hospwtp_arm64` keeps `_ht_find_or_insert` as a clean 18-instruction callable subroutine to hold total binary size at `16.24 KiB` (less than half of `build/hospwtp_c_simd`'s `34.24 KB`).
   - **Portability:** `dist/hospwtp_arm64` targets macOS Apple Silicon (`arm64` + XNU `svc #0x80`) exclusively. Linux/x86-64/Windows users should compile the portable Scalar-C baseline `baselines/c/hospwtp_c.c`.

---

## License

MIT License — see [LICENSE](LICENSE).
