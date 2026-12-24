#!/usr/bin/env python3
"""Pure-Python raw Apple Silicon ARM64+NEON Mach-O executable emitter for `hospwtp-silicon`.

Emits `dist/hospwtp_arm64` directly from 32-bit AArch64 machine-code words:
  - ZERO C compiler, ZERO assembler, ZERO linker, ZERO external libc/libm symbols (`nm -u` empty)
  - Direct XNU syscalls (`svc #0x80`): open, fstat64, lseek, ftruncate, mmap, write, close, exit
  - Inline SHA-256 `LC_CODE_SIGNATURE` ad-hoc signature (`codesign -vvv` valid)
  - Zero-load hoisted 128-bit NEON `.2d` branch-free `ln_2d` (15 constants resident in `v16..v30`,
    including branchless `2^54` subnormal normalization down to `2^-1074`)
  - Inlined open-addressing Fibonacci hash probe with zero inner-loop stack spills
  - Mode 0: Capps-Dranove-Satterthwaite Hospital Merger WTP, Patient Diversion Ratios,
            Patient-Weighted HHI/ΔHHI, Monopoly Share-Cap Sensitivity Sweep & Guidelines Screen
  - Mode 1: Direct binary `ln_2d` ULP diagnostic probe across arbitrary FP64 vectors
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm  # noqa: E402
from silicon.macho import emit_macho_arm64  # noqa: E402
from silicon.math_neon import (  # noqa: E402
    add_neon_ln_constants,
    emit_ln_2d_hoisted_inline,
    emit_ln_2d_hoisted_subroutine,
    emit_ln_2d_preload_regs,
)
from silicon.runtime_helpers import (  # noqa: E402
    SYS_CLOSE,
    emit_check_not_same_path_subroutine,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

IN_MAGIC_U64 = 0x4950545750534F48   # b"HOSPWTPI"
OUT_MAGIC_U64 = 0x4F50545750534F48  # b"HOSPWTPO"

MAX_H = 1_000_000
MAX_Z = 1_000_000
MAX_M = 20_000_000
MAX_C = 8
MAX_LN_M = 10_000_000
MAX_E = 50_000_000
FIB_HASH_MUL = 0x9E3779B97F4A7C15

# Stack frame offsets relative to FP (x29), total frame = 352 bytes (16B aligned)
F_IN_PATH = 0
F_OUT_PATH = 8
F_IN_PTR = 16
F_IN_SIZE = 24
F_H = 32
F_Z = 40
F_M = 48
F_C = 56
F_SCAP_PTR = 64
F_ZOFF_PTR = 72
F_RHOSP_PTR = 80
F_RCASES_PTR = 88
F_E = 96
F_HOSP_STRIDE = 104
F_PAIR_STRIDE = 112
F_HT_PTR = 120
F_HT_MASK = 128
F_HT_SHIFT = 136
F_ROWN_PTR = 144
F_ROWS_PTR = 152
F_HHHI_PTR = 160
F_HOUT_PTR = 168
F_PIDS_PTR = 176
F_PFLG_PTR = 184
F_POUT_PTR = 192
F_P = 200
F_T0 = 208
F_TICKS = 216
F_CNTFRQ = 224
F_NMONO = 232
F_TOTDIS = 240
F_NFTC = 248
F_NWTP = 256
F_NBOTH = 264
F_WTP_THRESH = 272
F_HHI_THRESH = 280
F_DHHI_THRESH = 288
F_PCAP = 296
F_IN_DEV = 304
F_IN_INO = 312
F_IN_FD = 320
F_Z_CUR = 328
FRAME_SIZE = 352


def _emit_check_finite_x(asm: Arm64Asm, x_bits: int, tmp: int, fail_lbl: str) -> None:
    """Reject NaN and +-Inf: if ((bits >> 52) & 0x7FF) == 0x7FF -> fail_lbl."""
    asm.ubfx(tmp, x_bits, 52, 11)
    asm.cmp_imm(tmp, 0x7FF)
    asm.b_cond("eq", fail_lbl)


def _emit_check_all_finite_subroutine(asm: Arm64Asm, fn_label: str = "_check_all_finite") -> None:
    """Verify x1 IEEE-754 FP64 values starting at x0 are all finite; exit(7) on any Inf/NaN.

    Input: x0 = double* ptr, x1 = count. Clobbers x0-x3.
    """
    asm.label(fn_label)
    loop = f"{fn_label}_loop"
    done = f"{fn_label}_done"
    asm.cbz(1, done)
    asm.label(loop)
    asm.ldr_post(2, 0, 8)
    _emit_check_finite_x(asm, 2, 3, "_fail_dom_7")
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", loop)
    asm.label(done)
    asm.ret()


def _emit_copy_qwords_subroutine(asm: Arm64Asm, fn_label: str = "_copy_qwords") -> None:
    """Copy x2 bytes (multiple of 8) from x1 (src) to x0 (dst). Clobbers x0-x3."""
    asm.label(fn_label)
    loop = f"{fn_label}_loop"
    done = f"{fn_label}_done"
    asm.label(loop)
    asm.cbz(2, done)
    asm.ldr_post(3, 1, 8)
    asm.str_post(3, 0, 8)
    asm.sub_imm(2, 2, 8)
    asm.b(loop)
    asm.label(done)
    asm.ret()


def _emit_ht_find_or_insert_inline(asm: Arm64Asm, key_reg: int, dst_po_reg: int, tag: str) -> None:
    """Inlined open-addressing 16B-slot Fibonacci hash probe returning `&pair_out[pid]`.

    Inputs:
      key_reg = key = (a << 32) | b (non-zero since b >= 1)
      x12     = pair_stride_bytes
      x16     = pair_out_ptr
      x19     = ht_ptr ({uint64 key; uint32 idx; uint32 pad})
      x20     = ht_mask (T - 1)
      x21     = ht_shift (64 - log2(T))
      x22     = pair_ids_ptr (uint32[P, 2])
      x23     = P (incremented in place on insert)
      x27     = FIB_HASH_MUL (0x9E3779B97F4A7C15)
    Output:
      dst_po_reg = &pair_out[pid, 0]
      x23        = updated P
    Clobbers ONLY x1..x5 and dst_po_reg; preserves x8..x12, x15..x28 and ALL NEON v0..v31.
    """
    loop = f"_ht_{tag}_loop"
    found = f"_ht_{tag}_found"
    insert = f"_ht_{tag}_insert"
    done = f"_ht_{tag}_done"

    # 3-instruction Fibonacci hash: slot = ((key ^ (key >> 32)) * FIB_HASH_MUL) >> ht_shift
    # Since ht_shift = 64 - log2(T), initial slot is already in [0, T - 1] with no mask needed.
    asm.eor_reg_lsr(1, key_reg, key_reg, 32)
    asm.mul(1, 1, 27)
    asm.lsrv(1, 1, 21)

    asm.label(loop)
    asm.add(2, 19, 1, shift_lsl=4)  # &ht[slot]
    asm.ldr(3, 2, 0)                # k = ht[slot].key
    asm.cmp(3, key_reg)
    asm.b_cond("eq", found)
    asm.cbz(3, insert)
    asm.add_imm(1, 1, 1)
    asm.and_reg(1, 1, 20)
    asm.b(loop)

    asm.label(insert)
    asm.mov(4, 23)                  # pid = P
    asm.add_imm(23, 23, 1)          # P++
    asm.str(key_reg, 2, 0)          # ht[slot].key = key
    asm.str_w(4, 2, 8)              # ht[slot].idx = pid
    asm.lsr_imm(5, key_reg, 32)     # a = key >> 32
    asm.add(3, 22, 4, shift_lsl=3)  # &pair_ids[2*pid]
    asm.str_w(5, 3, 0)              # pair_ids[2*pid] = a
    asm.str_w(key_reg, 3, 4)        # pair_ids[2*pid+1] = b
    asm.madd(dst_po_reg, 4, 12, 16) # dst_po = pair_out + pid * pair_stride_bytes
    asm.b(done)

    asm.label(found)
    asm.ldr_w(4, 2, 8)              # pid = ht[slot].idx
    asm.madd(dst_po_reg, 4, 12, 16) # dst_po = pair_out + pid * pair_stride_bytes

    asm.label(done)


def build_hospwtp_binary(out_path: pathlib.Path | None = None) -> dict:
    """Assemble and emit the signed standalone `dist/hospwtp_arm64` Mach-O executable."""
    if out_path is None:
        out_path = ROOT / "dist" / "hospwtp_arm64"

    asm = Arm64Asm()

    # Register rodata constants
    ln_consts = add_neon_ln_constants(asm, prefix="_ln")
    c_one_d = asm.add_f64_const("_c_one_d", 1.0)
    c_100_d = asm.add_f64_const("_c_100_d", 100.0)
    c_10k_d = asm.add_f64_const("_c_10k_d", 10000.0)
    c_20k_2d = asm.add_f64x2_const("_c_20k_2d", 20000.0)

    # =========================================================================
    # ENTRY POINT (_main): x0 = argc, x1 = argv
    # =========================================================================
    asm.label("_main")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, FRAME_SIZE)
    asm.mov(FP, SP)

    # Check argc == 3 else exit(1)
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.ldr(9, 1, 8)               # argv[1] = in_path
    asm.ldr(10, 1, 16)             # argv[2] = out_path
    asm.str(9, FP, F_IN_PATH)
    asm.str(10, FP, F_OUT_PATH)

    # Open, fstat64, lseek, mmap RO input file (min 64 B header); keeps in_fd open!
    asm.mov(0, 9)
    asm.movz(1, 64)
    asm.bl("_open_mmap_ro")        # returns x0=in_ptr, x1=in_size, x2=in_dev, x3=in_ino, x4=in_fd
    asm.str(0, FP, F_IN_PTR)
    asm.str(1, FP, F_IN_SIZE)
    asm.str(2, FP, F_IN_DEV)
    asm.str(3, FP, F_IN_INO)
    asm.str(4, FP, F_IN_FD)

    # Fast-fail exact path aliasing check; authoritative TOCTOU-free fstat64(out_fd) runs in _write_file
    asm.ldr(0, FP, F_IN_PATH)
    asm.ldr(1, FP, F_OUT_PATH)
    asm.bl("_check_not_same_path")

    # Read CNTFRQ_EL0 live
    asm.mrs_cntfrq(9)
    asm.str(9, FP, F_CNTFRQ)

    # =========================================================================
    # HEADER VALIDATION (64-byte HOSPWTPI header) -> exit(3) on any violation
    # =========================================================================
    asm.ldr(19, FP, F_IN_PTR)      # x19 = in_ptr
    asm.ldr(20, FP, F_IN_SIZE)     # x20 = in_size

    # Check magic == "HOSPWTPI"
    asm.ldr(9, 19, 0)
    asm.mov_imm64(10, IN_MAGIC_U64)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_fail_hdr_3")

    # Check version == 1
    asm.ldr_w(9, 19, 8)
    asm.cmp_imm(9, 1)
    asm.b_cond("ne", "_fail_hdr_3")

    # Check reserved == 0
    asm.ldr(9, 19, 56)
    asm.cbnz(9, "_fail_hdr_3")

    # Load mode, H, Z, M, C
    asm.ldr_w(9, 19, 12)           # mode
    asm.ldr_w(10, 19, 16)          # H
    asm.ldr_w(11, 19, 20)          # Z
    asm.ldr_w(12, 19, 24)          # M
    asm.ldr_w(13, 19, 28)          # C
    asm.str(10, FP, F_H)
    asm.str(11, FP, F_Z)
    asm.str(12, FP, F_M)
    asm.str(13, FP, F_C)

    # Dispatch mode == 1 (direct binary ln_2d ULP probe) vs mode == 0 (full screening engine)
    asm.cmp_imm(9, 1)
    asm.b_cond("eq", "_mode1_entry")
    asm.cbnz(9, "_fail_hdr_3")

    # =========================================================================
    # MODE 0 HEADER BOUNDS & PAYLOAD SIZE CHECK
    # =========================================================================
    asm.cbz(10, "_fail_hdr_3")     # H >= 1
    asm.mov_imm64(14, MAX_H)
    asm.cmp(10, 14)
    asm.b_cond("hi", "_fail_hdr_3")

    asm.cbz(11, "_fail_hdr_3")     # Z >= 1
    asm.mov_imm64(14, MAX_Z)
    asm.cmp(11, 14)
    asm.b_cond("hi", "_fail_hdr_3")

    asm.cbz(12, "_fail_hdr_3")     # M >= 1
    asm.mov_imm64(14, MAX_M)
    asm.cmp(12, 14)
    asm.b_cond("hi", "_fail_hdr_3")

    asm.cbz(13, "_fail_hdr_3")     # C >= 1
    asm.cmp_imm(13, MAX_C)
    asm.b_cond("hi", "_fail_hdr_3")

    # Compute aligned payload offsets & verify exact in_size
    # s_cap_ptr = in_ptr + 64
    asm.add_imm(14, 19, 64)
    asm.str(14, FP, F_SCAP_PTR)
    # zip_off_ptr = s_cap_ptr + C * 8
    asm.lsl_imm(15, 13, 3)
    asm.add(14, 14, 15)
    asm.str(14, FP, F_ZOFF_PTR)
    # zip_off_bytes = (((Z + 1) * 4) + 7) & ~7
    asm.add_imm(15, 11, 1)
    asm.lsl_imm(15, 15, 2)
    asm.add_imm(15, 15, 7)
    asm.mov_imm64(16, ~7)
    asm.and_reg(15, 15, 16)
    asm.add(14, 14, 15)
    asm.str(14, FP, F_RHOSP_PTR)
    # row_hosp_bytes = ((M * 4) + 7) & ~7
    asm.lsl_imm(15, 12, 2)
    asm.add_imm(15, 15, 7)
    asm.and_reg(15, 15, 16)
    asm.add(14, 14, 15)
    asm.str(14, FP, F_RCASES_PTR)
    # expected_end = row_cases_ptr + M * 8
    asm.lsl_imm(15, 12, 3)
    asm.add(14, 14, 15)
    asm.sub(14, 14, 19)            # expected_bytes
    asm.cmp(14, 20)
    asm.b_cond("ne", "_fail_hdr_3")

    # =========================================================================
    # MODE 0 DOMAIN & FINITENESS VALIDATION (exit 7 on NaN/Inf/domain error)
    # =========================================================================
    # Thresholds at in_ptr+32, +40, +48: finite & >= 0.0
    for hdr_off, frame_off in ((32, F_WTP_THRESH), (40, F_HHI_THRESH), (48, F_DHHI_THRESH)):
        asm.ldr(9, 19, hdr_off)
        _emit_check_finite_x(asm, 9, 10, "_fail_dom_7")
        asm.fmov_d_x(0, 9)
        asm.fcmp_d_zero(0)
        asm.b_cond("ge", f"_thr_ok_{hdr_off}")
        asm.b("_fail_dom_7")
        asm.label(f"_thr_ok_{hdr_off}")
        asm.str(9, FP, frame_off)

    # Validate s_cap[0..C-1]: finite and strictly in (0.0, 1.0)
    asm.ldr(14, FP, F_SCAP_PTR)
    asm.ldr(15, FP, F_C)
    asm.ldr_d_lit(1, c_one_d)
    asm.movz(9, 0)
    asm.label("_val_scap_loop")
    asm.cmp(9, 15)
    asm.b_cond("hs", "_val_scap_done")
    asm.ldr_reg_lsl3(10, 14, 9)
    _emit_check_finite_x(asm, 10, 11, "_fail_dom_7")
    asm.fmov_d_x(0, 10)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_val_scap_gt0")
    asm.b("_fail_dom_7")
    asm.label("_val_scap_gt0")
    asm.fcmp_d(0, 1)               # s_cap < 1.0 (use b.mi which is false on NaN!)
    asm.b_cond("mi", "_val_scap_lt1")
    asm.b("_fail_dom_7")
    asm.label("_val_scap_lt1")
    asm.add_imm(9, 9, 1)
    asm.b("_val_scap_loop")
    asm.label("_val_scap_done")

    # Validate zip_off[0] == 0 and zip_off[Z] == M
    asm.ldr(21, FP, F_ZOFF_PTR)    # x21 = zip_off
    asm.ldr(22, FP, F_RHOSP_PTR)   # x22 = row_hosp
    asm.ldr(23, FP, F_RCASES_PTR)  # x23 = row_cases
    asm.ldr(24, FP, F_H)           # x24 = H
    asm.ldr(25, FP, F_Z)           # x25 = Z
    asm.ldr(26, FP, F_M)           # x26 = M

    asm.ldr_w(9, 21, 0)
    asm.cbnz(9, "_fail_dom_7")
    asm.ldr_w_reg_lsl2(9, 21, 25)  # zip_off[Z]
    asm.cmp(9, 26)
    asm.b_cond("ne", "_fail_dom_7")

    # Walk all ZIPs: verify s1 > s0, s1 <= M, E <= MAX_E, row_hosp < H strictly increasing, cases finite > 0
    asm.movz(27, 0)                # x27 = E accumulator
    asm.mov_imm64(28, MAX_E)
    asm.movz(9, 0)                 # x9 = z
    asm.label("_val_zip_loop")
    asm.cmp(9, 25)
    asm.b_cond("hs", "_val_zip_done")
    asm.ldr_w_reg_lsl2(10, 21, 9)  # s0 = zip_off[z]
    asm.add_imm(11, 9, 1)
    asm.ldr_w_reg_lsl2(11, 21, 11) # s1 = zip_off[z+1]
    asm.cmp(11, 10)
    asm.b_cond("ls", "_fail_dom_7")  # must have s1 > s0
    asm.cmp(11, 26)
    asm.b_cond("hi", "_fail_dom_7")  # must have s1 <= M

    # E += k * (k - 1) / 2
    asm.sub(12, 11, 10)            # k
    asm.sub_imm(13, 12, 1)         # k - 1
    asm.mul(12, 12, 13)
    asm.lsr_imm(12, 12, 1)
    asm.add(27, 27, 12)
    asm.cmp(27, 28)
    asm.b_cond("hi", "_fail_hdr_3")  # overflow guard E > MAX_E -> exit(3)

    # Inner row loop m = s0 .. s1-1
    asm.mov(12, 10)                # m = s0
    asm.movz(13, 0)                # prev_h
    asm.label("_val_row_loop")
    asm.cmp(12, 11)
    asm.b_cond("hs", "_val_row_done")
    asm.ldr_w_reg_lsl2(14, 22, 12) # h = row_hosp[m]
    asm.cmp(14, 24)
    asm.b_cond("hs", "_fail_dom_7")  # h >= H
    asm.cmp(12, 10)
    asm.b_cond("eq", "_val_first_row")
    asm.cmp(14, 13)
    asm.b_cond("ls", "_fail_dom_7")  # must be strictly increasing within ZIP!
    asm.label("_val_first_row")
    asm.mov(13, 14)                # prev_h = h
    asm.ldr_reg_lsl3(14, 23, 12)   # bits(row_cases[m])
    _emit_check_finite_x(asm, 14, 15, "_fail_dom_7")
    asm.fmov_d_x(0, 14)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_val_case_gt0")
    asm.b("_fail_dom_7")
    asm.label("_val_case_gt0")
    asm.add_imm(12, 12, 1)
    asm.b("_val_row_loop")

    asm.label("_val_row_done")
    asm.add_imm(9, 9, 1)
    asm.b("_val_zip_loop")

    asm.label("_val_zip_done")
    asm.str(27, FP, F_E)

    # =========================================================================
    # WORKSPACE ALLOCATION (strictly outside timer via SYS_mmap MAP_ANON)
    # =========================================================================
    asm.ldr(10, FP, F_H)
    asm.ldr(12, FP, F_M)
    asm.ldr(13, FP, F_C)

    # hosp_stride = 2 + C; pair_stride = 6 + 2*C
    asm.add_imm(14, 13, 2)
    asm.str(14, FP, F_HOSP_STRIDE)
    asm.lsl_imm(15, 13, 1)
    asm.add_imm(15, 15, 6)
    asm.str(15, FP, F_PAIR_STRIDE)

    # P_cap = min(E, H*(H-1)/2)
    asm.sub_imm(16, 10, 1)
    asm.mul(16, 10, 16)
    asm.lsr_imm(16, 16, 1)         # H*(H-1)/2
    asm.cmp(27, 16)
    asm.csel(16, 27, 16, "lo")     # x16 = P_cap = min(E, H*(H-1)/2)
    asm.str(16, FP, F_PCAP)

    # Compute hash table size T = next_pow2(max(16, 2 * P_cap)), log2_T
    asm.lsl_imm(9, 16, 1)          # 2 * P_cap
    asm.movz(10, 16)               # T = 16
    asm.movz(11, 4)                # log2_T = 4
    asm.label("_pow2_loop")
    asm.cmp(10, 9)
    asm.b_cond("hs", "_pow2_done")
    asm.lsl_imm(10, 10, 1)
    asm.add_imm(11, 11, 1)
    asm.b("_pow2_loop")
    asm.label("_pow2_done")
    asm.sub_imm(12, 10, 1)         # ht_mask = T - 1
    asm.str(12, FP, F_HT_MASK)
    asm.movz(13, 64)
    asm.sub(13, 13, 11)            # ht_shift = 64 - log2_T
    asm.str(13, FP, F_HT_SHIFT)

    # Allocate ht: T * 16 bytes
    asm.lsl_imm(1, 10, 4)
    emit_mmap_anon(asm, 1, 9, err_code=6)
    asm.str(9, FP, F_HT_PTR)

    # Allocate row_N: M * 8, row_s: M * 8
    asm.ldr(1, FP, F_M)
    asm.lsl_imm(1, 1, 3)
    emit_mmap_anon(asm, 1, 9, err_code=6)
    asm.str(9, FP, F_ROWN_PTR)
    asm.ldr(1, FP, F_M)
    asm.lsl_imm(1, 1, 3)
    emit_mmap_anon(asm, 1, 9, err_code=6)
    asm.str(9, FP, F_ROWS_PTR)

    # Allocate hosp_hhi_num: H * 8, hosp_out: H * hosp_stride * 8
    asm.ldr(1, FP, F_H)
    asm.lsl_imm(1, 1, 3)
    emit_mmap_anon(asm, 1, 9, err_code=6)
    asm.str(9, FP, F_HHHI_PTR)

    asm.ldr(1, FP, F_H)
    asm.ldr(9, FP, F_HOSP_STRIDE)
    asm.mul(1, 1, 9)
    asm.lsl_imm(1, 1, 3)
    emit_mmap_anon(asm, 1, 9, err_code=6)
    asm.str(9, FP, F_HOUT_PTR)

    # Allocate pair_ids (max(P_cap,1)*8), pair_flags (max(P_cap,1)*8), pair_out (max(P_cap,1)*pair_stride*8)
    asm.ldr(19, FP, F_PCAP)
    asm.movz(9, 1)
    asm.cmp(19, 9)
    asm.csel(19, 19, 9, "hi")      # x19 = max(P_cap, 1)

    asm.lsl_imm(1, 19, 3)
    emit_mmap_anon(asm, 1, 9, err_code=6)
    asm.str(9, FP, F_PIDS_PTR)

    asm.lsl_imm(1, 19, 3)
    emit_mmap_anon(asm, 1, 9, err_code=6)
    asm.str(9, FP, F_PFLG_PTR)

    asm.ldr(9, FP, F_PAIR_STRIDE)
    asm.mul(1, 19, 9)
    asm.lsl_imm(1, 1, 3)
    emit_mmap_anon(asm, 1, 9, err_code=6)
    asm.str(9, FP, F_POUT_PTR)

    # =========================================================================
    # START TIMED COMPUTE REGION (isb; mrs CNTVCT_EL0)
    # =========================================================================
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, FP, F_T0)

    # -------------------------------------------------------------------------
    # PASS 1A: Per-ZIP N_z, shares s[m], ZIP HHI_z, hospital Q_h & HHI_num_h
    # -------------------------------------------------------------------------
    asm.ldr(19, FP, F_ZOFF_PTR)    # x19 = zip_off
    asm.ldr(20, FP, F_RHOSP_PTR)   # x20 = row_hosp
    asm.ldr(21, FP, F_RCASES_PTR)  # x21 = row_cases
    asm.ldr(22, FP, F_ROWN_PTR)    # x22 = row_N
    asm.ldr(23, FP, F_ROWS_PTR)    # x23 = row_s
    asm.ldr(24, FP, F_HOUT_PTR)    # x24 = hosp_out
    asm.ldr(25, FP, F_HHHI_PTR)    # x25 = hosp_hhi_num
    asm.ldr(26, FP, F_HOSP_STRIDE) # x26 = hosp_stride
    asm.lsl_imm(26, 26, 3)         # x26 = hosp_stride_bytes
    asm.ldr(27, FP, F_Z)           # x27 = Z

    asm.movz(28, 0)                # x28 = n_mono_zips
    asm.eor_v16b(15, 15, 15)       # d15 = total_discharges = 0.0
    asm.ldr_d_lit(14, c_one_d)     # d14 = 1.0
    asm.ldr_d_lit(13, c_10k_d)     # d13 = 10000.0

    asm.movz(9, 0)                 # x9 = z
    asm.label("_p1a_zip_loop")
    asm.cmp(9, 27)
    asm.b_cond("hs", "_p1a_zip_done")

    asm.ldr_w_reg_lsl2(10, 19, 9)  # s0 = zip_off[z]
    asm.add_imm(11, 9, 1)
    asm.ldr_w_reg_lsl2(11, 19, 11) # s1 = zip_off[z+1]

    # if (s1 - s0 == 1) n_mono_zips++
    asm.sub(12, 11, 10)
    asm.cmp_imm(12, 1)
    asm.b_cond("ne", "_p1a_not_mono")
    asm.add_imm(28, 28, 1)
    asm.label("_p1a_not_mono")

    # Sum N_z with 2-wide NEON .2d + tail
    asm.eor_v16b(0, 0, 0)          # v0 = [0, 0]
    asm.mov(12, 10)                # m = s0
    asm.sub_imm(13, 11, 1)         # s1 - 1
    asm.label("_p1a_sum_v")
    asm.cmp(12, 13)
    asm.b_cond("hs", "_p1a_sum_tail")
    asm.lsl_imm(14, 12, 3)
    asm.add(14, 21, 14)            # &row_cases[m]
    asm.ldur_q(1, 14, 0)
    asm.fadd_2d(0, 0, 1)
    asm.add_imm(12, 12, 2)
    asm.b("_p1a_sum_v")
    asm.label("_p1a_sum_tail")
    asm.faddp_d(0, 0)              # d0 = v0[0] + v0[1]
    asm.cmp(12, 11)
    asm.b_cond("hs", "_p1a_sum_done")
    asm.ldr_d_reg_lsl3(1, 21, 12)
    asm.fadd_d(0, 0, 1)
    asm.label("_p1a_sum_done")

    # total_discharges += N_z; inv_N = 1.0 / N_z
    asm.fadd_d(15, 15, 0)
    asm.fdiv_d(1, 14, 0)           # d1 = inv_N
    asm.dup_2d_elem0(2, 0)         # v2 = [N_z, N_z]
    asm.dup_2d_elem0(3, 1)         # v3 = [inv_N, inv_N]
    asm.eor_v16b(4, 4, 4)          # v4 = sum_s2 vec = [0, 0]

    # Store row_N[m], row_s[m], accumulate sum_s2 in 2-wide NEON .2d + tail
    asm.mov(12, 10)
    asm.label("_p1a_sh_v")
    asm.cmp(12, 13)
    asm.b_cond("hs", "_p1a_sh_tail")
    asm.lsl_imm(14, 12, 3)
    asm.add(15, 21, 14)            # &row_cases[m]
    asm.ldur_q(5, 15, 0)           # vq
    asm.fmul_2d(6, 5, 3)           # vs = vq * inv_N
    asm.add(15, 22, 14)            # &row_N[m]
    asm.stur_q(2, 15, 0)
    asm.add(15, 23, 14)            # &row_s[m]
    asm.stur_q(6, 15, 0)
    asm.fmla_2d(4, 6, 6)           # sum_s2 += vs * vs
    asm.add_imm(12, 12, 2)
    asm.b("_p1a_sh_v")
    asm.label("_p1a_sh_tail")
    asm.faddp_d(4, 4)              # d4 = sum_s2
    asm.cmp(12, 11)
    asm.b_cond("hs", "_p1a_sh_done")
    asm.ldr_d_reg_lsl3(5, 21, 12)  # q
    asm.fmul_d(6, 5, 1)            # s = q * inv_N
    asm.str_d_reg_lsl3(0, 22, 12)  # row_N[m] = N_z
    asm.str_d_reg_lsl3(6, 23, 12)  # row_s[m] = s
    asm.fmadd_d(4, 6, 6, 4)        # sum_s2 += s * s
    asm.label("_p1a_sh_done")

    # hhi_z = 10000.0 * sum_s2
    asm.fmul_d(4, 4, 13)           # d4 = hhi_z

    # Scatter-add Q_h and q * hhi_z into hosp_out[h, 0] and hosp_hhi_num[h]
    asm.mov(12, 10)
    asm.label("_p1a_scat")
    asm.cmp(12, 11)
    asm.b_cond("hs", "_p1a_scat_done")
    asm.ldr_w_reg_lsl2(14, 20, 12) # h = row_hosp[m]
    asm.ldr_d_reg_lsl3(5, 21, 12)  # q = row_cases[m]
    asm.mul(15, 14, 26)            # h * hosp_stride_bytes
    asm.add(15, 24, 15)            # &hosp_out[h, 0]
    asm.ldr_d(6, 15, 0)
    asm.fadd_d(6, 6, 5)
    asm.str_d(6, 15, 0)
    asm.ldr_d_reg_lsl3(7, 25, 14)  # hosp_hhi_num[h]
    asm.fmadd_d(7, 5, 4, 7)        # += q * hhi_z
    asm.str_d_reg_lsl3(7, 25, 14)
    asm.add_imm(12, 12, 1)
    asm.b("_p1a_scat")
    asm.label("_p1a_scat_done")

    asm.add_imm(9, 9, 1)
    asm.b("_p1a_zip_loop")

    asm.label("_p1a_zip_done")
    asm.str(28, FP, F_NMONO)
    asm.str_d(15, FP, F_TOTDIS)

    # Finalize hospital HHI_h = (Q_h > 0) ? hosp_hhi_num[h] / Q_h : 0.0
    asm.ldr(27, FP, F_H)
    asm.movz(9, 0)
    asm.label("_p1a_hhi_loop")
    asm.cmp(9, 27)
    asm.b_cond("hs", "_p1a_hhi_done")
    asm.mul(10, 9, 26)
    asm.add(10, 24, 10)            # &hosp_out[h, 0]
    asm.ldr_d(0, 10, 0)            # Q_h
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_p1a_hhi_pos")
    asm.eor_v16b(1, 1, 1)
    asm.str_d(1, 10, 8)
    asm.b("_p1a_hhi_next")
    asm.label("_p1a_hhi_pos")
    asm.ldr_d_reg_lsl3(1, 25, 9)   # hosp_hhi_num[h]
    asm.fdiv_d(1, 1, 0)
    asm.str_d(1, 10, 8)            # hosp_out[h, 1] = HHI_h
    asm.label("_p1a_hhi_next")
    asm.add_imm(9, 9, 1)
    asm.b("_p1a_hhi_loop")
    asm.label("_p1a_hhi_done")

    # -------------------------------------------------------------------------
    # PRELOAD ALL 15 `_ln_2d_hoisted` CONSTANTS INTO v16..v30 ONCE FOR PASS 1B & 2A!
    # -------------------------------------------------------------------------
    emit_ln_2d_preload_regs(asm, ln_consts)

    # -------------------------------------------------------------------------
    # PASS 1B: Contiguous 2-Wide NEON .2d Standalone Hospital WTP Across All C Caps
    # -------------------------------------------------------------------------
    asm.ldr(19, FP, F_SCAP_PTR)    # x19 = s_cap
    asm.ldr(20, FP, F_C)           # x20 = C
    asm.ldr(21, FP, F_M)           # x21 = M
    asm.ldr(22, FP, F_ROWS_PTR)    # x22 = row_s
    asm.ldr(23, FP, F_ROWN_PTR)    # x23 = row_N
    asm.ldr(24, FP, F_RHOSP_PTR)   # x24 = row_hosp
    asm.ldr(25, FP, F_HOUT_PTR)    # x25 = hosp_out
    asm.ldr(26, FP, F_HOSP_STRIDE)
    asm.lsl_imm(26, 26, 3)         # x26 = hosp_stride_bytes

    asm.movz(9, 0)                 # x9 = c
    asm.label("_p1b_c_loop")
    asm.cmp(9, 20)
    asm.b_cond("hs", "_p1b_done")

    asm.ldr_d_reg_lsl3(5, 19, 9)   # d5 = s_cap[c]
    asm.dup_2d_elem0(5, 5)         # v5 = [sc, sc]
    asm.add_imm(27, 9, 2)
    asm.add(27, 25, 27, shift_lsl=3) # x27 = &hosp_out[0, 2 + c] (pre-offset base!)

    asm.movz(10, 0)                # x10 = m
    asm.sub_imm(11, 21, 1)         # M - 1
    asm.label("_p1b_m_vec")
    asm.cmp(10, 11)
    asm.b_cond("hs", "_p1b_m_tail")

    asm.add(13, 22, 10, shift_lsl=3) # &row_s[m]
    asm.ldur_q(6, 13, 0)           # v6 = [s[m], s[m+1]]
    asm.add(13, 23, 10, shift_lsl=3) # &row_N[m]
    asm.ldur_q(7, 13, 0)           # v7 = [N[m], N[m+1]]

    asm.fmin_2d(6, 6, 5)           # seff = min(s, sc) (IEEE-754 NaN-propagating)
    asm.fsub_2d(0, 18, 6)          # v0 = 1.0 - seff (v18 == 1.0)
    emit_ln_2d_hoisted_inline(asm) # v0 = ln(1 - seff), ZERO call overhead!
    asm.fmul_2d(0, 0, 7)           # v0 = N * ln(1 - seff)
    asm.ext_v16b(6, 0, 0, 8)       # d6 = lane 1; d0 = lane 0
    asm.fneg_d(0, 0)               # -N0 * ln(...)
    asm.fneg_d(6, 6)               # -N1 * ln(...)

    # Scatter-add lane 0 -> row_hosp[m], lane 1 -> row_hosp[m+1]
    asm.ldr_w_reg_lsl2(13, 24, 10)
    asm.madd(13, 13, 26, 27)
    asm.ldr_d(7, 13, 0)
    asm.fadd_d(7, 7, 0)
    asm.str_d(7, 13, 0)

    asm.add_imm(14, 10, 1)
    asm.ldr_w_reg_lsl2(13, 24, 14)
    asm.madd(13, 13, 26, 27)
    asm.ldr_d(7, 13, 0)
    asm.fadd_d(7, 7, 6)
    asm.str_d(7, 13, 0)

    asm.add_imm(10, 10, 2)
    asm.b("_p1b_m_vec")

    asm.label("_p1b_m_tail")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_p1b_c_next")
    asm.ldr_d_reg_lsl3(6, 22, 10)  # s[M-1]
    asm.ldr_d_reg_lsl3(7, 23, 10)  # N[M-1]
    asm.fmin_d(6, 6, 5)            # seff
    asm.fsub_d(0, 18, 6)           # 1 - seff in lane 0
    asm.ins_d_from_d0(0, 1, 18)    # lane 1 = 1.0 (ln(1) = 0)
    asm.bl("_ln_2d_hoisted")
    asm.fmul_d(0, 0, 7)
    asm.fneg_d(0, 0)
    asm.ldr_w_reg_lsl2(13, 24, 10)
    asm.madd(13, 13, 26, 27)
    asm.ldr_d(7, 13, 0)
    asm.fadd_d(7, 7, 0)
    asm.str_d(7, 13, 0)

    asm.label("_p1b_c_next")
    asm.add_imm(9, 9, 1)
    asm.b("_p1b_c_loop")
    asm.label("_p1b_done")

    # -------------------------------------------------------------------------
    # PASS 2A: All-Overlapping-Pairs ZIP-by-ZIP Co-Occurrence 2-Wide NEON Sweep
    # -------------------------------------------------------------------------
    # Persistent registers across Pass 2A (ZERO inner-loop stack spills!):
    #   v16..v30 = 15 hoisted ln_2d constants (v18 == 1.0, v30 == 2^54)
    #   v31 = [N_z, N_z], v15 = [-N_z, -N_z]
    #   x8  = s_cap_ptr, x9 = C, x11 = row_cases_ptr, x12 = pair_stride_bytes
    #   x16 = pair_out_ptr, x17 = row_s_ptr
    #   x19 = ht_ptr, x20 = ht_mask, x21 = ht_shift, x22 = pair_ids_ptr, x23 = P (0)
    #   x24 = row_hosp_ptr, x25 = i, x26 = j, x27 = FIB_HASH_MUL, x28 = s1
    asm.ldr(8, FP, F_SCAP_PTR)
    asm.ldr(9, FP, F_C)
    asm.ldr(11, FP, F_RCASES_PTR)
    asm.ldr(12, FP, F_PAIR_STRIDE)
    asm.lsl_imm(12, 12, 3)         # x12 = pair_stride_bytes
    asm.ldr(16, FP, F_POUT_PTR)
    asm.ldr(17, FP, F_ROWS_PTR)
    asm.ldr(19, FP, F_HT_PTR)
    asm.ldr(20, FP, F_HT_MASK)
    asm.ldr(21, FP, F_HT_SHIFT)
    asm.ldr(22, FP, F_PIDS_PTR)
    asm.movz(23, 0)                # P = 0
    asm.ldr(24, FP, F_RHOSP_PTR)
    asm.mov_imm64(27, FIB_HASH_MUL)

    asm.movz(6, 0)
    asm.str(6, FP, F_Z_CUR)        # z = 0
    asm.label("_p2a_zip_loop")
    asm.ldr(5, FP, F_Z_CUR)
    asm.ldr(6, FP, F_Z)
    asm.cmp(5, 6)
    asm.b_cond("hs", "_p2a_done")

    asm.ldr(6, FP, F_ZOFF_PTR)
    asm.ldr_w_reg_lsl2(25, 6, 5)   # s0 = zip_off[z] -> i starts at s0
    asm.add_imm(7, 5, 1)
    asm.ldr_w_reg_lsl2(28, 6, 7)   # s1 = zip_off[z+1]
    asm.sub(6, 28, 25)             # k = s1 - s0
    asm.cmp_imm(6, 2)
    asm.b_cond("lo", "_p2a_zip_next")

    # Load N_z -> v31 = [N_z, N_z], v15 = [-N_z, -N_z]
    asm.ldr(6, FP, F_ROWN_PTR)
    asm.ldr_d_reg_lsl3(31, 6, 25)
    asm.fneg_d(15, 31)
    asm.dup_2d_elem0(31, 31)
    asm.dup_2d_elem0(15, 15)

    # Outer hospital loop: i = s0 .. s1 - 2
    asm.label("_p2a_i_loop")
    asm.add_imm(6, 25, 1)          # i + 1
    asm.cmp(6, 28)
    asm.b_cond("hs", "_p2a_zip_next")

    asm.ldr_w_reg_lsl2(15, 24, 25) # a = row_hosp[i]
    asm.lsl_imm(15, 15, 32)        # x15 = key_hi = a << 32

    asm.ldr_d_reg_lsl3(13, 11, 25) # qa = row_cases[i]
    asm.dup_2d_elem0(13, 13)       # v13 = [qa, qa]

    asm.ldr_d_reg_lsl3(14, 17, 25) # sa = row_s[i]
    asm.fsub_d(12, 18, 14)         # 1.0 - sa (if rounding produces 0.0, post-compute finiteness check exits 7)
    asm.fdiv_d(12, 18, 12)         # inv_1msa = 1.0 / (1.0 - sa)
    asm.dup_2d_elem0(14, 14)       # v14 = [sa, sa]
    asm.dup_2d_elem0(12, 12)       # v12 = [inv_1msa, inv_1msa]

    asm.add_imm(26, 25, 1)         # j = i + 1

    # Inner 2-wide NEON .2d loop: while (j + 1 < s1) -- ZERO stack loads, INLINED hash probe!
    asm.label("_p2a_j_vec")
    asm.add_imm(6, 26, 1)
    asm.cmp(6, 28)
    asm.b_cond("hs", "_p2a_j_tail")

    # Inline lookup/insert (a, b0) -> po0 (x14) and (a, b1) -> po1 (x13)
    asm.ldr_w_reg_lsl2(0, 24, 26)  # b0 = row_hosp[j]
    asm.orr_reg(0, 15, 0)          # key0 = (a << 32) | b0
    _emit_ht_find_or_insert_inline(asm, 0, 14, tag="jvec0")

    asm.add_imm(7, 26, 1)
    asm.ldr_w_reg_lsl2(0, 24, 7)   # b1 = row_hosp[j+1]
    asm.orr_reg(0, 15, 0)          # key1 = (a << 32) | b1
    _emit_ht_find_or_insert_inline(asm, 0, 13, tag="jvec1")

    # Load v_qb = [qb0, qb1] (v5), v_sb = [sb0, sb1] (v11)
    asm.add(7, 11, 26, shift_lsl=3) # &row_cases[j]
    asm.ldur_q(5, 7, 0)            # v5 = v_qb
    asm.add(7, 17, 26, shift_lsl=3) # &row_s[j]
    asm.ldur_q(11, 7, 0)           # v11 = v_sb

    # Compute 2-wide diversion numerators & ΔHHI numerator
    asm.fmul_2d(6, 14, 11)         # v6 = v_prod = sa * sb
    asm.fmul_2d(7, 31, 6)          # v7 = v_Nprod = N_z * prod
    asm.fmul_2d(8, 7, 12)          # v8 = v_dab = N_prod * inv_1msa
    asm.fsub_2d(9, 18, 11)         # v9 = 1.0 - sb
    asm.fdiv_2d(9, 7, 9)           # v9 = v_dba = N_prod / (1.0 - sb)
    asm.ldr_q_lit(7, c_20k_2d)     # v7 = [20000.0, 20000.0]
    asm.fadd_2d(5, 13, 5)          # v5 = qa + qb
    asm.fmul_2d(6, 7, 6)           # v6 = 20000.0 * prod
    asm.fmul_2d(5, 5, 6)           # v5 = v_dhhi = (qa + qb) * 20000 * prod

    # Scatter-add po0[0..1] and po1[0..1] via 128-bit NEON zip1/zip2 + fadd.2d!
    asm.zip1_2d(6, 8, 9)           # v6 = [dab0, dba0]
    asm.zip2_2d(7, 8, 9)           # v7 = [dab1, dba1]
    asm.ldur_q(0, 14, 0)
    asm.fadd_2d(0, 0, 6)
    asm.stur_q(0, 14, 0)
    asm.ldur_q(0, 13, 0)
    asm.fadd_2d(0, 0, 7)
    asm.stur_q(0, 13, 0)

    asm.ext_v16b(6, 5, 5, 8)       # d6 = dhhi1, d5 = dhhi0
    asm.ldr_d(0, 14, 24)
    asm.fadd_d(0, 0, 5)
    asm.str_d(0, 14, 24)
    asm.ldr_d(0, 13, 24)
    asm.fadd_d(0, 0, 6)
    asm.str_d(0, 13, 24)

    # shared_zips (+= 1.0 at offset 40)
    asm.ldr_d(0, 14, 40)
    asm.fadd_d(0, 0, 18)           # d18 == 1.0
    asm.str_d(0, 14, 40)
    asm.ldr_d(0, 13, 40)
    asm.fadd_d(0, 0, 18)
    asm.str_d(0, 13, 40)

    # Capps-Dranove-Satterthwaite ΔWTP across all C caps (2 pairs simultaneously in NEON .2d!)
    asm.fadd_2d(10, 14, 11)        # v10 = v_sum = sa + sb
    asm.movz(10, 0)                # x10 = c (x8 = s_cap_ptr, x9 = C already in registers!)
    asm.label("_p2a_jvec_c")
    asm.cmp(10, 9)
    asm.b_cond("hs", "_p2a_jvec_c_done")

    asm.ldr_d_reg_lsl3(5, 8, 10)   # d5 = s_cap[c]
    asm.dup_2d_elem0(5, 5)         # v5 = [sc, sc]
    asm.fmin_2d(6, 10, 5)          # v6 = sum_eff = min(sa+sb, sc)
    asm.fmin_2d(7, 14, 5)          # v7 = sa_eff  = min(sa, sc)
    asm.fmin_2d(8, 11, 5)          # v8 = sb_eff  = min(sb, sc)
    asm.fsub_2d(6, 18, 6)          # v6 = 1 - sum_eff
    asm.fsub_2d(7, 18, 7)          # v7 = 1 - sa_eff
    asm.fsub_2d(8, 18, 8)          # v8 = 1 - sb_eff
    asm.fmul_2d(7, 7, 8)           # v7 = (1 - sa_eff)*(1 - sb_eff)
    asm.fdiv_2d(0, 6, 7)           # v0 = ratio
    emit_ln_2d_hoisted_inline(asm) # v0 = ln(ratio), inline ZERO call overhead!
    asm.fmul_2d(0, 0, 15)          # v0 = -N_z * ln(ratio) = [dWTP0, dWTP1]
    asm.ext_v16b(6, 0, 0, 8)       # d6 = dWTP1, d0 = dWTP0

    asm.add_imm(6, 10, 6)          # col = 6 + c
    asm.ldr_d_reg_lsl3(7, 14, 6)
    asm.fadd_d(7, 7, 0)
    asm.str_d_reg_lsl3(7, 14, 6)
    asm.ldr_d_reg_lsl3(7, 13, 6)
    asm.fadd_d(7, 7, 6)
    asm.str_d_reg_lsl3(7, 13, 6)

    asm.add_imm(10, 10, 1)
    asm.b("_p2a_jvec_c")
    asm.label("_p2a_jvec_c_done")

    asm.add_imm(26, 26, 2)
    asm.b("_p2a_j_vec")

    # Scalar tail if (s1 - 1 - i) is odd (j == s1 - 1)
    asm.label("_p2a_j_tail")
    asm.cmp(26, 28)
    asm.b_cond("hs", "_p2a_i_next")

    asm.ldr_w_reg_lsl2(0, 24, 26)  # b = row_hosp[j]
    asm.orr_reg(0, 15, 0)          # key = (a << 32) | b
    _emit_ht_find_or_insert_inline(asm, 0, 14, tag="jtail")

    asm.ldr_d_reg_lsl3(5, 11, 26)  # d5 = qb = row_cases[j]
    asm.ldr_d_reg_lsl3(11, 17, 26) # d11 = sb = row_s[j]

    asm.fmul_d(6, 14, 11)          # prod = sa * sb
    asm.fmul_d(7, 31, 6)           # N_prod = N_z * prod
    asm.fmul_d(8, 7, 12)           # dab = N_prod * inv_1msa
    asm.fsub_d(9, 18, 11)          # 1 - sb
    asm.fdiv_d(9, 7, 9)            # dba = N_prod / (1 - sb)
    asm.ldr_d_lit(7, c_20k_2d)     # d7 = 20000.0
    asm.fadd_d(5, 13, 5)           # qa + qb
    asm.fmul_d(6, 7, 6)            # 20000 * prod
    asm.fmul_d(5, 5, 6)            # dhhi

    asm.ldr_d(0, 14, 0)
    asm.fadd_d(0, 0, 8)
    asm.str_d(0, 14, 0)
    asm.ldr_d(0, 14, 8)
    asm.fadd_d(0, 0, 9)
    asm.str_d(0, 14, 8)
    asm.ldr_d(0, 14, 24)
    asm.fadd_d(0, 0, 5)
    asm.str_d(0, 14, 24)
    asm.ldr_d(0, 14, 40)
    asm.fadd_d(0, 0, 18)
    asm.str_d(0, 14, 40)

    asm.fadd_d(10, 14, 11)         # d10 = sum_s = sa + sb
    asm.movz(10, 0)                # c = 0 (x8 = s_cap_ptr, x9 = C already in registers!)
    asm.label("_p2a_jtail_c")
    asm.cmp(10, 9)
    asm.b_cond("hs", "_p2a_i_next")

    asm.ldr_d_reg_lsl3(5, 8, 10)   # sc
    asm.fmin_d(6, 10, 5)           # sum_eff
    asm.fmin_d(7, 14, 5)           # sa_eff
    asm.fmin_d(8, 11, 5)           # sb_eff
    asm.fsub_d(6, 18, 6)
    asm.fsub_d(7, 18, 7)
    asm.fsub_d(8, 18, 8)
    asm.fmul_d(7, 7, 8)
    asm.fdiv_d(0, 6, 7)            # lane 0 = ratio
    asm.ins_d_from_d0(0, 1, 18)    # lane 1 = 1.0
    asm.bl("_ln_2d_hoisted")
    asm.fmul_d(0, 0, 15)           # -N_z * ln(ratio)
    asm.add_imm(6, 10, 6)
    asm.ldr_d_reg_lsl3(7, 14, 6)
    asm.fadd_d(7, 7, 0)
    asm.str_d_reg_lsl3(7, 14, 6)

    asm.add_imm(10, 10, 1)
    asm.b("_p2a_jtail_c")

    asm.label("_p2a_i_next")
    asm.add_imm(25, 25, 1)
    asm.b("_p2a_i_loop")

    asm.label("_p2a_zip_next")
    asm.ldr(5, FP, F_Z_CUR)
    asm.add_imm(5, 5, 1)
    asm.str(5, FP, F_Z_CUR)
    asm.b("_p2a_zip_loop")

    asm.label("_p2a_done")
    asm.str(23, FP, F_P)           # Save exact discovered unique pair count P!

    # -------------------------------------------------------------------------
    # PASS 2B: Finalize All P Pairs (D_ab, D_ba, pre/d/post HHI, %dWTP, FTC Flags)
    # -------------------------------------------------------------------------
    asm.ldr(19, FP, F_P)           # x19 = P
    asm.ldr(20, FP, F_PIDS_PTR)    # x20 = pair_ids
    asm.ldr(21, FP, F_POUT_PTR)    # x21 = pair_out
    asm.ldr(22, FP, F_HOUT_PTR)    # x22 = hosp_out
    asm.ldr(23, FP, F_HHHI_PTR)    # x23 = hosp_hhi_num
    asm.ldr(24, FP, F_PFLG_PTR)    # x24 = pair_flags
    asm.ldr(25, FP, F_HOSP_STRIDE)
    asm.lsl_imm(25, 25, 3)         # x25 = hosp_stride_bytes
    asm.ldr(26, FP, F_PAIR_STRIDE)
    asm.lsl_imm(26, 26, 3)         # x26 = pair_stride_bytes
    asm.ldr(27, FP, F_C)           # x27 = C

    # c_ref = (C > 1) ? 1 : 0 -> col_ref = 6 + C + c_ref
    asm.movz(9, 1)
    asm.movz(10, 0)
    asm.cmp_imm(27, 1)
    asm.csel(28, 9, 10, "hi")      # x28 = c_ref
    asm.add(28, 28, 27)
    asm.add_imm(28, 28, 6)         # x28 = col index of %dWTP(c_ref)

    asm.ldr_d_lit(10, c_100_d)     # d10 = 100.0
    asm.ldr_d(11, FP, F_HHI_THRESH)
    asm.ldr_d(12, FP, F_DHHI_THRESH)
    asm.ldr_d(13, FP, F_WTP_THRESH)

    asm.movz(15, 0)                # x15 = n_ftc
    asm.movz(16, 0)                # x16 = n_wtp
    asm.movz(17, 0)                # x17 = n_both

    asm.movz(9, 0)                 # x9 = p
    asm.label("_p2b_loop")
    asm.cmp(9, 19)
    asm.b_cond("hs", "_p2b_done")

    asm.lsl_imm(10, 9, 3)          # p * 8
    asm.add(10, 20, 10)
    asm.ldr_w(6, 10, 0)            # a
    asm.ldr_w(7, 10, 4)            # b

    asm.mul(10, 6, 25)
    asm.add(10, 22, 10)            # x10 = ha = &hosp_out[a, 0]
    asm.mul(11, 7, 25)
    asm.add(11, 22, 11)            # x11 = hb = &hosp_out[b, 0]
    asm.mul(12, 9, 26)
    asm.add(12, 21, 12)            # x12 = po = &pair_out[p, 0]

    asm.ldr_d(0, 10, 0)            # Qa
    asm.ldr_d(1, 11, 0)            # Qb
    asm.fadd_d(2, 0, 1)            # Qab = Qa + Qb

    # D_ab = po[0] / Qa; D_ba = po[1] / Qb
    asm.ldr_d(3, 12, 0)
    asm.fdiv_d(3, 3, 0)
    asm.str_d(3, 12, 0)
    asm.ldr_d(4, 12, 8)
    asm.fdiv_d(4, 4, 1)
    asm.str_d(4, 12, 8)

    # pre_HHI = (hosp_hhi_num[a] + hosp_hhi_num[b]) / Qab
    asm.ldr_d_reg_lsl3(3, 23, 6)
    asm.ldr_d_reg_lsl3(4, 23, 7)
    asm.fadd_d(3, 3, 4)
    asm.fdiv_d(3, 3, 2)            # d3 = pre_HHI
    asm.str_d(3, 12, 16)

    # dHHI = po[3] / Qab; post_HHI = pre_HHI + dHHI
    asm.ldr_d(4, 12, 24)
    asm.fdiv_d(4, 4, 2)            # d4 = dHHI
    asm.str_d(4, 12, 24)
    asm.fadd_d(5, 3, 4)            # d5 = post_HHI
    asm.str_d(5, 12, 32)

    # %dWTP(c) = 100.0 * po[6+c] / (ha[2+c] + hb[2+c])
    asm.movz(8, 0)                 # c = 0
    asm.label("_p2b_c_loop")
    asm.cmp(8, 27)
    asm.b_cond("hs", "_p2b_c_done")
    asm.add_imm(13, 8, 2)          # 2 + c
    asm.ldr_d_reg_lsl3(6, 10, 13)  # WTP_a(c)
    asm.ldr_d_reg_lsl3(7, 11, 13)  # WTP_b(c)
    asm.fadd_d(6, 6, 7)            # denom_wtp
    asm.add_imm(13, 8, 6)          # 6 + c
    asm.add(14, 13, 27)            # 6 + C + c
    asm.fcmp_d_zero(6)
    asm.b_cond("gt", "_p2b_wtp_pos")
    asm.eor_v16b(7, 7, 7)
    asm.str_d_reg_lsl3(7, 12, 14)
    asm.b("_p2b_c_next")
    asm.label("_p2b_wtp_pos")
    asm.ldr_d_reg_lsl3(7, 12, 13)  # dWTP(c)
    asm.fmul_d(7, 7, 10)           # 100 * dWTP
    asm.fdiv_d(7, 7, 6)            # %dWTP
    asm.str_d_reg_lsl3(7, 12, 14)
    asm.label("_p2b_c_next")
    asm.add_imm(8, 8, 1)
    asm.b("_p2b_c_loop")
    asm.label("_p2b_c_done")

    # Screening flags: f_ftc = (post_HHI > hhi_thresh) & (dHHI > dhhi_thresh)
    asm.movz(13, 0)                # f_ftc = 0
    asm.fcmp_d(5, 11)              # post_HHI > hhi_thresh
    asm.b_cond("gt", "_p2b_ftc1")
    asm.b("_p2b_ftc_done")
    asm.label("_p2b_ftc1")
    asm.fcmp_d(4, 12)              # dHHI > dhhi_thresh
    asm.b_cond("gt", "_p2b_ftc2")
    asm.b("_p2b_ftc_done")
    asm.label("_p2b_ftc2")
    asm.movz(13, 1)
    asm.label("_p2b_ftc_done")

    # f_wtp = (%dWTP(c_ref) >= wtp_thresh)
    asm.movz(14, 0)
    asm.ldr_d_reg_lsl3(6, 12, 28)
    asm.fcmp_d(6, 13)
    asm.b_cond("ge", "_p2b_wtp_yes")
    asm.b("_p2b_wtp_done")
    asm.label("_p2b_wtp_yes")
    asm.movz(14, 1)
    asm.label("_p2b_wtp_done")

    asm.and_reg(8, 13, 14)         # f_both = f_ftc & f_wtp
    asm.add(15, 15, 13)            # n_ftc += f_ftc
    asm.add(16, 16, 14)            # n_wtp += f_wtp
    asm.add(17, 17, 8)             # n_both += f_both
    asm.orr_reg(13, 13, 14, shift_lsl=1)
    asm.orr_reg(13, 13, 8, shift_lsl=2)
    asm.str_reg_lsl3(13, 24, 9)    # pair_flags[p]

    asm.add_imm(9, 9, 1)
    asm.b("_p2b_loop")

    asm.label("_p2b_done")
    asm.str(15, FP, F_NFTC)
    asm.str(16, FP, F_NWTP)
    asm.str(17, FP, F_NBOTH)

    # =========================================================================
    # END TIMED COMPUTE REGION
    # =========================================================================
    asm.isb()
    asm.mrs_cntvct(9)
    asm.ldr(10, FP, F_T0)
    asm.sub(9, 9, 10)
    asm.str(9, FP, F_TICKS)

    # =========================================================================
    # POST-COMPUTE IEEE-754 FINITENESS AUDIT (exit 7 on any Inf/NaN output!)
    # =========================================================================
    asm.ldr(9, FP, F_TOTDIS)
    _emit_check_finite_x(asm, 9, 10, "_fail_dom_7")

    asm.ldr(0, FP, F_HOUT_PTR)
    asm.ldr(1, FP, F_H)
    asm.ldr(9, FP, F_HOSP_STRIDE)
    asm.mul(1, 1, 9)
    asm.bl("_check_all_finite")

    asm.ldr(0, FP, F_POUT_PTR)
    asm.ldr(1, FP, F_P)
    asm.ldr(9, FP, F_PAIR_STRIDE)
    asm.mul(1, 1, 9)
    asm.bl("_check_all_finite")

    # =========================================================================
    # PACK & WRITE 128-BYTE HEADER + PAYLOAD TO OUTPUT FILE
    # =========================================================================
    asm.ldr(19, FP, F_H)
    asm.ldr(20, FP, F_HOSP_STRIDE)
    asm.mul(21, 19, 20)
    asm.lsl_imm(21, 21, 3)         # x21 = hosp_bytes

    asm.ldr(22, FP, F_P)
    asm.lsl_imm(23, 22, 3)         # x23 = pids_bytes = pflg_bytes = P * 8
    asm.ldr(24, FP, F_PAIR_STRIDE)
    asm.mul(25, 22, 24)
    asm.lsl_imm(25, 25, 3)         # x25 = pout_bytes

    asm.add_imm(26, 21, 128)
    asm.add(26, 26, 23)
    asm.add(26, 26, 23)
    asm.add(26, 26, 25)            # x26 = total_out_bytes

    emit_mmap_anon(asm, 26, 27, err_code=6)  # x27 = out_buf

    # Populate 128-byte HOSPWTPO header
    asm.mov_imm64(9, OUT_MAGIC_U64)
    asm.str(9, 27, 0)
    asm.movz(9, 1)
    asm.str_w(9, 27, 8)            # version = 1
    asm.movz(9, 0)
    asm.str_w(9, 27, 12)           # mode = 0
    asm.ldr(9, FP, F_H)
    asm.str_w(9, 27, 16)
    asm.ldr(9, FP, F_Z)
    asm.str_w(9, 27, 20)
    asm.ldr(9, FP, F_M)
    asm.str_w(9, 27, 24)
    asm.ldr(9, FP, F_C)
    asm.str_w(9, 27, 28)
    asm.ldr(9, FP, F_P)
    asm.str(9, 27, 32)
    asm.ldr(9, FP, F_E)
    asm.str(9, 27, 40)
    asm.ldr(9, FP, F_TICKS)
    asm.str(9, 27, 48)
    asm.ldr(9, FP, F_CNTFRQ)
    asm.str(9, 27, 56)
    asm.ldr(9, FP, F_NFTC)
    asm.str(9, 27, 64)
    asm.ldr(9, FP, F_NWTP)
    asm.str(9, 27, 72)
    asm.ldr(9, FP, F_NBOTH)
    asm.str(9, 27, 80)
    asm.ldr(9, FP, F_NMONO)
    asm.str(9, 27, 88)
    asm.ldr(9, FP, F_TOTDIS)
    asm.str(9, 27, 96)
    asm.ldr(9, FP, F_HOSP_STRIDE)
    asm.str(9, 27, 104)
    asm.ldr(9, FP, F_PAIR_STRIDE)
    asm.str(9, 27, 112)
    asm.movz(9, 0)
    asm.str(9, 27, 120)            # reserved = 0

    # Copy hosp_out, pair_ids, pair_flags, pair_out into out_buf
    asm.add_imm(28, 27, 128)       # dst cursor
    asm.mov(0, 28)
    asm.ldr(1, FP, F_HOUT_PTR)
    asm.mov(2, 21)
    asm.bl("_copy_qwords")
    asm.add(28, 28, 21)

    asm.mov(0, 28)
    asm.ldr(1, FP, F_PIDS_PTR)
    asm.mov(2, 23)
    asm.bl("_copy_qwords")
    asm.add(28, 28, 23)

    asm.mov(0, 28)
    asm.ldr(1, FP, F_PFLG_PTR)
    asm.mov(2, 23)
    asm.bl("_copy_qwords")
    asm.add(28, 28, 23)

    asm.mov(0, 28)
    asm.ldr(1, FP, F_POUT_PTR)
    asm.mov(2, 25)
    asm.bl("_copy_qwords")

    # Write output file (TOCTOU-free open without O_TRUNC -> fstat64 -> ftruncate -> write)
    asm.ldr(0, FP, F_OUT_PATH)
    asm.mov(1, 27)
    asm.mov(2, 26)
    asm.ldr(3, FP, F_IN_DEV)
    asm.ldr(4, FP, F_IN_INO)
    asm.bl("_write_file")

    # Close pinned input fd
    asm.ldr(0, FP, F_IN_FD)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # Print summary line to stdout (zero libc!)
    emit_write_literal(asm, "_msg_ok", b"hospwtp_ok H=")
    asm.ldr(0, FP, F_H)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_z", b" Z=")
    asm.ldr(0, FP, F_Z)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_m", b" M=")
    asm.ldr(0, FP, F_M)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_p", b" P=")
    asm.ldr(0, FP, F_P)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_ftc", b" ftc=")
    asm.ldr(0, FP, F_NFTC)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_wtp", b" wtp=")
    asm.ldr(0, FP, F_NWTP)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_t", b" ticks=")
    asm.ldr(0, FP, F_TICKS)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_f", b" cntfrq=")
    asm.ldr(0, FP, F_CNTFRQ)
    asm.bl("_print_u64")
    emit_print_newline(asm, "_msg_nl")
    emit_exit(asm, 0)

    # =========================================================================
    # MODE 1: DIRECT BINARY `ln_2d` ULP PROBE
    # =========================================================================
    asm.label("_mode1_entry")
    asm.cbnz(10, "_fail_hdr_3")    # H == 0
    asm.cbnz(11, "_fail_hdr_3")    # Z == 0
    asm.cbnz(13, "_fail_hdr_3")    # C == 0
    asm.cbz(12, "_fail_hdr_3")     # M >= 1
    asm.mov_imm64(14, MAX_LN_M)
    asm.cmp(12, 14)
    asm.b_cond("hi", "_fail_hdr_3")

    # expected_bytes = 64 + M * 8
    asm.lsl_imm(14, 12, 3)
    asm.add_imm(14, 14, 64)
    asm.cmp(14, 20)
    asm.b_cond("ne", "_fail_hdr_3")

    # Validate all x[0..M-1]: finite and strictly > 0.0 -> exit(7)
    asm.add_imm(21, 19, 64)        # x21 = x_ptr
    asm.mov(22, 12)                # x22 = M
    asm.movz(9, 0)
    asm.label("_m1_val_loop")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_m1_val_done")
    asm.ldr_reg_lsl3(10, 21, 9)
    _emit_check_finite_x(asm, 10, 11, "_fail_dom_7")
    asm.fmov_d_x(0, 10)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_m1_val_gt0")
    asm.b("_fail_dom_7")
    asm.label("_m1_val_gt0")
    asm.add_imm(9, 9, 1)
    asm.b("_m1_val_loop")
    asm.label("_m1_val_done")

    # Allocate out_buf = 128 + M * 8
    asm.lsl_imm(23, 22, 3)
    asm.add_imm(24, 23, 128)
    emit_mmap_anon(asm, 24, 25, err_code=6)  # x25 = out_buf
    asm.add_imm(26, 25, 128)       # x26 = y_ptr

    emit_ln_2d_preload_regs(asm, ln_consts)

    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, FP, F_T0)

    asm.movz(9, 0)
    asm.sub_imm(10, 22, 1)
    asm.label("_m1_vec")
    asm.cmp(9, 10)
    asm.b_cond("hs", "_m1_tail")
    asm.lsl_imm(11, 9, 3)
    asm.add(12, 21, 11)
    asm.ldur_q(0, 12, 0)
    asm.bl("_ln_2d_hoisted")
    asm.add(12, 26, 11)
    asm.stur_q(0, 12, 0)
    asm.add_imm(9, 9, 2)
    asm.b("_m1_vec")

    asm.label("_m1_tail")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_m1_done")
    asm.ldr_d_reg_lsl3(0, 21, 9)
    asm.ins_d_from_d0(0, 1, 18)    # lane 1 = 1.0
    asm.bl("_ln_2d_hoisted")
    asm.str_d_reg_lsl3(0, 26, 9)

    asm.label("_m1_done")
    asm.isb()
    asm.mrs_cntvct(9)
    asm.ldr(10, FP, F_T0)
    asm.sub(9, 9, 10)
    asm.str(9, FP, F_TICKS)

    # Post-compute finiteness audit on mode=1 outputs (exit 7 on any Inf/NaN)
    asm.mov(0, 26)
    asm.mov(1, 22)
    asm.bl("_check_all_finite")

    # Header for mode=1
    asm.mov_imm64(9, OUT_MAGIC_U64)
    asm.str(9, 25, 0)
    asm.movz(9, 1)
    asm.str_w(9, 25, 8)            # version = 1
    asm.str_w(9, 25, 12)           # mode = 1
    asm.str_w(22, 25, 24)          # M
    asm.ldr(9, FP, F_TICKS)
    asm.str(9, 25, 48)
    asm.ldr(9, FP, F_CNTFRQ)
    asm.str(9, 25, 56)

    asm.ldr(0, FP, F_OUT_PATH)
    asm.mov(1, 25)
    asm.mov(2, 24)
    asm.ldr(3, FP, F_IN_DEV)
    asm.ldr(4, FP, F_IN_INO)
    asm.bl("_write_file")

    asm.ldr(0, FP, F_IN_FD)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    emit_write_literal(asm, "_msg_ln_ok", b"hospwtp_ln_ok M=")
    asm.mov(0, 22)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_ln_t", b" ticks=")
    asm.ldr(0, FP, F_TICKS)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_ln_f", b" cntfrq=")
    asm.ldr(0, FP, F_CNTFRQ)
    asm.bl("_print_u64")
    emit_print_newline(asm, "_msg_ln_nl")
    emit_exit(asm, 0)

    # =========================================================================
    # ERROR EXITS
    # =========================================================================
    asm.label("_fail_hdr_3")
    emit_exit(asm, 3)

    asm.label("_fail_dom_7")
    emit_exit(asm, 7)

    # =========================================================================
    # SUBROUTINES
    # =========================================================================
    emit_open_lseek_mmap_ro_subroutine(asm, "_open_mmap_ro")
    emit_check_not_same_path_subroutine(asm, "_check_not_same_path")
    emit_write_file_subroutine(asm, "_write_file")
    emit_print_u64_subroutine(asm, "_print_u64")
    emit_ln_2d_hoisted_subroutine(asm, "_ln_2d_hoisted")
    _emit_check_all_finite_subroutine(asm, "_check_all_finite")
    _emit_copy_qwords_subroutine(asm, "_copy_qwords")

    machine_bytes, code_len = asm.assemble()
    meta = emit_macho_arm64(machine_bytes, code_len, out_path, identifier="hospwtp_arm64")
    print(
        f"Built {out_path.relative_to(ROOT)}: {meta['total_bytes']:,} B "
        f"({meta['instruction_count']:,} instructions, {meta['rodata_bytes']:,} B rodata), "
        f"sha256={meta['sha256'][:16]}..."
    )
    return meta


if __name__ == "__main__":
    build_hospwtp_binary()
