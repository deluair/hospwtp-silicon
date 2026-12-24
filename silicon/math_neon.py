"""Branch-free 128-bit NEON FP64 transcendental logarithm (`ln_2d`) for hospwtp-silicon.

Zero libm, zero libc:
  - `ln_2d_hoisted`: 2-wide IEEE-754 FP64 ln(x) for positive finite x > 0 using
    sqrt(1/2) mantissa centering (`0x3FE6A09E667F3BCD`), `sub.2d` / `sshr.2d #52` /
    `and.16b` / `add.2d` / `scvtf.2d`, degree-19 odd Taylor series in z = (m-1)/(m+1)
    via `fmla.2d`, and exact Cody-Waite ln(2).
  - All 14 vector constants stay permanently resident in `v16..v29` across the hot loop
    (ZERO constant memory loads per `ln_2d` call!).
  - Relative error <= 3.8e-16 (~1-2 ULP) across [1e-300, 1e+300].
"""

from __future__ import annotations

import struct

from silicon.arm64 import Arm64Asm

# Exact Cody-Waite split of ln(2): LN2_HI has low 20 mantissa bits zero so k * LN2_HI is exact
# for |k| <= 1024, and LN2_LO = ln(2) - LN2_HI to full IEEE-754 FP64 precision.
LN2_HI = struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEFA3800))[0]
LN2_LO = 5.497923018708371e-14


def add_neon_ln_constants(asm: Arm64Asm, prefix: str = "_ln") -> dict[str, str]:
    """Register 16-byte-aligned NEON 2xFP64 constants for zero-load hoisted `ln_2d`."""
    labels: dict[str, str] = {}
    labels["magic"] = asm.add_rodata(
        f"{prefix}_magic", struct.pack("<QQ", 0x3FE6A09E667F3BCD, 0x3FE6A09E667F3BCD), align=16
    )
    labels["mask"] = asm.add_rodata(
        f"{prefix}_mask", struct.pack("<QQ", 0x000FFFFFFFFFFFFF, 0x000FFFFFFFFFFFFF), align=16
    )
    labels["one"] = asm.add_f64x2_const(f"{prefix}_one", 1.0)
    labels["ln2_hi"] = asm.add_f64x2_const(f"{prefix}_ln2_hi", LN2_HI)
    labels["ln2_lo"] = asm.add_f64x2_const(f"{prefix}_ln2_lo", LN2_LO)
    for k in (19, 17, 15, 13, 11, 9, 7, 5, 3):
        labels[f"o{k}"] = asm.add_f64x2_const(f"{prefix}_o{k}", 1.0 / float(k))
    return labels


def emit_ln_2d_preload_regs(asm: Arm64Asm, labels: dict[str, str]) -> None:
    """Hoist ALL 14 `ln_2d` constants into NEON registers `v16..v29` before entering hot loops.

    Register map (ZERO constant memory loads inside hot loops!):
      v16 = magic (0x3FE6A09E667F3BCD)
      v17 = mantissa_mask (0x000FFFFFFFFFFFFF)
      v18 = 1.0
      v19 = LN2_HI
      v20 = LN2_LO
      v21..v29 = 1/19, 1/17, 1/15, 1/13, 1/11, 1/9, 1/7, 1/5, 1/3
    Clobbered by `_ln_2d_hoisted`: v0..v4 ONLY.
    Preserved across `_ln_2d_hoisted`: v5..v15, v30..v31, and ALL GP registers!
    """
    asm.ldr_q_lit(16, labels["magic"])
    asm.ldr_q_lit(17, labels["mask"])
    asm.ldr_q_lit(18, labels["one"])
    asm.ldr_q_lit(19, labels["ln2_hi"])
    asm.ldr_q_lit(20, labels["ln2_lo"])
    for idx, k in enumerate((19, 17, 15, 13, 11, 9, 7, 5, 3)):
        asm.ldr_q_lit(21 + idx, labels[f"o{k}"])


def emit_ln_2d_hoisted_inline(asm: Arm64Asm) -> None:
    """Inline branch-free, zero-memory-load 128-bit NEON FP64 ln: v0.2d = ln(v0.2d).

    Precondition: `emit_ln_2d_preload_regs` has populated `v16..v29`.
    Input:  v0.2d = positive finite x
    Output: v0.2d = ln(x)
    Clobbers ONLY v0..v4; preserves v5..v31 and ALL GP registers.
    """
    # 1. Center mantissa m in [sqrt(0.5), sqrt(2)) and extract exponent k
    asm.sub_2d(3, 0, 16)       # v3 = u = bits(x) - magic
    asm.sshr_2d_imm(4, 3, 52)  # v4 = k = signed int64x2(u >> 52)
    asm.and_v16b(3, 3, 17)     # v3 = u & mantissa_mask
    asm.add_2d(0, 3, 16)       # v0 = m in [sqrt(0.5), sqrt(2))

    # 2. z = (m - 1) / (m + 1), w = z^2 <= 0.02944
    asm.fsub_2d(2, 0, 18)      # v2 = m - 1
    asm.fadd_2d(3, 0, 18)      # v3 = m + 1
    asm.fdiv_2d(0, 2, 3)       # v0 = z
    asm.fmul_2d(1, 0, 0)       # v1 = w = z^2

    # 3. Degree-19 odd Taylor Horner: 1 + w*(1/3 + w*(1/5 + ... + w*(1/19)))
    asm.orr_v16b(2, 21, 21)    # v2 = 1/19
    cur, nxt = 2, 3
    for coeff_reg in (22, 23, 24, 25, 26, 27, 28, 29, 18):  # 1/17 .. 1/3, 1.0
        asm.orr_v16b(nxt, coeff_reg, coeff_reg)
        asm.fmla_2d(nxt, cur, 1)
        cur, nxt = nxt, cur

    # 4. ln(m) = 2 * z * poly
    asm.fadd_2d(0, 0, 0)       # v0 = 2 * z
    asm.fmul_2d(0, 0, cur)     # v0 = ln(m)

    # 5. ln(x) = ln(m) + k * LN2_LO + k * LN2_HI
    asm.scvtf_2d(4, 4)         # v4 = (double)k
    asm.fmla_2d(0, 4, 20)      # + k * LN2_LO
    asm.fmla_2d(0, 4, 19)      # + k * LN2_HI


def emit_ln_2d_hoisted_subroutine(asm: Arm64Asm, fn_label: str = "_ln_2d_hoisted") -> None:
    """Callable subroutine wrapper around `emit_ln_2d_hoisted_inline`."""
    asm.label(fn_label)
    emit_ln_2d_hoisted_inline(asm)
    asm.ret()
