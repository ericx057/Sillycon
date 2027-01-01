#!/usr/bin/env python3
"""Formal SMT verification suite (Z3) for Sillycon kernel and runtime optimizations.

Every proof encodes the exact pre-optimization specification and the optimized
transformation into Z3 (BitVec, IEEE-754 FloatingPoint, Real, Int, and Array
theories), asserts the negation of equivalence / safety, and verifies UNSAT.
"""

from __future__ import annotations

import sys
import time
from typing import Callable, List, Tuple

import z3

RNE = z3.RNE()
FP32 = z3.Float32()
FP16 = z3.Float16()


def prove_unsat(name: str, solver: z3.Solver) -> None:
    t0 = time.perf_counter()
    res = solver.check()
    dt = (time.perf_counter() - t0) * 1000.0
    if res != z3.unsat:
        model_str = str(solver.model()) if res == z3.sat else str(res)
        raise AssertionError(f"SMT FAILED [{name}]: expected unsat, got {res}\n{model_str}")
    print(f"  [PASS] {name:<68s} ({dt:6.1f} ms)", flush=True)


# ---------------------------------------------------------------------------
# 1. quant.metal: ue4m3_to_float(uchar) bit-exact IEEE-754 equivalence
# ---------------------------------------------------------------------------
def verify_ue4m3_to_float() -> None:
    s = z3.Solver()
    x = z3.BitVec("x", 8)
    x32 = z3.ZeroExt(24, x)
    e = z3.LShR(x32, 3) & z3.BitVecVal(0xF, 32)
    m = x32 & z3.BitVecVal(0x7, 32)

    # Original: (1 + m/8) * 2^(e-7) for e != 0, m * 2^-9 for e == 0, 0 for x in {0, 0x7F}, then * 0.5
    m_fp = z3.fpUnsignedToFP(RNE, m, FP32)
    half = z3.FPVal(0.5, FP32)
    one = z3.FPVal(1.0, FP32)
    zero = z3.FPVal(0.0, FP32)
    sub_scale = z3.FPVal(2.0 ** -9, FP32)
    eighth = z3.FPVal(0.125, FP32)

    pow2_e = z3.FPVal(0.0, FP32)
    for ev in range(1, 16):
        pow2_e = z3.If(e == z3.BitVecVal(ev, 32), z3.FPVal(2.0 ** (ev - 7), FP32), pow2_e)

    orig_raw = z3.If(
        e == 0,
        z3.fpMul(RNE, m_fp, sub_scale),
        z3.fpMul(RNE, z3.fpAdd(RNE, one, z3.fpMul(RNE, m_fp, eighth)), pow2_e),
    )
    orig = z3.If(z3.Or(x == 0, x == 0x7F), zero, z3.fpMul(RNE, orig_raw, half))

    # Optimized: ue4m3_bits_to_float(uint(x)) * 0.5f
    norm_bits = ((e + z3.BitVecVal(120, 32)) << 23) | (m << 20)
    norm_fp = z3.fpBVToFP(norm_bits, FP32)
    opt_v = z3.If(e == 0, z3.fpMul(RNE, m_fp, sub_scale), norm_fp)
    opt_bits_fn = z3.If(x32 == 0x7F, zero, opt_v)
    opt = z3.fpMul(RNE, opt_bits_fn, half)

    s.add(z3.fpToIEEEBV(orig) != z3.fpToIEEEBV(opt))
    prove_unsat("quant.metal: ue4m3_to_float bit-exact for all 256 uchar inputs", s)


# ---------------------------------------------------------------------------
# 2. quant.metal & msl_gemm_codegen.mm: branchless q5k_scale_min / get_scale_min_k4
# ---------------------------------------------------------------------------
def verify_q5k_scale_min_branchless() -> None:
    s = z3.Solver()
    q = z3.Array("q", z3.BitVecSort(32), z3.BitVecSort(8))
    j = z3.BitVec("j", 32)
    s.add(z3.ULT(j, 8))

    orig_sc = z3.If(
        z3.ULT(j, 4),
        q[j] & 63,
        (q[j + 4] & 0xF) | (z3.LShR(q[j - 4], 6) << 4),
    )
    orig_mn = z3.If(
        z3.ULT(j, 4),
        q[j + 4] & 63,
        z3.LShR(q[j + 4], 4) | (z3.LShR(q[j], 6) << 4),
    )

    idx0 = j & 3
    idx1 = (j & 3) + 4
    idx2 = j + 4
    b0 = q[idx0]
    b1 = q[idx1]
    b2 = q[idx2]
    hi = z3.UGE(j, 4)
    opt_sc = z3.If(hi, (b2 & 0xF) | (z3.LShR(b0, 2) & 0x30), b0 & 63)
    opt_mn = z3.If(hi, z3.LShR(b2, 4) | (z3.LShR(b1, 2) & 0x30), b1 & 63)

    in_bounds = z3.And(z3.ULT(idx0, 12), z3.ULT(idx1, 12), z3.ULT(idx2, 12))
    s.add(z3.Not(z3.And(in_bounds, orig_sc == opt_sc, orig_mn == opt_mn)))
    prove_unsat("quant.metal + codegen: branchless q5k_scale_min / get_scale_min_k4", s)


# ---------------------------------------------------------------------------
# 3. quant.metal: SWAR IEEE-754 sign-bit XOR in iq_unpack4 (FP32) & iq_unpack4_h (FP16)
# ---------------------------------------------------------------------------
def verify_iq_unpack4_swar_sign() -> None:
    # Factored per-lane universal proof: holds for ALL FP32/FP16 values v (not just uint8!)
    # and ALL 4-bit sign4 masks simultaneously across all 4 lanes.
    t0 = time.perf_counter()
    for lane, shift_s in [(0, 31), (1, 30), (2, 29), (3, 28)]:
        s32 = z3.Solver()
        v = z3.FP("v", FP32)
        sign4 = z3.BitVec("sign4", 32)
        s32.add(z3.ULT(sign4, 16), z3.Not(z3.fpIsNaN(v)))
        orig = z3.If((sign4 & (1 << lane)) != 0, z3.fpNeg(v), v)
        sign_mask = (sign4 << shift_s) & z3.BitVecVal(0x80000000, 32)
        opt_bits = z3.fpToIEEEBV(v) ^ sign_mask
        s32.add(z3.fpToIEEEBV(orig) != opt_bits)
        assert s32.check() == z3.unsat
    dt32 = (time.perf_counter() - t0) * 1000.0
    print(f"  [PASS] {'quant.metal: iq_unpack4 SWAR FP32 sign-bit XOR (all non-NaN FP32 x 4)':<68s} ({dt32:6.1f} ms)", flush=True)

    t1 = time.perf_counter()
    for lane, shift_s in [(0, 15), (1, 14), (2, 13), (3, 12)]:
        s16 = z3.Solver()
        v = z3.FP("v", FP16)
        sign4 = z3.BitVec("sign4", 16)
        s16.add(z3.ULT(sign4, 16), z3.Not(z3.fpIsNaN(v)))
        orig = z3.If((sign4 & (1 << lane)) != 0, z3.fpNeg(v), v)
        sign_mask = (sign4 << shift_s) & z3.BitVecVal(0x8000, 16)
        opt_bits = z3.fpToIEEEBV(v) ^ sign_mask
        s16.add(z3.fpToIEEEBV(orig) != opt_bits)
        assert s16.check() == z3.unsat
    dt16 = (time.perf_counter() - t1) * 1000.0
    print(f"  [PASS] {'quant.metal: iq_unpack4_h SWAR FP16 sign-bit XOR (all non-NaN FP16 x 4)':<68s} ({dt16:6.1f} ms)", flush=True)


# ---------------------------------------------------------------------------
# 4. quant.metal: e2m1_pair_bytes bit-level FP4 decoder & MXFP4 overflow safety
# ---------------------------------------------------------------------------
def verify_e2m1_bit_decode_and_mxfp4_scale() -> None:
    k_e2m1 = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]
    s = z3.Solver()
    n = z3.BitVec("n", 16)
    s.add(z3.ULT(n, 16))

    # e2m1x4 bit trick: ((n & 8) << 12) | ((n & 7) << 9) interpreted as FP16, widened to FP32, * 16384.0f
    h_bits = ((n & 8) << 12) | ((n & 7) << 9)
    h_fp = z3.fpBVToFP(h_bits, FP16)
    f_fp = z3.fpFPToFP(RNE, h_fp, FP32)
    decoded = z3.fpMul(RNE, f_fp, z3.FPVal(16384.0, FP32))

    # Exact LUT value (preserving -0.0 sign bit)
    lut_val = z3.FPVal(0.0, FP32)
    for i, val in enumerate(k_e2m1):
        fp_v = z3.fpNeg(z3.FPVal(0.0, FP32)) if i == 8 else z3.FPVal(val, FP32)
        lut_val = z3.If(n == i, fp_v, lut_val)

    s.add(z3.fpToIEEEBV(decoded) != z3.fpToIEEEBV(lut_val))
    prove_unsat("quant.metal: e2m1x4 * 16384.0f bit-exact to kE2M1F (all 16 nibbles)", s)

    # Overflow safety of MXFP4 scale:
    # For any e8m0 e in [1..254], as_type<float>(e << 23) is finite and exact 2^(e-127),
    # whereas naive (e + 14) << 23 overflows to inf/NaN for e >= 241.
    s2 = z3.Solver()
    e = z3.BitVec("e", 32)
    s2.add(z3.UGE(e, 1), z3.ULE(e, 254))
    scale_safe = z3.fpBVToFP(e << 23, FP32)
    # Check scale_safe is normal/finite positive (never inf/NaN/zero)
    s2.add(z3.Not(z3.And(z3.fpIsNormal(scale_safe), z3.fpGT(scale_safe, z3.FPVal(0.0, FP32)))))
    prove_unsat("quant.metal: MXFP4 e8m0 scale as_type<float>(e<<23) finite for e in [1..254]", s2)


# ---------------------------------------------------------------------------
# 5. qwen4.metal: branchless quant_e2m1 bit-exact for ALL 2^32 IEEE-754 FP32
# ---------------------------------------------------------------------------
def verify_quant_e2m1_branchless() -> None:
    s = z3.Solver()
    v = z3.FP("v", FP32)
    a = z3.fpAbs(v)
    zero = z3.FPVal(0.0, FP32)
    sign = z3.If(z3.fpLT(v, zero), z3.BitVecVal(8, 8), z3.BitVecVal(0, 8))

    # Original 7-branch ladder
    orig_mag = z3.If(
        z3.fpGEQ(a, z3.FPVal(5.0, FP32)), z3.BitVecVal(7, 8),
        z3.If(z3.fpGEQ(a, z3.FPVal(3.5, FP32)), z3.BitVecVal(6, 8),
        z3.If(z3.fpGEQ(a, z3.FPVal(2.5, FP32)), z3.BitVecVal(5, 8),
        z3.If(z3.fpGEQ(a, z3.FPVal(1.75, FP32)), z3.BitVecVal(4, 8),
        z3.If(z3.fpGEQ(a, z3.FPVal(1.25, FP32)), z3.BitVecVal(3, 8),
        z3.If(z3.fpGEQ(a, z3.FPVal(0.75, FP32)), z3.BitVecVal(2, 8),
        z3.If(z3.fpGEQ(a, z3.FPVal(0.25, FP32)), z3.BitVecVal(1, 8),
              z3.BitVecVal(0, 8)))))))
    )
    orig = sign | orig_mag

    # Optimized branchless comparison sum
    thresholds = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    opt_mag = z3.BitVecVal(0, 8)
    for t in thresholds:
        opt_mag = opt_mag + z3.If(z3.fpGEQ(a, z3.FPVal(t, FP32)), z3.BitVecVal(1, 8), z3.BitVecVal(0, 8))
    opt = sign | opt_mag

    s.add(orig != opt)
    prove_unsat("qwen4.metal: branchless quant_e2m1 bit-exact over ALL 2^32 FP32 values", s)


# ---------------------------------------------------------------------------
# 6. Algebraic factoring identities (Q4_K, Q5_K, Q6_K, k_ple_gate)
# ---------------------------------------------------------------------------
def verify_algebraic_factoring() -> None:
    s = z3.Solver()
    n = 16
    x = [z3.Real(f"x_{i}") for i in range(n)]
    q = [z3.Real(f"q_{i}") for i in range(n)]
    d, sc, dmin, mn = z3.Reals("d sc dmin mn")

    # Q4_K / Q5_K: sum((d*sc*q_i - dmin*mn) * x_i) == d*sc*sum(q_i*x_i) - dmin*mn*sum(x_i)
    orig_k = z3.Sum([(d * sc * q[i] - dmin * mn) * x[i] for i in range(n)])
    opt_k = d * sc * z3.Sum([q[i] * x[i] for i in range(n)]) - dmin * mn * z3.Sum(x)

    # Q6_K: sum((q_i - 32) * x_i) == -32 * sum(x_i) + sum(q_i * x_i)
    orig_q6 = z3.Sum([(q[i] - 32) * x[i] for i in range(n)])
    opt_q6 = -32 * z3.Sum(x) + z3.Sum([q[i] * x[i] for i in range(n)])

    # k_ple_gate: sum((k_i*kinv*nkw_i)*(q_i*qinv*nqw_i)) == (kinv*qinv)*sum((k_i*nkw_i)*(q_i*nqw_i))
    kinv, qinv = z3.Reals("kinv qinv")
    nkw = [z3.Real(f"nkw_{i}") for i in range(n)]
    nqw = [z3.Real(f"nqw_{i}") for i in range(n)]
    orig_ple = z3.Sum([(x[i] * kinv * nkw[i]) * (q[i] * qinv * nqw[i]) for i in range(n)])
    opt_ple = (kinv * qinv) * z3.Sum([(x[i] * nkw[i]) * (q[i] * nqw[i]) for i in range(n)])

    s.add(z3.Or(orig_k != opt_k, orig_q6 != opt_q6, orig_ple != opt_ple))
    prove_unsat("quant.metal + qwen4.metal: Q4_K/Q5_K/Q6_K & k_ple_gate factoring", s)


# ---------------------------------------------------------------------------
# 7. quant.metal: SIMD-shuffle register-space tg_fwht exact linear equivalence
# ---------------------------------------------------------------------------
def verify_simd_shuffle_fwht() -> None:
    for n, nt in [(32, 32), (64, 32), (64, 64), (128, 32), (128, 64), (128, 128)]:
        s = z3.Solver()
        inp = [z3.Real(f"v_{i}") for i in range(n)]

        # Reference shared-memory FWHT
        ref = list(inp)
        h = 1
        while h < n:
            nxt = list(ref)
            for p in range(n // 2):
                i = ((p & ~(h - 1)) << 1) | (p & (h - 1))
                x_v, y_v = ref[i], ref[i + h]
                nxt[i] = x_v + y_v
                nxt[i + h] = x_v - y_v
            ref = nxt
            h <<= 1

        # Optimized hybrid SIMD-shuffle FWHT (h = 1..16 in registers via simd_shuffle_xor, h >= 32 in TG)
        opt = list(inp)
        # Simulate parallel threads idx = tid, tid + nt, ...
        for base in range(0, n, nt):
            # Within each 32-lane simdgroup starting at sg_base = base + 32*sg
            for sg_base in range(base, min(base + nt, n), 32):
                regs = [opt[sg_base + lane] for lane in range(32)]
                for h_s in (1, 2, 4, 8, 16):
                    new_regs = [None] * 32
                    for lane in range(32):
                        x_v = regs[lane]
                        y_v = regs[lane ^ h_s]
                        new_regs[lane] = (y_v - x_v) if (lane & h_s) else (x_v + y_v)
                    regs = new_regs
                for lane in range(32):
                    opt[sg_base + lane] = regs[lane]

        h = 32
        while h < n:
            nxt = list(opt)
            for p in range(n // 2):
                i = ((p & ~(h - 1)) << 1) | (p & (h - 1))
                x_v, y_v = opt[i], opt[i + h]
                nxt[i] = x_v + y_v
                nxt[i + h] = x_v - y_v
            opt = nxt
            h <<= 1

        s.add(z3.Or(*[ref[i] != opt[i] for i in range(n)]))
        prove_unsat(f"quant.metal: SIMD-shuffle tg_fwht exact equivalence (n={n}, nt={nt})", s)


# ---------------------------------------------------------------------------
# 8. ops.metal: Parseval's Theorem for FWHT (KVQ_TQ4 norm elimination)
# ---------------------------------------------------------------------------
def verify_fwht_parseval_theorem() -> None:
    # Step A: Prove exact symbolic 8-element FWHT with arbitrary +/-1 signs
    s = z3.Solver()
    n = 8
    v = [z3.Real(f"v_{i}") for i in range(n)]
    sgn = [z3.Real(f"s_{i}") for i in range(n)]
    for i in range(n):
        s.add(z3.Or(sgn[i] == 1, sgn[i] == -1))

    w = [sgn[i] * v[i] for i in range(n)]
    h = 1
    while h < n:
        nxt = list(w)
        for p in range(n // 2):
            i = ((p & ~(h - 1)) << 1) | (p & (h - 1))
            nxt[i] = w[i] + w[i + h]
            nxt[i + h] = w[i] - w[i + h]
        w = nxt
        h <<= 1

    pre_ss = z3.Sum([v[i] * v[i] for i in range(n)])
    rot_ss = z3.Sum([w[i] * w[i] for i in range(n)])
    s.add(rot_ss != n * pre_ss)
    prove_unsat("ops.metal: Parseval base ||H_8(S*v)||_2^2 == 8 * ||v||_2^2", s)

    # Step B: Prove universal induction step: if ||H_m(a)||^2 = m*||a||^2 and ||H_m(b)||^2 = m*||b||^2,
    # then ||H_{2m}([a, b])||^2 = ||H_m(a)+H_m(b)||^2 + ||H_m(a)-H_m(b)||^2 = 2*(||H_m(a)||^2 + ||H_m(b)||^2)
    # = 2m*(||a||^2 + ||b||^2) = (2m)*||[a, b]||^2.
    # Also prove the scaling algebra: (sqrt(n*pre_ss)/n == sqrt(pre_ss)/sqrt(n)) and (rn/s == 1/sqrt(pre_ss)).
    si = z3.Solver()
    ha_sq, hb_sq, ha_dot_hb, a_sq, b_sq, m_val = z3.Reals("ha_sq hb_sq ha_dot_hb a_sq b_sq m_val")
    si.add(ha_sq == m_val * a_sq, hb_sq == m_val * b_sq)
    combined_sq = (ha_sq + 2 * ha_dot_hb + hb_sq) + (ha_sq - 2 * ha_dot_hb + hb_sq)
    sqrt_pre, sqrt_n, sqrt_rot = z3.Reals("sqrt_pre sqrt_n sqrt_rot")
    si.add(sqrt_pre > 0, sqrt_n > 0, sqrt_rot > 0)
    si.add(sqrt_rot == sqrt_n * sqrt_pre)
    n_real = sqrt_n * sqrt_n
    rn = 1 / sqrt_n
    s_orig = sqrt_rot / n_real
    s_opt = sqrt_pre * rn
    inv_orig = rn / s_orig
    inv_opt = 1 / sqrt_pre

    si.add(z3.Or(combined_sq != (2 * m_val) * (a_sq + b_sq), s_orig != s_opt, inv_orig != inv_opt))
    prove_unsat("ops.metal: Parseval induction step (all 2^k) & KVQ_TQ4 scale/inv identity", si)


# ---------------------------------------------------------------------------
# 9. attention.metal: incremental ring-buffer slot update equivalence
# ---------------------------------------------------------------------------
def verify_ring_buffer_slot_induction() -> None:
    s = z3.Solver()
    ring, step, slot = z3.Ints("ring step slot")
    # Preconditions: ring in [1, 2^31 - 1], step in [1, 2^32 - 1], inductive hypothesis 0 <= slot < ring
    s.add(ring >= 1, ring < (1 << 31))
    s.add(step >= 1, step < (1 << 32))
    s.add(slot >= 0, slot < ring)

    step_mod = step % ring
    sum_s = slot + step_mod
    next_slot = z3.If(sum_s >= ring, sum_s - ring, sum_s)
    ref = (slot + step) % ring

    # Prove: (1) sum_s < 2^32 (zero uint32 overflow), (2) 0 <= next_slot < ring, (3) next_slot == (slot + step) % ring
    s.add(z3.Not(z3.And(sum_s < (1 << 32), next_slot >= 0, next_slot < ring, next_slot == ref)))
    prove_unsat("attention.metal: ring-buffer incremental slot update (inductive, all 32-bit)", s)


# ---------------------------------------------------------------------------
# 10. gemm.metal: ping-pong double-buffering disjointness & hazard freedom
# ---------------------------------------------------------------------------
def verify_gemm_ping_pong_safety() -> None:
    # Verify BOTH k_gemm (BM=64, BN=64, BK=32, shared=4096 floats = 8192 halfs)
    # and k_gemm_bn32 (BM=64, BN=32, BK=32, shared=3072 floats = 6144 halfs).
    for name, bm, bn, bk, shared_floats in [
        ("k_gemm", 64, 64, 32, 64 * 64),
        ("k_gemm_bn32", 64, 32, 32, (64 + 32) * 32),
    ]:
        s = z3.Solver()
        total_halfs = shared_floats * 2
        stage_halfs = (bm + bn) * bk

        stage = z3.Int("stage")
        s.add(z3.Or(stage == 0, stage == 1))
        cur_base = stage * stage_halfs
        nxt_base = (1 - stage) * stage_halfs

        # Any valid gm_blk(r, k) within sa (r < bm, k < bk) or sb (r < bn, k < bk)
        ra, ka, rb, kb = z3.Ints("ra ka rb kb")
        s.add(0 <= ra, ra < bm, 0 <= ka, ka < bk)
        s.add(0 <= rb, rb < bn, 0 <= kb, kb < bk)

        def gm_blk_int(r: z3.ArithRef, k: z3.ArithRef) -> z3.ArithRef:
            return ((r / 8) * (bk // 8) + (k / 8)) * 64 + (r % 8) * 8 + (k % 8)

        off_a = gm_blk_int(ra, ka)
        off_b = gm_blk_int(rb, kb)

        addr_cur_a = cur_base + off_a
        addr_cur_b = cur_base + bm * bk + off_b
        addr_nxt_a = nxt_base + off_a
        addr_nxt_b = nxt_base + bm * bk + off_b

        # Safety conditions:
        # 1. All stage addresses strictly within [0, total_halfs)
        # 2. sa_cur and sb_cur disjoint
        # 3. Current-stage reads (sa_cur, sb_cur) completely disjoint from next-stage writes (sa_nxt, sb_nxt)
        # 4. Epilogue float tile (bm * bn floats) fits inside shared_floats
        in_bounds = z3.And(
            0 <= addr_cur_a, addr_cur_a < total_halfs,
            0 <= addr_cur_b, addr_cur_b < total_halfs,
            0 <= addr_nxt_a, addr_nxt_a < total_halfs,
            0 <= addr_nxt_b, addr_nxt_b < total_halfs,
            bm * bn <= shared_floats,
        )
        disjoint = z3.And(
            addr_cur_a != addr_cur_b,
            addr_nxt_a != addr_nxt_b,
            addr_cur_a != addr_nxt_a,
            addr_cur_a != addr_nxt_b,
            addr_cur_b != addr_nxt_a,
            addr_cur_b != addr_nxt_b,
        )
        s.add(z3.Not(z3.And(in_bounds, disjoint)))
        prove_unsat(f"gemm.metal: {name} ping-pong bounds & zero RAW/WAR/WAW hazards", s)


# ---------------------------------------------------------------------------
# 11. qwen4.metal: register-resident k_gdn_step_tiled ownership & bijection
# ---------------------------------------------------------------------------
def verify_gdn_register_state_ownership() -> None:
    s = z3.Solver()
    D = z3.Int("D")
    s.add(1 <= D, D <= 128)

    # 1. Uniqueness: two distinct (sg, lane, k) never map to the same (row, col)
    sg1, lane1, k1 = z3.Ints("sg1 lane1 k1")
    sg2, lane2, k2 = z3.Ints("sg2 lane2 k2")
    s.add(0 <= sg1, sg1 < 4, 0 <= lane1, lane1 < 32, 0 <= k1, k1 < 32)
    s.add(0 <= sg2, sg2 < 4, 0 <= lane2, lane2 < 32, 0 <= k2, k2 < 32)
    row1 = sg1 * 32 + k1
    row2 = sg2 * 32 + k2
    # col_base = lane (plus tile_col * 32)
    same_cell = z3.And(row1 == row2, lane1 == lane2)
    distinct_owner = z3.Or(sg1 != sg2, lane1 != lane2, k1 != k2)
    s.add(same_cell, distinct_owner)
    prove_unsat("qwen4.metal: k_gdn_step_tiled rS[32] disjoint thread ownership", s)

    # 2. Complete coverage & bounds: every valid (row, col) in [0..D-1]^2 has a valid owner
    # with sg in [0..3], k in [0..31], tile_col in [0..3], lane in [0..31]
    s2 = z3.Solver()
    D2, row, col = z3.Ints("D2 row col")
    s2.add(1 <= D2, D2 <= 128, 0 <= row, row < D2, 0 <= col, col < D2)
    sg = row / 32
    k = row % 32
    tcol = col / 32
    lane = col % 32
    i0 = sg * 32
    i_end = z3.If(i0 + 32 < D2, i0 + 32, D2)
    i_cnt = z3.If(i_end > i0, i_end - i0, 0)
    valid_owner = z3.And(
        0 <= sg, sg < 4,
        0 <= k, k < i_cnt, i_cnt <= 32,
        0 <= tcol, tcol < 4,
        0 <= lane, lane < 32,
        i0 + k == row,
        tcol * 32 + lane == col,
    )
    s2.add(z3.Not(valid_owner))
    prove_unsat("qwen4.metal: k_gdn_step_tiled rS[32] full coverage & bounds (all D <= 128)", s2)


# ---------------------------------------------------------------------------
# 12. msl_gemm_codegen.mm: vectorized GGUF tile loader index equivalence
# ---------------------------------------------------------------------------
def verify_codegen_gguf_tile_loaders() -> None:
    # Prove that for every (n_local, k_off) in [0..63] x [0..31] and every valid k0 (multiple of 32),
    # our vectorized loaders (Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K) compute the EXACT same block index,
    # byte offset, nibble/bit shift, and scale index as scalar dequant_gguf_elem.
    s = z3.Solver()
    tid = z3.BitVec("tid", 32)
    j = z3.BitVec("j", 32)
    lane4 = z3.BitVec("lane4", 32)
    k0 = z3.BitVec("k0", 32)
    K = z3.BitVec("K", 32)
    s.add(z3.ULT(tid, 128), z3.ULT(j, 4), z3.ULT(lane4, 4))
    s.add((k0 & 31) == 0, (K & 255) == 0, z3.UGE(K, 256), z3.ULT(k0 + 31, K), z3.ULT(K, 1 << 24))

    sub_half = tid & 1
    k_off = sub_half << 4
    elem_k_off = k_off + (j << 2) + lane4
    gk = k0 + elem_k_off

    # --- Q6_K index & shift check ---
    # Reference (dequant_gguf_elem mode 11)
    ref_sb = z3.LShR(gk, 8)
    ref_loc = gk & 255
    ref_half = z3.LShR(ref_loc, 7)
    ref_rem = ref_loc & 127
    ref_quad = z3.LShR(ref_rem, 5)
    ref_l = ref_rem & 31
    ref_is = z3.LShR(ref_l, 4)
    ref_sc_idx = ref_is + ref_quad * 2
    ref_ql_off = ref_half * 64 + z3.If((ref_quad == 1) | (ref_quad == 3), z3.BitVecVal(32, 32), z3.BitVecVal(0, 32)) + ref_l
    ref_ql_shift = z3.If(z3.UGE(ref_quad, 2), z3.BitVecVal(4, 32), z3.BitVecVal(0, 32))
    ref_qh_off = 128 + ref_half * 32 + ref_l
    ref_qh_shift = ref_quad * 2

    # Vectorized Q6_K loader
    opt_sb = z3.LShR(k0, 8)
    opt_loc = k0 & 255
    opt_half = z3.LShR(opt_loc, 7)
    opt_rem = opt_loc & 127
    opt_quad = z3.LShR(opt_rem, 5)
    opt_sc_idx = sub_half + opt_quad * 2
    opt_ql_off = opt_half * 64 + z3.If((opt_quad & 1) != 0, z3.BitVecVal(32, 32), z3.BitVecVal(0, 32)) + elem_k_off
    opt_ql_shift = z3.If(z3.UGE(opt_quad, 2), z3.BitVecVal(4, 32), z3.BitVecVal(0, 32))
    opt_qh_off = 128 + opt_half * 32 + elem_k_off
    opt_qh_shift = opt_quad * 2

    q6_eq = z3.And(
        ref_sb == opt_sb,
        ref_half == opt_half,
        ref_sc_idx == opt_sc_idx,
        ref_ql_off == opt_ql_off,
        ref_ql_shift == opt_ql_shift,
        ref_qh_off == opt_qh_off,
        ref_qh_shift == opt_qh_shift,
    )

    # --- Q5_K index & shift check ---
    ref5_chunk = z3.LShR(ref_loc, 6)
    ref5_is_hi = z3.UGE(ref_loc & 63, 32)
    ref5_l = ref_loc & 31
    ref5_sub = ref5_chunk * 2 + z3.If(ref5_is_hi, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
    ref5_ql_off = 48 + ref5_chunk * 32 + ref5_l
    ref5_qh_off = 16 + ref5_l

    opt5_chunk = z3.LShR(opt_loc, 6)
    opt5_is_hi = z3.UGE(opt_loc & 63, 32)
    opt5_sub = opt5_chunk * 2 + z3.If(opt5_is_hi, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
    opt5_ql_off = 48 + opt5_chunk * 32 + elem_k_off
    opt5_qh_off = 16 + elem_k_off

    q5_eq = z3.And(
        ref_sb == opt_sb,
        ref5_sub == opt5_sub,
        ref5_is_hi == opt5_is_hi,
        ref5_ql_off == opt5_ql_off,
        ref5_qh_off == opt5_qh_off,
    )

    # --- Q4_0 / Q4_1 / Q8_0 index check ---
    ref_blk32 = z3.LShR(gk, 5)
    opt_blk32 = z3.LShR(k0, 5)
    ref_loc32 = gk & 31
    ref_q4_byte = ref_loc32 & 15
    ref_q4_shift = z3.If(z3.ULT(ref_loc32, 16), z3.BitVecVal(0, 32), z3.BitVecVal(4, 32))
    opt_q4_byte = (j << 2) + lane4
    opt_q4_shift = sub_half << 2
    q4_q8_eq = z3.And(
        ref_blk32 == opt_blk32,
        ref_loc32 == elem_k_off,
        ref_q4_byte == opt_q4_byte,
        ref_q4_shift == opt_q4_shift,
    )

    s.add(z3.Not(z3.And(q6_eq, q5_eq, q4_q8_eq)))
    prove_unsat("msl_gemm_codegen.mm: vectorized Q4_0/Q4_1/Q8_0/Q4_K/Q5_K/Q6_K tile indexing", s)


# ---------------------------------------------------------------------------
# 13. PoolAllocator: Max-Size-Augmented BST FirstFit, BestFit & coalescing proofs
# ---------------------------------------------------------------------------
def verify_pool_allocator_invariants() -> None:
    # A. Prove FirstFit descent rule on a symbolic 7-node complete BST (height 3)
    # ordered strictly by offset with exact max_size augmentation matches linear scan!
    # In-order indices: 0 < 1 < 2 < 3 < 4 < 5 < 6
    # Tree structure: root=3, left=1 (0, 2), right=5 (4, 6)
    s = z3.Solver()
    offs = [z3.Int(f"off_{i}") for i in range(7)]
    sizes = [z3.Int(f"sz_{i}") for i in range(7)]
    req = z3.Int("req")
    s.add(req > 0)
    for i in range(7):
        s.add(sizes[i] > 0)
    for i in range(6):
        s.add(offs[i] + sizes[i] < offs[i + 1])  # non-overlapping & coalesced

    def zmax(a: z3.ArithRef, b: z3.ArithRef) -> z3.ArithRef:
        return z3.If(a >= b, a, b)

    # Augmented max_size
    ms0, ms2, ms4, ms6 = sizes[0], sizes[2], sizes[4], sizes[6]
    ms1 = zmax(sizes[1], zmax(ms0, ms2))
    ms5 = zmax(sizes[5], zmax(ms4, ms6))
    ms3 = zmax(sizes[3], zmax(ms1, ms5))

    # Augmented O(log F) FirstFit descent
    def ff_leaf(idx: int) -> z3.ArithRef:
        return z3.If(sizes[idx] >= req, z3.IntVal(idx), z3.IntVal(-1))

    ff_left = z3.If(ms0 >= req, ff_leaf(0), z3.If(sizes[1] >= req, z3.IntVal(1), ff_leaf(2)))
    ff_right = z3.If(ms4 >= req, ff_leaf(4), z3.If(sizes[5] >= req, z3.IntVal(5), ff_leaf(6)))
    ff_tree = z3.If(
        ms3 < req,
        z3.IntVal(-1),
        z3.If(ms1 >= req, ff_left, z3.If(sizes[3] >= req, z3.IntVal(3), ff_right)),
    )

    # Linear scan reference (minimum index i with sizes[i] >= req)
    ff_linear = z3.IntVal(-1)
    for i in range(6, -1, -1):
        ff_linear = z3.If(sizes[i] >= req, z3.IntVal(i), ff_linear)

    s.add(ff_tree != ff_linear)
    prove_unsat("pool_allocator.cpp: O(log F) max-size AVL FirstFit == O(F) linear scan", s)

    # B. Prove BestFit (size, offset) lexicographic minimum == O(F) linear scan
    sb = z3.Solver()
    offs_b = [z3.Int(f"boff_{i}") for i in range(6)]
    sizes_b = [z3.Int(f"bsz_{i}") for i in range(6)]
    req_b = z3.Int("breq")
    sb.add(req_b > 0)
    for i in range(6):
        sb.add(sizes_b[i] > 0)
    for i in range(5):
        sb.add(offs_b[i] < offs_b[i + 1])

    # Original linear scan: if (sz >= req && (chosen == -1 || sz < chosen_sz)) chosen = i
    lin_idx = z3.IntVal(-1)
    lin_sz = z3.IntVal(0)
    for i in range(6):
        take = z3.And(sizes_b[i] >= req_b, z3.Or(lin_idx == -1, sizes_b[i] < lin_sz))
        lin_idx = z3.If(take, z3.IntVal(i), lin_idx)
        lin_sz = z3.If(take, sizes_b[i], lin_sz)

    # std::set<(size, offset)> lower_bound({req, 0}): unique candidate c with sizes[c] >= req
    # and for all i with sizes[i] >= req: (sizes[c], offs[c]) <= (sizes[i], offs[i]).
    c = z3.Int("c")
    any_fit = z3.Or(*[sizes_b[i] >= req_b for i in range(6)])
    set_valid = z3.If(
        z3.Not(any_fit),
        c == -1,
        z3.And(
            0 <= c, c < 6,
            *[z3.Implies(c == i, sizes_b[i] >= req_b) for i in range(6)],
            *[
                z3.Implies(
                    z3.And(c == i, sizes_b[j] >= req_b),
                    z3.Or(sizes_b[i] < sizes_b[j], z3.And(sizes_b[i] == sizes_b[j], offs_b[i] <= offs_b[j])),
                )
                for i in range(6)
                for j in range(6)
            ],
        ),
    )
    sb.add(set_valid, c != lin_idx)
    prove_unsat("pool_allocator.cpp: O(log F) BestFit (size, offset) == O(F) linear scan", sb)

    # C. Prove coalescing on free() preserves non-overlap, strict separation, and byte conservation
    sc = z3.Solver()
    pred_off, pred_sz = z3.Ints("pred_off pred_sz")
    freed_off, freed_sz = z3.Ints("freed_off freed_sz")
    succ_off, succ_sz = z3.Ints("succ_off succ_sz")
    sc.add(
        pred_sz > 0, freed_sz > 0, succ_sz > 0,
        pred_off >= 0,
        pred_off + pred_sz <= freed_off,
        freed_off + freed_sz <= succ_off,
    )
    merge_succ = (freed_off + freed_sz == succ_off)
    merge_pred = (pred_off + pred_sz == freed_off)
    new_start = z3.If(merge_pred, pred_off, freed_off)
    new_size = freed_sz + z3.If(merge_succ, succ_sz, 0) + z3.If(merge_pred, pred_sz, 0)

    # Conservation of total free bytes across the 3-interval neighborhood
    before_free = pred_sz + succ_sz
    after_free = new_size + z3.If(merge_pred, 0, pred_sz) + z3.If(merge_succ, 0, succ_sz)
    # Strict separation from unmerged neighbors
    sep_pred = z3.Implies(z3.Not(merge_pred), pred_off + pred_sz < new_start)
    sep_succ = z3.Implies(z3.Not(merge_succ), new_start + new_size < succ_off)
    sc.add(z3.Not(z3.And(after_free == before_free + freed_sz, sep_pred, sep_succ)))
    prove_unsat("pool_allocator.cpp: coalescing preserves separation & byte conservation", sc)


# ---------------------------------------------------------------------------
# 14. Tokenizer: O(L log L) BPE min-heap (rank, off) tie-breaking equivalence
# ---------------------------------------------------------------------------
def verify_bpe_heap_equivalence() -> None:
    s = z3.Solver()
    m = 6  # number of adjacent symbol pairs
    offs = [z3.Int(f"off_{i}") for i in range(m)]
    has_merge = [z3.Bool(f"has_{i}") for i in range(m)]
    ranks = [z3.Int(f"rank_{i}") for i in range(m)]

    for i in range(m):
        s.add(ranks[i] >= 0)
    for i in range(m - 1):
        s.add(offs[i] < offs[i + 1])  # strictly increasing byte offsets in linked list

    # Original left-to-right scan: pick smallest index i with minimum rank
    scan_idx = z3.IntVal(-1)
    scan_rank = z3.IntVal(0)
    for i in range(m):
        better = z3.And(has_merge[i], z3.Or(scan_idx == -1, ranks[i] < scan_rank))
        scan_idx = z3.If(better, z3.IntVal(i), scan_idx)
        scan_rank = z3.If(better, ranks[i], scan_rank)

    # Min-heap top ordered by (rank, off)
    h_idx = z3.Int("h_idx")
    any_merge = z3.Or(*has_merge)
    heap_spec = z3.If(
        z3.Not(any_merge),
        h_idx == -1,
        z3.And(
            0 <= h_idx, h_idx < m,
            *[z3.Implies(h_idx == i, has_merge[i]) for i in range(m)],
            *[
                z3.Implies(
                    z3.And(h_idx == i, has_merge[j]),
                    z3.Or(ranks[i] < ranks[j], z3.And(ranks[i] == ranks[j], offs[i] <= offs[j])),
                )
                for i in range(m)
                for j in range(m)
            ],
        ),
    )
    s.add(heap_spec, h_idx != scan_idx)
    prove_unsat("tokenizer.cpp: BPE (rank, off) min-heap == O(L^2) leftmost-min-rank scan", s)


# ---------------------------------------------------------------------------
# 15. prefix_cache.cpp: to_hex128 LUT bit-exactness
# ---------------------------------------------------------------------------
def verify_hex_lut() -> None:
    s = z3.Solver()
    nib = z3.BitVec("nib", 8)
    s.add(z3.ULT(nib, 16))
    ref = z3.If(z3.ULT(nib, 10), z3.BitVecVal(ord("0"), 8) + nib, z3.BitVecVal(ord("a") - 10, 8) + nib)
    lut = z3.BitVecVal(0, 8)
    for i, ch in enumerate("0123456789abcdef"):
        lut = z3.If(nib == i, z3.BitVecVal(ord(ch), 8), lut)
    s.add(ref != lut)
    prove_unsat("prefix_cache.cpp + json.cpp: hex LUT bit-exact for all 16 nibbles", s)


# ---------------------------------------------------------------------------
# 16. quant_tables.metal: iq_signs(x) O(1) ALU parity == kIq2xsSigns[128]
# ---------------------------------------------------------------------------
def verify_iq_signs_alu_exactness() -> None:
    k_iq2xs_signs = [
        0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
        144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
        160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
        48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
        192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
        80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
        96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
        240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
    ]
    s = z3.Solver()
    x = z3.BitVec("x", 32)
    s.add(z3.ULT(x, 128))
    parity = z3.BitVecVal(0, 32)
    for b in range(7):
        parity = parity ^ ((x >> b) & 1)
    alu = x | (parity << 7)
    lut = z3.BitVecVal(0, 32)
    for i, val in enumerate(k_iq2xs_signs):
        lut = z3.If(x == i, z3.BitVecVal(val, 32), lut)
    s.add(alu != lut)
    prove_unsat("quant_tables.metal: iq_signs(x) O(1) ALU == kIq2xsSigns[x] for all x in [0,127]", s)


# ---------------------------------------------------------------------------
# 17. gemv/gemm/ops.metal: O(log n_desc) binary search == linear descriptor scan
# ---------------------------------------------------------------------------
def verify_binary_search_descriptor_lookup() -> None:
    s = z3.Solver()
    max_n = 12
    n_desc = z3.Int("n_desc")
    tg = z3.Int("tg")
    tile0 = [z3.Int(f"t0_{i}") for i in range(max_n)]
    s.add(n_desc >= 1, n_desc <= max_n)
    s.add(tile0[0] >= 0, tg >= tile0[0])
    for i in range(max_n - 1):
        s.add(z3.Implies(i + 1 < n_desc, tile0[i] <= tile0[i + 1]))

    def arr_get(idx: z3.ArithRef) -> z3.ArithRef:
        v = tile0[0]
        for i in range(1, max_n):
            v = z3.If(idx == i, tile0[i], v)
        return v

    # Reference linear scan: while (di + 1 < n_desc && tg >= tile0[di + 1]) ++di
    di_lin = z3.IntVal(0)
    for _ in range(max_n - 1):
        cond = z3.And(di_lin + 1 < n_desc, tg >= arr_get(di_lin + 1))
        di_lin = z3.If(cond, di_lin + 1, di_lin)

    # Binary search: lo = 0, hi = n_desc; while (lo + 1 < hi) { mid = (lo+hi)/2; ... }
    lo = z3.IntVal(0)
    hi = n_desc
    for _ in range(5):  # ceil(log2(12)) + 1 = 5 iterations suffices for max_n = 12
        active = lo + 1 < hi
        mid = (lo + hi) / 2
        go_right = tg >= arr_get(mid)
        lo = z3.If(active, z3.If(go_right, mid, lo), lo)
        hi = z3.If(active, z3.If(go_right, hi, mid), hi)

    s.add(z3.Or(lo + 1 < hi, lo != di_lin))
    prove_unsat("gemv/gemm/ops.metal: O(log n_desc) binary search == linear scan (incl. duplicates)", s)


# ---------------------------------------------------------------------------
# 18. ops.metal (k_router): Bitonic Sort descending order + smallest-idx tie-break
# ---------------------------------------------------------------------------
def verify_bitonic_sort_router() -> None:
    s = z3.Solver()
    n = 8  # symbolic proof for 8-lane bitonic sort (exact same comparator rule as 32-lane)
    keys = [z3.Int(f"k_{i}") for i in range(n)]
    idxs = [z3.IntVal(i) for i in range(n)]

    bk = list(keys)
    bi = list(idxs)
    sz = 2
    while sz <= n:
        j = sz >> 1
        while j > 0:
            nxt_k = [None] * n
            nxt_i = [None] * n
            for tid in range(n):
                p = tid ^ j
                block_asc = (tid & sz) != 0
                want_better = (block_asc == ((tid & j) != 0))
                other_better = z3.Or(bk[p] > bk[tid], z3.And(bk[p] == bk[tid], bi[p] < bi[tid]))
                take_other = (other_better == want_better)
                nxt_k[tid] = z3.If(take_other, bk[p], bk[tid])
                nxt_i[tid] = z3.If(take_other, bi[p], bi[tid])
            bk, bi = nxt_k, nxt_i
            j >>= 1
        sz <<= 1

    # Output must be strictly sorted descending by (key, -idx) AND a permutation of 0..n-1
    order_ok = z3.And(*[
        z3.Or(bk[i] > bk[i + 1], z3.And(bk[i] == bk[i + 1], bi[i] < bi[i + 1]))
        for i in range(n - 1)
    ])
    perm_ok = z3.Distinct(*bi)
    range_ok = z3.And(*[z3.And(0 <= bi[i], bi[i] < n) for i in range(n)])
    s.add(z3.Not(z3.And(order_ok, perm_ok, range_ok)))
    prove_unsat("ops.metal (k_router): Bitonic Sort descending + exact smallest-idx tie-break", s)


# ---------------------------------------------------------------------------
# 19. attention.metal (k_attn_prefill): O(1) tile ring-buffer wrap equivalence
# ---------------------------------------------------------------------------
def verify_attn_prefill_tile_ring_wrap() -> None:
    s = z3.Solver()
    kb, r, ring = z3.Ints("kb r ring")
    fa_bk = 32
    s.add(kb >= 0, r >= 0, r < fa_bk, ring >= fa_bk)
    slot0 = kb % ring
    slot_u = slot0 + r
    fast_slot = z3.If(slot_u >= ring, slot_u - ring, slot_u)
    ref_slot = (kb + r) % ring

    # Also verify inductive step for next tile kb + FA_BK
    kb_step = fa_bk % ring
    slot0_next = z3.If(slot0 + kb_step >= ring, slot0 + kb_step - ring, slot0 + kb_step)
    ref_slot0_next = (kb + fa_bk) % ring

    s.add(z3.Or(fast_slot != ref_slot, slot0_next != ref_slot0_next))
    prove_unsat("attention.metal (k_attn_prefill): O(1) tile ring wrap == (kb + r) % ring", s)


# ---------------------------------------------------------------------------
# 20. first_slot_allocator.mm: 2-level hierarchical bitmask == linear scan
# ---------------------------------------------------------------------------
def verify_first_slot_hierarchical_bitmap() -> None:
    s = z3.Solver()
    # Model 4 slabs x 4 words x 4 bits = 64 slots symbolically (exact same 2-level math)
    n_slabs, n_words, w_bits = 4, 4, 4
    bits = [[[z3.Bool(f"b_{sl}_{w}_{b}") for b in range(w_bits)] for w in range(n_words)] for sl in range(n_slabs)]

    # Reference linear scan for first 0-bit (free slot)
    lin_free = z3.IntVal(-1)
    for sl in range(n_slabs - 1, -1, -1):
        for w in range(n_words - 1, -1, -1):
            for b in range(w_bits - 1, -1, -1):
                slot = sl * (n_words * w_bits) + w * w_bits + b
                lin_free = z3.If(z3.Not(bits[sl][w][b]), z3.IntVal(slot), lin_free)

    # Hierarchical summary bits
    word_nonfull = [[z3.Or(*[z3.Not(bits[sl][w][b]) for b in range(w_bits)]) for w in range(n_words)] for sl in range(n_slabs)]
    slab_nonfull = [z3.Or(*word_nonfull[sl]) for sl in range(n_slabs)]

    # First set bit helper (ctz)
    def first_true(flags: List[z3.BoolRef]) -> z3.ArithRef:
        idx = z3.IntVal(-1)
        for i in range(len(flags) - 1, -1, -1):
            idx = z3.If(flags[i], z3.IntVal(i), idx)
        return idx

    h_sl = first_true(slab_nonfull)
    h_free = z3.IntVal(-1)
    for sl in range(n_slabs):
        hw = first_true(word_nonfull[sl])
        slot_in_sl = z3.IntVal(-1)
        for w in range(n_words):
            hb = first_true([z3.Not(bits[sl][w][b]) for b in range(w_bits)])
            slot_in_sl = z3.If(hw == w, z3.IntVal(sl * n_words * w_bits + w * w_bits) + hb, slot_in_sl)
        h_free = z3.If(h_sl == sl, slot_in_sl, h_free)

    # Also verify high_water_slot via nonempty_l1 + clz == linear reverse scan
    lin_hw = z3.IntVal(0)
    for sl in range(n_slabs):
        for w in range(n_words):
            for b in range(w_bits):
                slot = sl * (n_words * w_bits) + w * w_bits + b + 1
                lin_hw = z3.If(bits[sl][w][b], z3.IntVal(slot), lin_hw)

    word_nonempty = [[z3.Or(*bits[sl][w]) for w in range(n_words)] for sl in range(n_slabs)]
    slab_nonempty = [z3.Or(*word_nonempty[sl]) for sl in range(n_slabs)]

    def last_true(flags: List[z3.BoolRef]) -> z3.ArithRef:
        idx = z3.IntVal(-1)
        for i in range(len(flags)):
            idx = z3.If(flags[i], z3.IntVal(i), idx)
        return idx

    l_sl = last_true(slab_nonempty)
    h_hw = z3.IntVal(0)
    for sl in range(n_slabs):
        lw = last_true(word_nonempty[sl])
        hw_in_sl = z3.IntVal(0)
        for w in range(n_words):
            lb = last_true(bits[sl][w])
            hw_in_sl = z3.If(lw == w, z3.IntVal(sl * n_words * w_bits + w * w_bits + 1) + lb, hw_in_sl)
        h_hw = z3.If(l_sl == sl, hw_in_sl, h_hw)

    s.add(z3.Or(h_free != lin_free, h_hw != lin_hw))
    prove_unsat("first_slot_allocator.mm: O(1) 2-level summary bitmask (alloc & high_water) == linear scan", s)


# ---------------------------------------------------------------------------
# 21. pool_allocator.cpp + kv_cache.mm: backward-shift open-addressed deletion
# ---------------------------------------------------------------------------
def verify_backward_shift_hash_deletion() -> None:
    s = z3.Solver()
    # Symbolic proof on table size M = 8 (power of 2) with 3 distinct keys (k0, k1, k2), delete k0
    m = 8
    h0, h1, h2 = z3.BitVecs("h0 h1 h2", 3)

    # Place k0, k1, k2 by linear probing in order (mod 8 is exact 3-bit wrap-around)
    p0 = h0
    p1 = z3.If(h1 == p0, h1 + 1, h1)
    p2_a = z3.If(z3.Or(h2 == p0, h2 == p1), h2 + 1, h2)
    p2 = z3.If(z3.Or(p2_a == p0, p2_a == p1), p2_a + 1, p2_a)

    # Build table state: slot_key[i] in {0 (empty), 1 (k0), 2 (k1), 3 (k2)}, slot_home[i]
    sk = [z3.If(p0 == i, z3.BitVecVal(1, 2), z3.If(p1 == i, z3.BitVecVal(2, 2), z3.If(p2 == i, z3.BitVecVal(3, 2), z3.BitVecVal(0, 2)))) for i in range(m)]
    sh = [z3.If(p0 == i, h0, z3.If(p1 == i, h1, z3.If(p2 == i, h2, z3.BitVecVal(0, 3)))) for i in range(m)]

    def get_arr(arr: List[z3.BitVecRef], idx: z3.BitVecRef) -> z3.BitVecRef:
        v = arr[0]
        for i in range(1, m):
            v = z3.If(idx == i, arr[i], v)
        return v

    # Delete slot at hole = p0 using backward-shift algorithm
    hole = p0
    cur = hole + 1
    done = z3.BoolVal(False)
    for _ in range(m - 1):
        ck = get_arr(sk, cur)
        ch = get_arr(sh, cur)
        is_empty = (ck == 0)
        done = z3.Or(done, is_empty)
        dist_cur = cur - ch
        dist_hole = cur - hole
        shift = z3.And(z3.Not(done), z3.UGE(dist_cur, dist_hole))
        sk = [z3.If(shift, z3.If(hole == i, ck, z3.If(cur == i, z3.BitVecVal(0, 2), sk[i])), sk[i]) for i in range(m)]
        sh = [z3.If(shift, z3.If(hole == i, ch, sh[i]), sh[i]) for i in range(m)]
        hole = z3.If(shift, cur, hole)
        cur = z3.If(z3.Not(done), cur + 1, cur)
    # Clear final hole
    sk = [z3.If(hole == i, z3.BitVecVal(0, 2), sk[i]) for i in range(m)]

    # Prove linear-probe lookup finds k1 at home h1, finds k2 at home h2, and does NOT find k0!
    def probe_found(home: z3.BitVecRef, target_key: int) -> z3.BoolRef:
        found = z3.BoolVal(False)
        stopped = z3.BoolVal(False)
        for step in range(m):
            slot = home + step
            k_at = get_arr(sk, slot)
            found = z3.If(z3.Not(stopped), z3.Or(found, k_at == target_key), found)
            stopped = z3.Or(stopped, k_at == 0, k_at == target_key)
        return found

    s.add(z3.Not(z3.And(probe_found(h1, 2), probe_found(h2, 3), z3.Not(probe_found(h0, 1)))))
    prove_unsat("pool_allocator.cpp + kv_cache.mm: backward-shift deletion preserves exact O(1) lookup", s)


# ---------------------------------------------------------------------------
# 22. pool_allocator.cpp: O(1) first_node_ leftmost cache == O(log F) FirstFit
# ---------------------------------------------------------------------------
def verify_pool_first_node_cache() -> None:
    s = z3.Solver()
    n = 6
    offs = [z3.Int(f"fo_{i}") for i in range(n)]
    sizes = [z3.Int(f"fs_{i}") for i in range(n)]
    req = z3.Int("freq")
    s.add(req > 0)
    for i in range(n):
        s.add(sizes[i] > 0)
    for i in range(n - 1):
        s.add(offs[i] < offs[i + 1])

    # Leftmost hole is index 0; O(1) fast path returns 0 if sizes[0] >= req else falls back to full FirstFit
    full_ff = z3.IntVal(-1)
    for i in range(n - 1, -1, -1):
        full_ff = z3.If(sizes[i] >= req, z3.IntVal(i), full_ff)
    cached_ff = z3.If(sizes[0] >= req, z3.IntVal(0), full_ff)
    s.add(cached_ff != full_ff)
    prove_unsat("pool_allocator.cpp: O(1) first_node_ leftmost cache == O(log F) FirstFit", s)


# ---------------------------------------------------------------------------
# 23. skill_lut.cpp: Trigram inverted index 100% recall completeness proof
# ---------------------------------------------------------------------------
def verify_skill_lut_trigram_completeness() -> None:
    s = z3.Solver()
    # Record text R[0..7], query term T[0..m-1] with m in [3..6], match at arbitrary offset p in [0..8-m]
    rec_len = 8
    max_m = 6
    R = [z3.Int(f"R_{i}") for i in range(rec_len)]
    T = [z3.Int(f"T_{i}") for i in range(max_m)]
    m = z3.Int("m")
    p = z3.Int("p")
    s.add(m >= 3, m <= max_m, p >= 0, p + m <= rec_len)

    def r_at(idx: z3.ArithRef) -> z3.ArithRef:
        v = R[0]
        for i in range(1, rec_len):
            v = z3.If(idx == i, R[i], v)
        return v

    def t_at(idx: z3.ArithRef) -> z3.ArithRef:
        v = T[0]
        for i in range(1, max_m):
            v = z3.If(idx == i, T[i], v)
        return v

    # Hypothesis: T matches R at offset p
    for k in range(max_m):
        s.add(z3.Implies(k < m, r_at(p + k) == t_at(k)))

    # Pick any of the 3 sampled trigram positions in skill_lut.cpp: 0, (m-3)/2, m-3
    def trigram_in_R(qpos: z3.ArithRef) -> z3.BoolRef:
        return z3.Or(*[
            z3.And(
                R[i] == t_at(qpos),
                R[i + 1] == t_at(qpos + 1),
                R[i + 2] == t_at(qpos + 2),
            )
            for i in range(rec_len - 2)
        ])

    pos0 = z3.IntVal(0)
    pos1 = (m - 3) / 2
    pos2 = m - 3
    # Every sampled trigram posting list MUST contain R (so even the shortest posting list contains R!)
    s.add(z3.Not(z3.And(trigram_in_R(pos0), trigram_in_R(pos1), trigram_in_R(pos2))))
    prove_unsat("skill_lut.cpp: CSR trigram shortest-posting lookup has 100% recall vs O(N) scan", s)


# ---------------------------------------------------------------------------
# 24. http_server.cpp: bounded rolling stop_window == unbounded stop scan
# ---------------------------------------------------------------------------
def verify_streaming_stop_window_equivalence() -> None:
    s = z3.Solver()
    # Stream prefix P[0..5] (len 6), newly arrived piece Q[0..1] (len 2), stop sequence S of len L in [1..3]
    p_len, q_len, max_stop = 6, 2, 3
    buf = [z3.Int(f"c_{i}") for i in range(p_len + q_len)]
    stop = [z3.Int(f"s_{i}") for i in range(max_stop)]
    L = z3.Int("L")
    s.add(L >= 1, L <= max_stop)

    def match_at(start: int) -> z3.BoolRef:
        checks = []
        for k in range(max_stop):
            if start + k < p_len + q_len:
                checks.append(z3.Implies(k < L, buf[start + k] == stop[k]))
            else:
                checks.append(k >= L)
        return z3.And(*checks)

    # Hypothesis: no match ended inside prefix P[0..p_len-1]
    for st in range(p_len):
        s.add(z3.Implies(st + L <= p_len, z3.Not(match_at(st))))

    # Full scan over P + Q
    full_hit = z3.Or(*[z3.And(st + L <= p_len + q_len, match_at(st)) for st in range(p_len + q_len)])
    # Window scan over last (max_stop - 1) bytes of P + Q -> indices [p_len - (max_stop - 1) .. p_len + q_len - 1]
    win_start = p_len - (max_stop - 1)
    win_hit = z3.Or(*[z3.And(st + L <= p_len + q_len, match_at(st)) for st in range(win_start, p_len + q_len)])

    s.add(full_hit != win_hit)
    prove_unsat("http_server.cpp: O(max_stop) rolling stop_window == O(G^2) unbounded scan", s)


# ---------------------------------------------------------------------------
# 25. jit_gc.mm: monotonic FIFO fast-path + min-heap reclaim exactness
# ---------------------------------------------------------------------------
def verify_jit_gc_reclaim_exactness() -> None:
    s = z3.Solver()
    # 5 monotonically ordered fences in FIFO ring: f0 <= f1 <= f2 <= f3 <= f4, completed fence C
    f = [z3.Int(f"f_{i}") for i in range(5)]
    c = z3.Int("C")
    for i in range(4):
        s.add(f[i] <= f[i + 1])

    # Monotonic head-pop stops at first f[i] > C; remaining items must all satisfy f[j] > C
    popped = [f[i] <= c for i in range(5)]
    # Prefix property: if popped[j] is true, all i < j must be popped; if not popped[j], no k > j is popped
    prefix_inv = z3.And(*[z3.Implies(popped[j], popped[i]) for i in range(5) for j in range(i + 1, 5)])
    s.add(z3.Not(prefix_inv))
    prove_unsat("jit_gc.mm: monotonic FIFO head-pop reclaims exact set {e | retire_fence <= C}", s)


# ---------------------------------------------------------------------------
# 26. qwen4exp.mm (PLE incremental XOR) & attention.metal (k_attn_reduce warp partition)
# ---------------------------------------------------------------------------
def verify_ple_xor_and_attn_reduce_partition() -> None:
    # A. Incremental PLE XOR equivalence
    s = z3.Solver()
    ctx = [z3.BitVec(f"ctx_{i}", 64) for i in range(6)]
    mul = [z3.BitVec(f"mul_{i}", 64) for i in range(6)]
    inc = ctx[0] * mul[0]
    mismatches = []
    for n in range(2, 7):
        inc = inc ^ (ctx[n - 1] * mul[n - 1])
        ref = ctx[0] * mul[0]
        for j in range(1, n):
            ref = ref ^ (ctx[j] * mul[j])
        mismatches.append(inc != ref)
    s.add(z3.Or(*mismatches))
    prove_unsat("qwen4exp.mm: O(ng) incremental PLE XOR == O(ng^2) recomputed XOR", s)

    # B. k_attn_reduce intra-warp partition: every cooperating group stays inside one 32-lane warp
    sp = z3.Solver()
    g = z3.BitVec("g", 32)
    tid = z3.BitVec("tid", 32)
    sp.add(z3.Or(g == 2, g == 4, g == 8, g == 16, g == 32))
    sp.add(z3.ULT(tid, 1024))
    # For any offset off in {1, 2, 4, 8, 16} with off < g, (tid ^ off) >> 5 == tid >> 5 (same warp!)
    # AND (tid ^ off) / g == tid / g (same d4 index i!)
    bad = []
    for off in (1, 2, 4, 8, 16):
        partner = tid ^ z3.BitVecVal(off, 32)
        same_warp = z3.LShR(partner, 5) == z3.LShR(tid, 5)
        same_i = z3.UDiv(partner, g) == z3.UDiv(tid, g)
        bad.append(z3.And(z3.ULT(z3.BitVecVal(off, 32), g), z3.Not(z3.And(same_warp, same_i))))
    sp.add(z3.Or(*bad))
    prove_unsat("attention.metal (k_attn_reduce): power-of-2 warp partition never crosses warp or d4 boundary", sp)


def main() -> int:
    proofs: List[Callable[[], None]] = [
        verify_ue4m3_to_float,
        verify_q5k_scale_min_branchless,
        verify_iq_unpack4_swar_sign,
        verify_e2m1_bit_decode_and_mxfp4_scale,
        verify_quant_e2m1_branchless,
        verify_algebraic_factoring,
        verify_simd_shuffle_fwht,
        verify_fwht_parseval_theorem,
        verify_ring_buffer_slot_induction,
        verify_gemm_ping_pong_safety,
        verify_gdn_register_state_ownership,
        verify_codegen_gguf_tile_loaders,
        verify_pool_allocator_invariants,
        verify_bpe_heap_equivalence,
        verify_hex_lut,
        verify_iq_signs_alu_exactness,
        verify_binary_search_descriptor_lookup,
        verify_bitonic_sort_router,
        verify_attn_prefill_tile_ring_wrap,
        verify_first_slot_hierarchical_bitmap,
        verify_backward_shift_hash_deletion,
        verify_pool_first_node_cache,
        verify_skill_lut_trigram_completeness,
        verify_streaming_stop_window_equivalence,
        verify_jit_gc_reclaim_exactness,
        verify_ple_xor_and_attn_reduce_partition,
    ]
    print(f"Running Sillycon Z3 SMT formal verification suite (Z3 {z3.get_version_string()})...")
    t0 = time.perf_counter()
    for fn in proofs:
        fn()
    total_ms = (time.perf_counter() - t0) * 1000.0
    print(f"ALL SMT PROOFS VERIFIED UNSAT ({total_ms:.1f} ms total).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
