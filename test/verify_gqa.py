#!/usr/bin/env python3
"""Verification for the GQA attention operator (SPEC_gqa_attention.md v1).

Covers:
  * P=2..8 Q-head/KV-group maps (Qc, Gc, q_local, KV duplication) and cross-card
    Q-head coverage;
  * the head-major Q/K/V/O operator path (GPU pack + GQA kernel + unpack) against
    the FP32 and HF references for T2VA 26-token-style padding, partial groups, and
    valid_len == S_pad;
  * strict causality (changing Q/K/V after token t leaves O[0..t] bit-identical);
  * padded O rows are zero;
  * fail-fast cases for n_q, valid_len, S_pad alignment and q_local.

Usage: python3 test/verify_gqa.py [--large]
       --large adds the Ref2VA 4113-token work point and a sampled 24k check.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import gqa_ref as g  # noqa: E402

DRIVER = HERE / "gqa_operator_test"
BINS = ROOT / "xe_hpg" / "out_gqa"
PACK = HERE / "gqa_pack.cl"

# The SPEC §3 / §6.5 tables. Qc/Gc/n_q are the fixed rules, not a mirror of the
# implementation: P=3 and P=4/8 also have explicit rows in the spec.
EXPECTED = {
    2: dict(Qc=[32, 32], Gc=[4, 4], nq=[[8, 8, 8, 8], [8, 8, 8, 8]]),
    3: dict(Qc=[22, 21, 21], Gc=[3, 4, 3],
            nq=[[8, 8, 6], [2, 8, 8, 3], [5, 8, 8]]),
    4: dict(Qc=[16, 16, 16, 16], Gc=[2, 2, 2, 2],
            nq=[[8, 8], [8, 8], [8, 8], [8, 8]]),
    5: dict(Qc=[13, 13, 13, 13, 12], Gc=[2, 3, 2, 3, 2],
            nq=[[8, 5], [3, 8, 2], [6, 7], [1, 8, 4], [4, 8]]),
    6: dict(Qc=[11, 11, 11, 11, 10, 10], Gc=[2, 2, 3, 2, 2, 2],
            nq=[[8, 3], [5, 6], [2, 8, 1], [7, 4], [4, 6], [2, 8]]),
    7: dict(Qc=[10, 9, 9, 9, 9, 9, 9], Gc=[2, 2, 2, 2, 2, 2, 2],
            nq=[[8, 2], [6, 3], [5, 4], [4, 5], [3, 6], [2, 7], [1, 8]]),
    8: dict(Qc=[8] * 8, Gc=[1] * 8, nq=[[8]] * 8),
}


def run(cmd, expect_ok=True):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if expect_ok and p.returncode != 0:
        raise RuntimeError("command failed: " + " ".join(map(str, cmd)) + "\n" + p.stdout + p.stderr)
    if not expect_ok and p.returncode == 0:
        raise RuntimeError("command unexpectedly succeeded: " + " ".join(map(str, cmd)))
    return p


def parse_maps(P):
    out = run([str(DRIVER), "--map", str(P)]).stdout
    cards = []
    for line in out.splitlines():
        if not line.startswith("MAP "):
            continue
        parts = dict(x.split("=", 1) for x in line.split()[1:])
        m = dict(
            P=int(parts["P"]), card=int(parts["card"]), q_start=int(parts["q_start"]),
            Qc=int(parts["Qc"]), Gc=int(parts["Gc"]),
            kv=[int(x) for x in parts["kv"].split(",")],
            nq=[int(x) for x in parts["nq"].split(",")],
            qlocal=[[int(x) for x in grp.split(",")] for grp in parts["qlocal"].split(";")],
        )
        cards.append(m)
    assert len(cards) == P, (P, len(cards))
    return cards


def test_maps():
    run([str(DRIVER), "--map-test"])
    for P in range(2, 9):
        cards = parse_maps(P)
        exp = EXPECTED[P]
        assert [c["Qc"] for c in cards] == exp["Qc"], (P, "Qc")
        assert [c["Gc"] for c in cards] == exp["Gc"], (P, "Gc")
        assert [c["nq"] for c in cards] == exp["nq"], (P, "nq")
        seen = {}
        group_instances = 0
        for c in cards:
            g0 = c["q_start"] // 8
            assert c["kv"] == list(range(g0, g0 + c["Gc"])), (P, c["card"], "kv coverage")
            assert sum(c["nq"]) == c["Qc"], (P, c["card"], "sum nq")
            assert c["q_start"] == sum(x["Qc"] for x in cards[: c["card"]]), (P, c["card"], "q_start")
            covered = []
            for lg, qs in enumerate(c["qlocal"]):
                assert len(qs) == c["nq"][lg] and len(qs) <= 8
                for lq in qs:
                    assert 0 <= lq < c["Qc"]
                    qh = c["q_start"] + lq
                    assert (qh // 8) in c["kv"]  # this Q head's group is in the card KV list
                    seen[qh] = seen.get(qh, 0) + 1
                    covered.append(lq)
            assert sorted(covered) == list(range(c["Qc"])), (P, c["card"], "local Q coverage")
            group_instances += c["Gc"]
        assert sorted(seen) == list(range(64)), (P, "cross-card Q coverage")
        assert all(v == 1 for v in seen.values()), (P, "Q head appears twice")
        # Boundary groups are duplicated for P=3/5/6/7; no duplicates for 2/4/8.
        assert group_instances == {2: 8, 3: 10, 4: 8, 5: 12, 6: 13, 7: 14, 8: 8}[P], (P, group_instances)
    print("maps: P=2..8 OK")


def bf16_file(path, arr):
    g.bf16_rne(np.asarray(arr, dtype=np.float32)).tofile(path)


def read_bf16(path, shape):
    u = np.fromfile(path, dtype=np.uint16).reshape(shape)
    return (u.astype(np.uint32) << 16).view(np.float32)


def run_group(P, card, lg, q, k, v, qlocal, Qc, S_pad, valid_len, tmp):
    """Run one local KV group through the head-major operator. Returns float O."""
    tmp = Path(tmp)
    bf16_file(tmp / "q.u16", q)
    bf16_file(tmp / "k.u16", k)
    bf16_file(tmp / "v.u16", v)
    cmd = [
        str(DRIVER), "--bins", str(BINS), "--pack", str(PACK),
        "--q", str(tmp / "q.u16"), "--k", str(tmp / "k.u16"), "--v", str(tmp / "v.u16"),
        "--o", str(tmp / "o.u16"),
        "--S-pad", str(S_pad), "--valid-len", str(valid_len), "--n-q", str(len(qlocal)),
        "--q-local", ",".join(map(str, qlocal)), "--Qc", str(Qc),
        "--P", str(P), "--card", str(card),
    ]
    run(cmd)
    return read_bf16(tmp / "o.u16", (Qc, S_pad, 128))


def check_output(out, q, k, v, qlocal, valid_len, S_pad, mode, max_abs=0.02, rms_max=0.01):
    num_tiles = math.ceil(valid_len / 32)
    ref = g.reference_online(q, k, v, qlocal, len(qlocal), valid_len, num_tiles, use_bf16_p=True)
    got = out[qlocal, :valid_len]
    diff = got - ref[:, :valid_len]
    ma, rms = float(np.abs(diff).max()), float(np.sqrt((diff ** 2).mean()))
    assert ma <= max_abs, f"{mode}: max_abs {ma} > {max_abs}"
    assert rms <= rms_max, f"{mode}: rms {rms} > {rms_max}"
    if S_pad > valid_len:
        assert float(np.abs(out[qlocal, valid_len:S_pad]).max(initial=0.0)) == 0.0, "padded rows not zero"
    # Compare against the two spec-level references as well; the HF path is looser
    # because the kernel casts the online (unnormalised) probabilities to BF16.
    ref_fp32 = g.reference_fp32(q, k, v, qlocal, len(qlocal), valid_len, num_tiles)
    ref_hf = g.reference_hf(q, k, v, qlocal, len(qlocal), valid_len, num_tiles)
    ma_fp32 = float(np.abs(out[qlocal, :valid_len] - ref_fp32[:, :valid_len]).max())
    ma_hf = float(np.abs(out[qlocal, :valid_len] - ref_hf[:, :valid_len]).max())
    assert ma_fp32 <= 0.03, f"{mode}: FP32 reference max_abs {ma_fp32}"
    assert ma_hf <= 0.04, f"{mode}: HF reference max_abs {ma_hf}"
    return ma, rms, ma_fp32, ma_hf


def test_group(P, card, lg, S_pad, valid_len, seed=0, mode="int"):
    cards = parse_maps(P)
    c = cards[card]
    qlocal = c["qlocal"][lg]
    assert c["nq"][lg] == len(qlocal)
    rng = np.random.default_rng(seed + 1009 * P + 97 * card + 13 * lg)
    if mode == "int":
        gen = lambda shape: rng.integers(-3, 4, shape).astype(np.float32)
    else:
        gen = lambda shape: rng.standard_normal(shape, dtype=np.float32)
    q = g.bf16_roundtrip(gen((c["Qc"], S_pad, 128)))
    k = g.bf16_roundtrip(gen((S_pad, 128)))
    v = g.bf16_roundtrip(gen((S_pad, 128)))
    with tempfile.TemporaryDirectory() as tmp:
        out = run_group(P, card, lg, q, k, v, qlocal, c["Qc"], S_pad, valid_len, tmp)
    ma, rms, ma_fp32, ma_hf = check_output(out, q, k, v, qlocal, valid_len, S_pad, mode)
    print(f"  P={P} card={card} group={lg} n_q={len(qlocal)} S_pad={S_pad} "
          f"valid={valid_len} {mode}: online max {ma:.5f} rms {rms:.5f}; "
          f"fp32 max {ma_fp32:.5f}; hf max {ma_hf:.5f}")


def test_operator():
    # T2VA 26 tokens padded to P*64 for every P; the card choices exercise partial
    # groups (P=3/5/6/7), full groups, and the P=8 single-group shape.
    for P, card in [(2, 0), (3, 1), (4, 0), (5, 1), (6, 2), (7, 0), (8, 0)]:
        S_pad = P * 64
        cards = parse_maps(P)
        for lg in range(cards[card]["Gc"]):
            test_group(P, card, lg, S_pad, 26, seed=26, mode="int")
    # valid_len == S_pad (the no-padding causal path) and a larger padded case.
    for P, card in [(3, 0), (4, 0)]:
        S_pad = P * 64
        cards = parse_maps(P)
        for lg in range(cards[card]["Gc"]):
            test_group(P, card, lg, S_pad, S_pad, seed=77, mode="normal")
    print("operator: T2VA padding / partial groups / no-padding OK")


def test_causal_invariance():
    P, card, lg = 4, 0, 0
    S_pad, valid_len, t = 256, 128, 13
    c = parse_maps(P)[card]
    qlocal = c["qlocal"][lg]
    rng = np.random.default_rng(99)
    q = g.bf16_roundtrip(rng.integers(-3, 4, (c["Qc"], S_pad, 128)).astype(np.float32))
    k = g.bf16_roundtrip(rng.integers(-3, 4, (S_pad, 128)).astype(np.float32))
    v = g.bf16_roundtrip(rng.integers(-3, 4, (S_pad, 128)).astype(np.float32))
    with tempfile.TemporaryDirectory() as tmp:
        a = run_group(P, card, lg, q, k, v, qlocal, c["Qc"], S_pad, valid_len, tmp)
    q2, k2, v2 = q.copy(), k.copy(), v.copy()
    q2[:, t + 1:, :] = g.bf16_roundtrip(rng.integers(-3, 4, (c["Qc"], S_pad - t - 1, 128)).astype(np.float32))
    k2[t + 1:, :] = g.bf16_roundtrip(rng.integers(-3, 4, (S_pad - t - 1, 128)).astype(np.float32))
    v2[t + 1:, :] = g.bf16_roundtrip(rng.integers(-3, 4, (S_pad - t - 1, 128)).astype(np.float32))
    with tempfile.TemporaryDirectory() as tmp:
        b = run_group(P, card, lg, q2, k2, v2, qlocal, c["Qc"], S_pad, valid_len, tmp)
    assert np.array_equal(a[qlocal, :t + 1], b[qlocal, :t + 1]), "causality violated"
    print(f"causal: perturbing tokens > {t} leaves O[0..{t}] bit-identical")


def test_fail_fast():
    P, card, lg = 4, 0, 0
    c = parse_maps(P)[card]
    qlocal = c["qlocal"][lg]
    S_pad = P * 64
    rng = np.random.default_rng(7)
    q = g.bf16_roundtrip(rng.integers(-3, 4, (c["Qc"], S_pad, 128)).astype(np.float32))
    k = g.bf16_roundtrip(rng.integers(-3, 4, (S_pad, 128)).astype(np.float32))
    v = g.bf16_roundtrip(rng.integers(-3, 4, (S_pad, 128)).astype(np.float32))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bf16_file(tmp / "q.u16", q); bf16_file(tmp / "k.u16", k); bf16_file(tmp / "v.u16", v)
        base = [
            str(DRIVER), "--bins", str(BINS), "--pack", str(PACK),
            "--q", str(tmp / "q.u16"), "--k", str(tmp / "k.u16"), "--v", str(tmp / "v.u16"),
            "--o", str(tmp / "o.u16"), "--Qc", str(c["Qc"]), "--P", str(P), "--card", str(card),
        ]
        def attempt(extra):
            return run(base + extra, expect_ok=False)
        assert attempt(["--S-pad", str(S_pad), "--valid-len", "0", "--n-q", str(len(qlocal)),
                        "--q-local", ",".join(map(str, qlocal))]).returncode != 0
        assert attempt(["--S-pad", str(S_pad), "--valid-len", str(S_pad + 1), "--n-q", str(len(qlocal)),
                        "--q-local", ",".join(map(str, qlocal))]).returncode != 0
        assert attempt(["--S-pad", str(S_pad), "--valid-len", "64", "--n-q", "9",
                        "--q-local", "0,1,2,3,4,5,6,7,8"]).returncode != 0
        assert attempt(["--S-pad", str(S_pad), "--valid-len", "64", "--n-q", "2",
                        "--q-local", "0,5"]).returncode != 0
        # A card map requires S_pad % (P*64) == 0; use files of the smaller S_pad so
        # the rejection comes from the alignment check, not a file-size mismatch.
        S2 = S_pad // 2
        with tempfile.TemporaryDirectory() as tmp2:
            tmp2 = Path(tmp2)
            bf16_file(tmp2 / "q.u16", q[:, :S2])
            bf16_file(tmp2 / "k.u16", k[:S2])
            bf16_file(tmp2 / "v.u16", v[:S2])
            run(base[:3] + ["--bins", str(BINS), "--pack", str(PACK),
                            "--q", str(tmp2 / "q.u16"), "--k", str(tmp2 / "k.u16"),
                            "--v", str(tmp2 / "v.u16"), "--o", str(tmp2 / "o.u16"),
                            "--Qc", str(c["Qc"]), "--P", str(P), "--card", str(card),
                            "--S-pad", str(S2), "--valid-len", "64", "--n-q", str(len(qlocal)),
                            "--q-local", ",".join(map(str, qlocal))], expect_ok=False)
    print("fail-fast: valid_len/n_q/q_local/map/alignment cases rejected")



def test_four_devices():
    """The current machine has four A750s; the same group must be bitwise identical."""
    P, card, lg = 4, 0, 0
    S_pad, valid_len = P * 64, 64
    c = parse_maps(P)[card]
    qlocal = c["qlocal"][lg]
    rng = np.random.default_rng(20261225)
    q = g.bf16_roundtrip(rng.integers(-3, 4, (c["Qc"], S_pad, 128)).astype(np.float32))
    k = g.bf16_roundtrip(rng.integers(-3, 4, (S_pad, 128)).astype(np.float32))
    v = g.bf16_roundtrip(rng.integers(-3, 4, (S_pad, 128)).astype(np.float32))
    outs = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bf16_file(tmp / "q.u16", q); bf16_file(tmp / "k.u16", k); bf16_file(tmp / "v.u16", v)
        for dev in range(4):
            o = tmp / f"o{dev}.u16"
            run([str(DRIVER), "--bins", str(BINS), "--pack", str(PACK),
                 "--q", str(tmp / "q.u16"), "--k", str(tmp / "k.u16"), "--v", str(tmp / "v.u16"),
                 "--o", str(o), "--S-pad", str(S_pad), "--valid-len", str(valid_len),
                 "--n-q", str(len(qlocal)), "--q-local", ",".join(map(str, qlocal)),
                 "--Qc", str(c["Qc"]), "--P", str(P), "--card", str(card), "--device", str(dev)])
            outs.append(o.read_bytes())
    assert all(x == outs[0] for x in outs[1:]), "devices disagree"
    print("devices: 4 A750s produce bit-identical O for the same group")



def test_large():
    # Ref2VA work point from SPEC §8 (P=4, 4113 tokens -> 4352 padded, 16 Q heads).
    P, card = 4, 0
    S_pad = math.ceil(4113 / (P * 64)) * (P * 64)
    cards = parse_maps(P)
    for lg in range(cards[card]["Gc"]):
        test_group(P, card, lg, S_pad, 4113, seed=4113, mode="int")
    print("large: Ref2VA 4113-token work point OK")



def test_max_scale():
    """Max-scale smoke: 24k tokens, sampled query rows against the online reference."""
    P, card, lg = 4, 0, 0
    S_pad = math.ceil(24000 / (P * 64)) * (P * 64)  # 24064
    valid_len = 24000
    c = parse_maps(P)[card]
    qlocal = c["qlocal"][lg]
    rng = np.random.default_rng(24000)
    q = g.bf16_roundtrip(rng.integers(-3, 4, (c["Qc"], S_pad, 128)).astype(np.float32))
    k = g.bf16_roundtrip(rng.integers(-3, 4, (S_pad, 128)).astype(np.float32))
    v = g.bf16_roundtrip(rng.integers(-3, 4, (S_pad, 128)).astype(np.float32))
    with tempfile.TemporaryDirectory() as tmp:
        out = run_group(P, card, lg, q, k, v, qlocal, c["Qc"], S_pad, valid_len, tmp)
    assert np.isfinite(out[qlocal, :valid_len]).all(), "24k output has NaN/inf"
    assert float(np.abs(out[qlocal, valid_len:S_pad]).max(initial=0.0)) == 0.0
    tokens = [0, 1, 31, 32, 33, 1000, 12000, 23998, 23999]
    ref = g.reference_rows_online(q, k, v, qlocal, len(qlocal), tokens, valid_len, True)
    got = out[qlocal][:, tokens, :]
    ma = float(np.abs(got - ref).max())
    assert ma <= 0.02, f"24k sampled max_abs {ma}"
    print(f"max-scale: 24k tokens, S_pad {S_pad}, sampled rows max_abs {ma:.5f}, "
          f"no NaN/inf, padded rows zero")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--large", action="store_true")
    args = ap.parse_args()
    test_maps()
    test_operator()
    test_causal_invariance()
    test_fail_fast()
    test_four_devices()
    if args.large:
        test_large()
        test_max_scale()
    print("ALL GQA CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"FAILED: {e}", file=sys.stderr)
        raise
