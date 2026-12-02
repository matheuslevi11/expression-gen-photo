"""T-shuf: does learning to read brow information cost the smile, or do varying brow inputs as such?

Pre-registered in docs/experiments/2026-12-02-multi-au-tshuf-design.md. Eight EMA-25k models on E1's
units: T, C, T-clip and T-shuf at seeds 42 and 142 (C-thin, seed 42 only, enters descriptively).
T-shuf is T-clip whose brow levels come from a random donor clip, drawn anew for every sample.

    python scripts/analyze_multiau_tshuf.py --t42 <dir> --t142 <dir> --c42 <dir> --c142 <dir> \
        --tclip42 <dir> --tclip142 <dir> --tshuf42 <dir> --tshuf142 <dir> [--cthin42 <dir>] --out report.json

Run-inclusive CIs as in scripts/analyze_multiau_seeds.py: d +- t(0.975, df) * sqrt(var_units + s2_run),
s2_run pooled over the arms' seed pairs (smile metrics: T, C, T-clip, T-shuf; brow metrics: T, T-clip,
T-shuf), Welch-Satterthwaite df.

Primary: the MediaPipe smile under a constant 1.0 (calibration_jitter level 1.0), D1 = T-shuf - T-clip
and D2 = C - T-shuf: competition (D1 lo > 0, D2 lo <= 0), partial (both lo > 0), interference (D1 lo
<= 0, D2 lo > 0), unresolved (both lo <= 0). Check: the same rule on py-feat AU12 must agree, else
unresolved. Manipulation check: LibreFace brow CLS T-shuf - T-clip upper bound < 0 on both channels,
else the outcome is "manipulation failed".
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_multiau_e1 as A  # noqa: E402
from analyze_multiau_seeds import BROW, SEEDS, Run  # noqa: E402

N_BOOT, SEED = 2000, 0
ARMS = ("T", "C", "Tclip", "Tshuf")
SMILE_POOL, BROW_POOL = ARMS, ("T", "Tclip", "Tshuf")
PRIMARY, CHECK = "c1_mediapipe", "c1_pyfeat"


def category(d1: dict, d2: dict) -> str:
    if d1["lo"] > 0:
        return "partial" if d2["lo"] > 0 else "competition"
    return "interference" if d2["lo"] > 0 else "unresolved"


class RunX(Run):
    """Run plus the min-adjacent identity cosine on `scaled` (per unit, ordered as the ramp units)."""

    def __init__(self, d: Path, brows: bool):
        super().__init__(d, brows)
        units = {(u["prompt_idx"], u["seed"]): u for u in A.load_experiment(d, "scaled").values()}
        self.unit["id_min_scaled"] = ("ramp", np.array([units[k]["id_min"] for k in self.ramp_ids], float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("t", "c", "tclip", "tshuf"):
        for s in SEEDS:
            ap.add_argument(f"--{a}{s}", type=Path, required=True)
    ap.add_argument("--cthin42", type=Path, default=None, help="C-thin, seed 42 (descriptive)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    names = {"T": "t", "C": "c", "Tclip": "tclip", "Tshuf": "tshuf"}
    R = {a: {s: RunX(getattr(args, f"{n}{s}"), a != "C") for s in SEEDS} for a, n in names.items()}
    cthin = RunX(args.cthin42, False) if args.cthin42 else None
    ref = R["T"][42]
    for run in [R[a][s] for a in R for s in SEEDS] + ([cthin] if cthin else []):
        if run.keys != ref.keys or run.ramp_ids != ref.ramp_ids:
            raise SystemExit("units differ from T seed 42's")
    rng = np.random.default_rng(SEED)
    boot = {"cal": rng.integers(0, len(ref.keys), size=(N_BOOT, len(ref.keys))),
            "ramp": rng.integers(0, len(ref.ramp_ids), size=(N_BOOT, len(ref.ramp_ids)))}

    def seedmean(a, m, idx=None):
        return np.mean([R[a][s].value(m, idx) for s in SEEDS])

    def run_sd2(m, pool):
        return float(np.mean([(R[a][42].value(m) - R[a][142].value(m)) ** 2 / 2 for a in pool]))

    def contrast(m, a, b):
        pool = BROW_POOL if m.startswith("brow") else SMILE_POOL
        bi = boot[ref.kind(m)]
        point = seedmean(a, m) - seedmean(b, m)
        draws = np.array([seedmean(a, m, i) - seedmean(b, m, i) for i in bi])
        draws = draws[np.isfinite(draws)]
        var_u, s2 = float(np.var(draws, ddof=1)), run_sd2(m, pool)
        df = math.inf if s2 == 0 else (var_u + s2) ** 2 / (s2 ** 2 / len(pool))
        tq = float(stats.norm.ppf(0.975) if math.isinf(df) else stats.t.ppf(0.975, df))
        se = math.sqrt(var_u + s2)
        return dict(value=float(point), lo=float(point - tq * se), hi=float(point + tq * se),
                    se_units=math.sqrt(var_u), sd_run=math.sqrt(s2), df=df)

    def single(m, ra, rb):
        bi = boot[ref.kind(m)]
        point = ra.value(m) - rb.value(m)
        draws = np.array([ra.value(m, i) - rb.value(m, i) for i in bi])
        draws = draws[np.isfinite(draws)]
        return dict(value=float(point), lo=float(np.percentile(draws, 2.5)), hi=float(np.percentile(draws, 97.5)))

    prec = lambda m: 4 if m.endswith("mediapipe") else 3
    f = lambda d, m="": f"{d['value']:+.{prec(m)}f} [{d['lo']:+.{prec(m)}f}, {d['hi']:+.{prec(m)}f}]"
    rep = {"primary": {}, "check": {}, "manipulation": {}, "pooled": {}, "per_seed": {}, "values": {}, "cthin": {}}

    print("== primary and check: D1 = T-shuf - T-clip, D2 = C - T-shuf, smile under a constant 1.0 (run-inclusive)")
    for key, m in (("primary", PRIMARY), ("check", CHECK)):
        d1, d2 = contrast(m, "Tshuf", "Tclip"), contrast(m, "C", "Tshuf")
        rep[key] = dict(metric=m, D1=d1, D2=d2, category=category(d1, d2))
        print(f"   {key:7s} {m:12s} D1 {f(d1, m)}  D2 {f(d2, m)}  (run SD {d1['sd_run']:.4f}, df {d1['df']:.1f}) "
              f"-> {rep[key]['category']}")

    print("\n== manipulation check: LibreFace brow CLS, T-shuf - T-clip (upper bound must be < 0)")
    ok = True
    for ch in BROW:
        d = contrast(f"brow_cls_{ch}", "Tshuf", "Tclip")
        d["passes"] = bool(d["hi"] < 0)
        d["tshuf"] = float(seedmean("Tshuf", f"brow_cls_{ch}"))
        d["tclip"] = float(seedmean("Tclip", f"brow_cls_{ch}"))
        ok &= d["passes"]
        rep["manipulation"][ch] = d
        print(f"   {ch:5s} T-shuf {d['tshuf']:+.3f}  T-clip {d['tclip']:+.3f}  Δ {f(d)} -> {'passes' if d['passes'] else 'FAILS'}")
    rep["manipulation"]["passes"] = bool(ok)

    cat, ccat = rep["primary"]["category"], rep["check"]["category"]
    outcome = "manipulation failed" if not ok else (cat if cat == ccat else "unresolved")
    rep["outcome"] = outcome

    smile = [f"{k}_{j}" for k in ("c1", "c0", "slope", "cls") for j in ("mediapipe", "pyfeat", "libreface")]
    smile += ["smile_ramp_mediapipe", "id_min_scaled"]
    brow = [f"brow_{k}_{ch}" for k in ("cls", "ramp") for ch in BROW]
    print("\n== pooled contrasts (both seeds, run-inclusive)")
    for m in smile + brow:
        pairs = (("Tshuf", "Tclip"), ("Tshuf", "T")) if m in brow else \
                (("Tshuf", "Tclip"), ("Tshuf", "T"), ("Tshuf", "C"), ("C", "Tclip"))
        rep["pooled"][m] = {f"{a}-{b}": contrast(m, a, b) for a, b in pairs}
        print(f"   {m:22s} " + "  ".join(f"{k} {f(v, m)}" for k, v in rep["pooled"][m].items()))

    print("\n== per seed (unit bootstrap): smile under a constant 1.0")
    for s in SEEDS:
        rep["per_seed"][s] = {}
        for m in ("c1_mediapipe", "c1_pyfeat", "c1_libreface"):
            rep["per_seed"][s][m] = {f"{a}-{b}": single(m, R[a][s], R[b][s])
                                     for a, b in (("Tshuf", "Tclip"), ("C", "Tshuf"), ("C", "Tclip"))}
            print(f"   seed {s:3d} {m:13s} " + "  ".join(f"{k} {f(v, m)}" for k, v in rep["per_seed"][s][m].items()))
    for a in R:
        rep["values"][a] = {s: {m: R[a][s].value(m) for m in smile + (brow if a != "C" else [])} for s in SEEDS}

    if cthin:
        print("\n== C-thin (seed 42, descriptive; brow channels zero): T-shuf - C-thin and C - C-thin, unit bootstrap")
        for m in ("c1_mediapipe", "c1_pyfeat", "c1_libreface", "slope_mediapipe"):
            rep["cthin"][m] = {"Tshuf-Cthin": single(m, R["Tshuf"][42], cthin), "C-Cthin": single(m, R["C"][42], cthin)}
            print(f"   {m:15s} " + "  ".join(f"{k} {f(v, m)}" for k, v in rep["cthin"][m].items()))

    print(f"\n== OUTCOME: {outcome.upper()} (primary {cat}; check {ccat}; manipulation {'passes' if ok else 'fails'})")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
