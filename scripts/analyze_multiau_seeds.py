"""Seed replicates of the multi-AU arms: is E1's smile loss robust, and what does run-to-run variation allow?

Pre-registered in docs/experiments/2026-11-29-multi-au-seeds-design.md. Six EMA-25k models on E1's
units: T, C and T-clip at seeds 42 and 142.

    python scripts/analyze_multiau_seeds.py --t42 <dir> --t142 <dir> --c42 <dir> --c142 <dir> \
        --tclip42 <dir> --tclip142 <dir> --out report.json

Run-inclusive CI of a contrast between two arms, each the mean of its two seeds:
    d +- t(0.975, df) * sqrt(var_units + s2_run)
var_units = variance of d over 2,000 unit-bootstrap draws (units resampled jointly for all runs);
s2_run = mean over the pooled arms of (value_42 - value_142)^2 / 2, the per-run variance, which is
also the variance of a difference of two 2-seed means. df is Welch-Satterthwaite's,
(var_units + s2_run)^2 / (s2_run^2 / k), with k the number of pooled arms (smile metrics: T, C,
T-clip -> 3; brow metrics: T, T-clip -> 2) and the unit term taken as known: k when runs dominate,
normal when they are negligible. Counting the run-by-unit interaction in both terms makes this
conservative.

Readings:
  R1 replication (seed 142 only, unit bootstrap): T - C on MediaPipe CLS (E1's reading 4) and on the
     MediaPipe smile under a constant 1.0; replicated if the CI upper bound is < 0.
  R2 T-clip (both seeds, run-inclusive): D1 = T-clip - T and D2 = C - T-clip on the MediaPipe slope;
     noise (D1 lo > 0, D2 lo <= 0), partial (both lo > 0), competition (D1 lo <= 0, D2 lo > 0),
     unresolved (both lo <= 0). The same on MediaPipe CLS must agree, else unresolved. Gate: LibreFace
     brow CLS T-clip - T lower bound > -0.05 on both channels, else noise / partial -> confounded.
  R3 top of the scale (both seeds, run-inclusive): T-clip - T on the MediaPipe smile under a constant
     1.0; restores (lo > 0), half excluded (lo <= 0 and hi < half of C - T there), inconclusive.
  R4 clip-level brows (both seeds, run-inclusive): T-clip - T LibreFace brow-lower ramp r;
     replicated if lo > 0.
  Yardstick: per metric, each arm's seed difference and the pooled run SD.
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
import analyze_multiau_e1_dose as D  # noqa: E402

N_BOOT, SEED = 2000, 0
SEEDS = (42, 142)
GATE_TOL = -0.05
SMILE_POOL, BROW_POOL = ("T", "C", "Tclip"), ("T", "Tclip")
BROW = {"raise": ("raise_calibration_jitter", "raise_scaled", "raise_lf"),
        "lower": ("lower_calibration_jitter", "lower_scaled", "lower_lf")}


def load_cal(d: Path, exp: str, measures) -> dict:
    """[90 units, 11 levels, 5 frames] arrays of a calibration protocol, units sorted by (prompt, seed)."""
    units = A.load_experiment(d, exp)
    groups = {}
    for u in units.values():
        groups.setdefault((u["prompt_idx"], u["seed"]), []).append(u)
    keys = sorted(groups)
    rows = [sorted(groups[k], key=lambda u: u["level"]) for k in keys]
    if len(keys) != D.N_UNITS or any(len(r) != D.N_LEVELS for r in rows):
        raise SystemExit(f"{d}/{exp}: {len(keys)} units; expected {D.N_UNITS} x {D.N_LEVELS}")
    out = {"keys": keys, "x": np.array([[[u["level"]] * 5 for u in r] for r in rows], float)}
    for m in measures:
        out[m] = np.array([[u[m] for u in r] for r in rows], float)
    return out


def load_ramp(d: Path, exp: str, axis: str, measure: str):
    """Per-unit ramp r, units keyed and sorted by (prompt, seed) so protocols align."""
    units = {(u["prompt_idx"], u["seed"]): u for u in A.load_experiment(d, exp).values()}
    keys = sorted(units)
    return keys, np.array([A.corr(units[k]["cmd"][axis], units[k][measure]) for k in keys])


class Run:
    """Per-metric values of one trained model; value(metric, idx) on a subset of units."""

    def __init__(self, d: Path, brows: bool):
        self.unit = {}    # metric -> (protocol kind, per-unit vector)
        self.pooled = {}  # metric -> (x, y) for pooled CLS
        cal = load_cal(d, "calibration_jitter", D.JUDGES.values())
        self.keys = cal["keys"]
        for j, m in D.JUDGES.items():
            self.unit[f"slope_{j}"] = ("cal", D.slopes(cal["x"], cal[m]))
            self.unit[f"c1_{j}"] = ("cal", np.nanmean(cal[m][:, -1, :], axis=1))
            self.unit[f"c0_{j}"] = ("cal", np.nanmean(cal[m][:, 0, :], axis=1))
            self.pooled[f"cls_{j}"] = (cal["x"], cal[m])
        self.ramp_ids, r = load_ramp(d, "scaled", "smile", "smile_mp")
        self.unit["smile_ramp_mediapipe"] = ("ramp", r)
        if brows:
            for ch, (cal_exp, ramp_exp, m) in BROW.items():
                b = load_cal(d, cal_exp, [m])
                if b["keys"] != self.keys:
                    raise SystemExit(f"{d}/{cal_exp}: units differ from calibration_jitter's")
                self.pooled[f"brow_cls_{ch}"] = (b["x"], b[m])
                ids, r = load_ramp(d, ramp_exp, ch, m)
                if ids != self.ramp_ids:
                    raise SystemExit(f"{d}/{ramp_exp}: units differ from scaled's")
                self.unit[f"brow_ramp_{ch}"] = ("ramp", r)

    def kind(self, metric):
        return self.unit[metric][0] if metric in self.unit else "cal"

    def value(self, metric, idx=None):
        if metric in self.pooled:
            x, y = self.pooled[metric]
            return D.cls(x, y, np.arange(len(x)) if idx is None else idx)
        v = self.unit[metric][1]
        return float(np.nanmean(v if idx is None else v[idx]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("t", "c", "tclip"):
        for s in SEEDS:
            ap.add_argument(f"--{a}{s}", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    R = {"T": {s: Run(getattr(args, f"t{s}"), True) for s in SEEDS},
         "C": {s: Run(getattr(args, f"c{s}"), False) for s in SEEDS},
         "Tclip": {s: Run(getattr(args, f"tclip{s}"), True) for s in SEEDS}}
    ref = R["T"][42]
    for a in R:
        for s in SEEDS:
            if R[a][s].keys != ref.keys or R[a][s].ramp_ids != ref.ramp_ids:
                raise SystemExit(f"{a} seed {s}: units differ from T seed 42's")
    rng = np.random.default_rng(SEED)
    boot = {"cal": rng.integers(0, len(ref.keys), size=(N_BOOT, len(ref.keys))),
            "ramp": rng.integers(0, len(ref.ramp_ids), size=(N_BOOT, len(ref.ramp_ids)))}

    def seedmean(a, metric, idx=None):
        return np.mean([R[a][s].value(metric, idx) for s in SEEDS])

    def run_sd2(metric, pool):
        return float(np.mean([(R[a][42].value(metric) - R[a][142].value(metric)) ** 2 / 2 for a in pool]))

    def contrast(metric, a, b, pool):
        """Run-inclusive CI of (a - b), each the mean of its two seeds."""
        bi = boot[ref.kind(metric)]
        point = seedmean(a, metric) - seedmean(b, metric)
        draws = np.array([seedmean(a, metric, i) - seedmean(b, metric, i) for i in bi])
        draws = draws[np.isfinite(draws)]
        var_u, s2 = float(np.var(draws, ddof=1)), run_sd2(metric, pool)
        # Welch-Satterthwaite: the unit term counts as known (infinite df), the run term has len(pool) df
        df = math.inf if s2 == 0 else (var_u + s2) ** 2 / (s2 ** 2 / len(pool))
        tq = float(stats.norm.ppf(0.975) if math.isinf(df) else stats.t.ppf(0.975, df))
        se = math.sqrt(var_u + s2)
        return dict(value=float(point), lo=float(point - tq * se), hi=float(point + tq * se),
                    se_units=math.sqrt(var_u), sd_run=math.sqrt(s2), df=df)

    def single(metric, a, b, s):
        """Unit-bootstrap percentile CI of a - b within one seed."""
        bi = boot[ref.kind(metric)]
        point = R[a][s].value(metric) - R[b][s].value(metric)
        draws = np.array([R[a][s].value(metric, i) - R[b][s].value(metric, i) for i in bi])
        draws = draws[np.isfinite(draws)]
        return dict(value=float(point), lo=float(np.percentile(draws, 2.5)), hi=float(np.percentile(draws, 97.5)))

    f = lambda d, p=4: f"{d['value']:+.{p}f} [{d['lo']:+.{p}f}, {d['hi']:+.{p}f}]"
    prec = lambda m: 4 if m.endswith("mediapipe") else 3
    rep = {"R1": {}, "R2": {}, "R3": {}, "R4": {}, "yardstick": {}, "per_seed": {}, "pooled": {}}

    # ---------------------------------------------------------------- R1: replication in seed 142
    print("== R1 replication of E1's smile loss, seed 142 only (unit bootstrap)")
    for m in ("cls_mediapipe", "c1_mediapipe"):
        d = single(m, "T", "C", 142)
        d["replicated"] = bool(d["hi"] < 0)
        d["seed42"] = single(m, "T", "C", 42)
        rep["R1"][m] = d
        print(f"   {m:14s} T - C seed 142 {f(d, prec(m))} -> {'replicated' if d['replicated'] else 'NOT replicated'}"
              f"   (seed 42: {f(d['seed42'], prec(m))})")
    n_rep = sum(rep["R1"][m]["replicated"] for m in ("cls_mediapipe", "c1_mediapipe"))
    rep["R1"]["outcome"] = {2: "replicated", 1: "partly replicated", 0: "not replicated"}[n_rep]
    print(f"   -> R1 {rep['R1']['outcome'].upper()}")

    # ---------------------------------------------------------------- R2: T-clip with both seeds
    def r2_category(m):
        d1, d2 = contrast(m, "Tclip", "T", SMILE_POOL), contrast(m, "C", "Tclip", SMILE_POOL)
        if d1["lo"] > 0:
            cat = "partial" if d2["lo"] > 0 else "noise"
        else:
            cat = "competition" if d2["lo"] > 0 else "unresolved"
        return d1, d2, cat

    print("\n== R2 T-clip, both seeds (run-inclusive): D1 = T-clip - T, D2 = C - T-clip")
    for m in ("slope_mediapipe", "cls_mediapipe"):
        d1, d2, cat = r2_category(m)
        rep["R2"][m] = dict(D1=d1, D2=d2, category=cat)
        print(f"   {m:15s} D1 {f(d1, prec(m))}  D2 {f(d2, prec(m))}  (run SD {d1['sd_run']:.4f}, unit SE "
              f"{d1['se_units']:.4f}) -> {cat}")
    gate = {}
    for ch in BROW:
        g = contrast(f"brow_cls_{ch}", "Tclip", "T", BROW_POOL)
        g["passes"] = bool(g["lo"] > GATE_TOL)
        gate[ch] = g
        print(f"   gate brow CLS {ch:5s} T-clip - T {f(g, 3)} (run SD {g['sd_run']:.3f}) -> {'holds' if g['passes'] else 'FAILS'}")
    rep["R2"]["gate"] = gate
    cat, ccat = rep["R2"]["slope_mediapipe"]["category"], rep["R2"]["cls_mediapipe"]["category"]
    out = cat if cat == ccat else "unresolved"
    if out in ("noise", "partial") and not all(g["passes"] for g in gate.values()):
        out = "confounded"
    rep["R2"]["outcome"] = out
    print(f"   -> R2 {out.upper()} (slope {cat}, CLS {ccat})")

    # ---------------------------------------------------------------- R3: the top of the scale
    print("\n== R3 top of the scale, both seeds (run-inclusive): T-clip - T under a constant 1.0, MediaPipe")
    d = contrast("c1_mediapipe", "Tclip", "T", SMILE_POOL)
    half = 0.5 * (seedmean("C", "c1_mediapipe") - seedmean("T", "c1_mediapipe"))
    d["half_gap"] = float(half)
    d["category"] = "restores" if d["lo"] > 0 else ("half excluded" if d["hi"] < half else "inconclusive")
    rep["R3"] = d
    print(f"   T-clip - T {f(d)}; half of C - T there {half:+.4f} -> {d['category'].upper()}")

    # ---------------------------------------------------------------- R4: clip-level brows
    print("\n== R4 clip-level brows, both seeds (run-inclusive): T-clip - T, LibreFace brow ramp r")
    for ch in BROW:
        d = contrast(f"brow_ramp_{ch}", "Tclip", "T", BROW_POOL)
        d["replicated"] = bool(d["lo"] > 0)
        rep["R4"][ch] = d
        tag = (" -> " + ("REPLICATED" if d["replicated"] else "NOT replicated")) if ch == "lower" else " (descriptive)"
        print(f"   brow {ch:5s} {f(d, 3)} (run SD {d['sd_run']:.3f}){tag}")

    # ---------------------------------------------------------------- pooled estimates and the yardstick
    smile_metrics = [f"{k}_{j}" for k in ("slope", "cls", "c1", "c0") for j in D.JUDGES] + ["smile_ramp_mediapipe"]
    brow_metrics = [f"brow_{k}_{ch}" for k in ("cls", "ramp") for ch in BROW]
    print("\n== pooled contrasts (both seeds, run-inclusive)")
    for m in smile_metrics + brow_metrics:
        pool = BROW_POOL if m.startswith("brow") else SMILE_POOL
        pairs = (("Tclip", "T"),) if m.startswith("brow") else (("T", "C"), ("Tclip", "T"), ("Tclip", "C"))
        rep["pooled"][m] = {f"{a}-{b}": contrast(m, a, b, pool) for a, b in pairs}
        print(f"   {m:22s} " + "  ".join(f"{k} {f(v, prec(m))}" for k, v in rep["pooled"][m].items()))

    print("\n== yardstick: seed 142 - seed 42 per arm, pooled run SD, and one run's unit-bootstrap SE")
    for m in smile_metrics + brow_metrics:
        pool = BROW_POOL if m.startswith("brow") else SMILE_POOL
        diffs = {a: R[a][142].value(m) - R[a][42].value(m) for a in pool}
        bi = boot[ref.kind(m)]
        se1 = float(np.nanstd([R["T"][42].value(m, i) for i in bi], ddof=1))
        sd = math.sqrt(run_sd2(m, pool))
        rep["yardstick"][m] = dict(diffs=diffs, sd_run=sd, se_units_one_run=se1)
        print(f"   {m:22s} " + "  ".join(f"{a} {v:+.4f}" for a, v in diffs.items())
              + f"   run SD {sd:.4f}   unit SE {se1:.4f}")

    print("\n== per seed (unit bootstrap)")
    for s in SEEDS:
        rep["per_seed"][s] = {}
        for m in ("slope_mediapipe", "cls_mediapipe", "c1_mediapipe", "c0_mediapipe"):
            rep["per_seed"][s][m] = {f"{a}-{b}": single(m, a, b, s) for a, b in (("T", "C"), ("Tclip", "T"), ("Tclip", "C"))}
            print(f"   seed {s:3d} {m:15s} " + "  ".join(f"{k} {f(v, prec(m))}" for k, v in rep["per_seed"][s][m].items()))
        rep["per_seed"][s]["values"] = {a: {m: R[a][s].value(m) for m in smile_metrics + (brow_metrics if a != "C" else [])} for a in R}

    print(f"\n== OUTCOMES: R1 {rep['R1']['outcome']}; R2 {rep['R2']['outcome']}; R3 {rep['R3']['category']}; "
          f"R4 brow lower {'replicated' if rep['R4']['lower']['replicated'] else 'not replicated'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
