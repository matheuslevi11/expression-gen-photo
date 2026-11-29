"""T-clip: does removing the within-clip brow-label noise give T back its smile?

Pre-registered in docs/experiments/2026-11-28-multi-au-tclip-design.md. Compares three EMA-25k
models on E1's units: T (3 keys, per-frame labels), C (smile only) and T-clip (T with the brow
keys at their clip median on every frame; evaluated with exact brow holds, the input its
training shows), plus T-clip under T's jittered holds as a sensitivity run.

    python scripts/analyze_multiau_tclip.py --t <T dir> --c <C dir> --tclip <T-clip dir> \
        --tclip-jitter <T-clip, jittered holds> --out report.json

Primary: g = (slope_Tclip - slope_T) / (slope_C - slope_T), the per-unit OLS slope of the
MediaPipe smile on the commanded level in `calibration_jitter`, means over the 90 units;
2,000-draw bootstrap over units, the arms resampled together. Category on g's 95% CI: noise
(lower > 0, upper >= 1), partial (inside (0, 1)), competition (lower <= 0, upper < 1),
unresolved (lower <= 0, upper >= 1). The same rule on MediaPipe CLS must agree, else unresolved.
Gate: LibreFace brow CLS (raise and lower calibration) T-clip - T must have CI lower > -0.05 on
both channels; if it fails, a noise or partial outcome becomes "confounded".
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_multiau_e1 as A  # noqa: E402
import analyze_multiau_e1_dose as D  # noqa: E402

N_BOOT, SEED = 2000, 0
PRIMARY = "mediapipe"
GATE_TOL = -0.05            # E1's non-inferiority tolerance
REPLICATE_SLOPE_MP = 0.0020  # |seed 42 - seed 142| of the main model, same units (2026-11-22)
BROW = {"raise": ("raise_calibration_jitter", "raise_scaled", "raise_lf"),
        "lower": ("lower_calibration_jitter", "lower_scaled", "lower_lf")}


def category(lo: float, hi: float) -> str:
    if lo > 0:
        return "noise" if hi >= 1 else "partial"
    return "competition" if hi < 1 else "unresolved"


def recovery(st, sc, sn, idx=None):
    """g over the units in idx (all if None): (Tclip - T) / (C - T) of the unit-mean slopes."""
    if idx is None:
        return (np.nanmean(sn) - np.nanmean(st)) / (np.nanmean(sc) - np.nanmean(st))
    t, c, n = np.nanmean(st[idx], axis=1), np.nanmean(sc[idx], axis=1), np.nanmean(sn[idx], axis=1)
    return (n - t) / (c - t)


def ci(point, draws):
    draws = np.asarray(draws, float)
    draws = draws[np.isfinite(draws)]
    return dict(value=float(point), lo=float(np.percentile(draws, 2.5)), hi=float(np.percentile(draws, 97.5)))


def f4(d):
    return f"{d['value']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"


def delta(d):  # A.boot_*_delta output, first argument minus second
    return f"{d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] (n {d['n']})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t", type=Path, required=True)
    ap.add_argument("--c", type=Path, required=True)
    ap.add_argument("--tclip", type=Path, required=True)
    ap.add_argument("--tclip-jitter", type=Path, default=None, help="T-clip under T's jittered holds (sensitivity)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    arms = {"T": args.t, "C": args.c, "Tclip": args.tclip}
    if args.tclip_jitter:
        arms["Tclip_jit"] = args.tclip_jitter

    cal = {n: D.load(d) for n, d in arms.items()}
    keys, x = cal["T"]["keys"], cal["T"]["x"]
    for n, d in cal.items():
        if d["keys"] != keys or not np.array_equal(d["x"], x):
            raise SystemExit(f"{n}: calibration_jitter units or levels differ from T's")
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, D.N_UNITS, size=(N_BOOT, D.N_UNITS))
    rep = {"primary": {}, "gate": {}, "sensitivity": {}, "slopes": {}, "cls": {}, "signature": {},
           "smile_ramp": {}, "brow_ramp": {}, "leakage": {}, "identity": {}}

    print("== calibration_jitter: response slope (per-unit OLS) and pooled CLS")
    for j in D.JUDGES:
        sl = {n: D.slopes(x, d[j]) for n, d in cal.items()}
        rj = {n: ci(np.nanmean(sl[n]), np.nanmean(sl[n][boot], axis=1)) for n in arms}
        for a, b in (("Tclip", "T"), ("Tclip", "C"), ("T", "C")):
            d = sl[a] - sl[b]
            rj[f"{a}-{b}"] = ci(np.nanmean(d), np.nanmean(d[boot], axis=1))
        for n in [a for a in ("Tclip", "Tclip_jit") if a in arms]:
            g = ci(recovery(sl["T"], sl["C"], sl[n]), recovery(sl["T"], sl["C"], sl[n], boot))
            g["category"] = category(g["lo"], g["hi"])
            rj[f"g_{n}"] = g
        rj["curves"] = {n: [float(v) for v in np.nanmean(d[j], axis=(0, 2))] for n, d in cal.items()}
        rep["slopes"][j] = rj
        allidx = np.arange(D.N_UNITS)
        cpt = {n: D.cls(x, d[j], allidx) for n, d in cal.items()}
        cb = {n: np.array([D.cls(x, d[j], b) for b in boot]) for n, d in cal.items()}
        rc = {n: ci(cpt[n], cb[n]) for n in arms}
        rc["Tclip-T"] = ci(cpt["Tclip"] - cpt["T"], cb["Tclip"] - cb["T"])
        rc["g"] = ci((cpt["Tclip"] - cpt["T"]) / (cpt["C"] - cpt["T"]), (cb["Tclip"] - cb["T"]) / (cb["C"] - cb["T"]))
        rc["g"]["category"] = category(rc["g"]["lo"], rc["g"]["hi"])
        rep["cls"][j] = rc
        print(f"\n-- {j}")
        print("   slope  " + "  ".join(f"{n} {f4(rj[n])}" for n in arms))
        print(f"   Tclip - T {f4(rj['Tclip-T'])}   Tclip - C {f4(rj['Tclip-C'])}   T - C {f4(rj['T-C'])}")
        print(f"   g (slope) {f4(rj['g_Tclip'])} -> {rj['g_Tclip']['category']}")
        if "g_Tclip_jit" in rj:
            print(f"   g (slope, T-clip under T's jittered holds) {f4(rj['g_Tclip_jit'])} -> {rj['g_Tclip_jit']['category']}")
        print("   CLS    " + "  ".join(f"{n} {f4(rc[n])}" for n in arms) + f"   Tclip - T {f4(rc['Tclip-T'])}")
        print(f"   g (CLS)   {f4(rc['g'])} -> {rc['g']['category']}")
        for n in arms:
            print(f"   curve {n:9s} " + " ".join(f"{v:.3f}" for v in rj["curves"][n]))

    # gate: brow level control retained (LibreFace CLS on the brow calibration protocols)
    print("\n== gate: LibreFace brow CLS, T-clip (exact holds) - T (jittered holds)")
    br = {n: {} for n in ("T", "C", "Tclip")}
    for ch, (cal_exp, ramp_exp, m) in BROW.items():
        for n in br:
            br[n][cal_exp] = A.load_experiment(arms[n], cal_exp)
            br[n][ramp_exp] = A.load_experiment(arms[n], ramp_exp)
        d = A.boot_cls_delta(br["Tclip"][cal_exp], br["T"][cal_exp], m, rng)
        d["passes"] = bool(d["lo"] > GATE_TOL)
        rep["gate"][ch] = d
        print(f"   brow {ch:5s}  T-clip {d['t']:+.3f}  T {d['c']:+.3f}  Δ {delta(d)}  -> {'holds' if d['passes'] else 'FAILS'}")
    gate = all(rep["gate"][ch]["passes"] for ch in BROW)

    # signature: the loss under constant commands vs at the end of a ramp (scaled, last frame 1.0)
    print("\n== signature: T-clip - C and T - C at the ramp end vs under a constant 1.0")
    sm = ("T", "C", "Tclip")
    sc = {n: A.load_experiment(arms[n], "scaled") for n in sm}
    cj = {n: A.load_experiment(arms[n], "calibration_jitter") for n in sm}
    ids_s = sorted(set.intersection(*(set(sc[n]) for n in sm)))
    ids_c = sorted(i for i in set.intersection(*(set(cj[n]) for n in sm)) if abs(cj["T"][i]["level"] - 1.0) < 1e-6)
    bs_s = rng.integers(0, len(ids_s), size=(N_BOOT, len(ids_s)))
    bs_c = rng.integers(0, len(ids_c), size=(N_BOOT, len(ids_c)))
    for j, m in D.JUDGES.items():
        rep["signature"][j] = {}
        for a in ("Tclip", "T"):
            e = np.array([sc[a][i][m][-1] - sc["C"][i][m][-1] for i in ids_s])
            k = np.array([np.nanmean(cj[a][i][m]) - np.nanmean(cj["C"][i][m]) for i in ids_c])
            r = dict(ramp_end=ci(np.nanmean(e), np.nanmean(e[bs_s], axis=1)),
                     constant=ci(np.nanmean(k), np.nanmean(k[bs_c], axis=1)))
            rep["signature"][j][f"{a}-C"] = r
            print(f"   {j:9s} {a:5s} - C: ramp end {f4(r['ramp_end'])} (n {len(e)})   constant 1.0 {f4(r['constant'])} (n {len(k)})")

    print("\n== smile ramp r (scaled, per unit)")
    for j, m in D.JUDGES.items():
        r = {n: A.per_unit(sc[n], A.ramp_r("smile", m)) for n in sm}
        rep["smile_ramp"][j] = {n: A.boot_mean(r[n], rng) for n in sm}
        rep["smile_ramp"][j]["Tclip-T"] = d = A.boot_mean_delta(r["Tclip"], r["T"], rng)
        print(f"   {j:9s} " + "  ".join(f"{n} {rep['smile_ramp'][j][n]['mean']:+.3f}" for n in sm) + f"   Tclip - T {delta(d)}")

    print("\n== brow ramp r (LibreFace, per unit; E1 threshold 0.5) and fail rate (r < 0.5)")
    for ch, (_, ramp_exp, m) in BROW.items():
        r = {n: A.per_unit(br[n][ramp_exp], A.ramp_r(ch, m)) for n in br}
        out = {n: A.boot_mean(r[n], rng) for n in br}
        for n in br:
            v = [y for y in r[n].values() if np.isfinite(y)]
            out[n]["fail_rate"] = float(np.mean(np.array(v) < A.RAMP_MIN_R)) if v else math.nan
        out["Tclip-T"] = d = A.boot_mean_delta(r["Tclip"], r["T"], rng)
        rep["brow_ramp"][ch] = out
        print(f"   {ch:5s} " + "  ".join(f"{n} {out[n]['mean']:+.3f} (fail {out[n]['fail_rate']:.2f})" for n in br)
              + f"   Tclip - T {delta(d)}")

    print("\n== leakage: Spearman of the smile command with LibreFace brow raise / lower along `scaled`")
    for m in ("raise_lf", "lower_lf"):
        r = {n: A.per_unit(sc[n], A.ramp_r("smile", m, spearman=True)) for n in sm}
        rep["leakage"][m] = {n: A.boot_mean(r[n], rng) for n in sm}
        rep["leakage"][m]["Tclip-T"] = d = A.boot_mean_delta(r["Tclip"], r["T"], rng)
        print(f"   {m:8s} " + "  ".join(f"{n} {rep['leakage'][m][n]['mean']:+.3f}" for n in sm) + f"   Tclip - T {delta(d)}")

    print("\n== identity: min-adjacent cosine, T-clip - T (a drop > 0.03 with a CI excluding 0 is a trade-off)")
    for exp, units in (("scaled", sc), ("raise_scaled", {n: br[n]["raise_scaled"] for n in br}),
                       ("lower_scaled", {n: br[n]["lower_scaled"] for n in br})):
        d = A.boot_mean_delta(A.per_unit(units["Tclip"], lambda u: u["id_min"]),
                              A.per_unit(units["T"], lambda u: u["id_min"]), rng)
        rep["identity"][exp] = d
        print(f"   {exp:13s} T-clip {d['t']:.3f}  T {d['c']:.3f}  Δ {delta(d)}")

    p = rep["slopes"][PRIMARY]
    cat, cls_cat = p["g_Tclip"]["category"], rep["cls"][PRIMARY]["g"]["category"]
    outcome = cat if cat == cls_cat else "unresolved"
    if outcome in ("noise", "partial") and not gate:
        outcome = "confounded"
    gap = -p["T-C"]["value"]
    rep["primary"] = dict(g=p["g_Tclip"], category=cat, cls_category=cls_cat, gate=gate, outcome=outcome,
                          run_to_run_g=REPLICATE_SLOPE_MP / gap if gap > 0 else math.nan)
    if "g_Tclip_jit" in p:
        rep["sensitivity"] = dict(g=p["g_Tclip_jit"], category=p["g_Tclip_jit"]["category"])
    print(f"\n== PRIMARY ({PRIMARY} slope): g = {f4(p['g_Tclip'])} -> {cat}; CLS check: {cls_cat}; "
          f"gate {'holds' if gate else 'fails'} -> OUTCOME {outcome.upper()}")
    print(f"   one replicate's slope difference is {rep['primary']['run_to_run_g']:.2f} of the T - C gap"
          + (f"; sensitivity (T's holds): {rep['sensitivity']['category']}" if rep["sensitivity"] else ""))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
