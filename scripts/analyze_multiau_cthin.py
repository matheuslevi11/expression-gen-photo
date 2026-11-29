"""C-thin: does the input layout alone reproduce T's smile loss under constant commands?

Pre-registered in docs/experiments/2026-11-27-multi-au-cthin-design.md. Compares three EMA-25k
models on E1's units: T (3 keys), C (smile, broadcast layout) and C-thin (smile, thin layout:
physical channel 0 + CCL channel 0, the other four zero).

    python scripts/analyze_multiau_cthin.py --t <T dir> --c <C dir> --cthin <C-thin dir> --out report.json

Primary: f = (slope_C - slope_Cthin) / (slope_C - slope_T), the per-unit OLS slope of the
MediaPipe smile on the commanded level in `calibration_jitter` (as in the E1 dose-response),
means over the 90 units. 2,000-draw bootstrap over units, the three arms resampled together.
Category: layout (CI lower > 0, upper >= 1), both (CI inside (0, 1)), content (lower <= 0,
upper < 1), unresolved (lower <= 0, upper >= 1).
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
REPLICATE_SLOPE_MP = 0.0020  # |seed 42 - seed 142| of the main model, same units (2026-11-22)


def category(lo: float, hi: float) -> str:
    if lo > 0:
        return "layout" if hi >= 1 else "both"
    return "content" if hi < 1 else "unresolved"


def share(sc, st, sn, idx=None):
    """f over the units in idx (all if None): (C - Cthin) / (C - T) of the unit-mean slopes."""
    if idx is None:
        return (np.nanmean(sc) - np.nanmean(sn)) / (np.nanmean(sc) - np.nanmean(st))
    c, t, n = np.nanmean(sc[idx], axis=1), np.nanmean(st[idx], axis=1), np.nanmean(sn[idx], axis=1)
    return (c - n) / (c - t)


def ci(point, draws):
    draws = np.asarray(draws, float)
    draws = draws[np.isfinite(draws)]
    return dict(value=float(point), lo=float(np.percentile(draws, 2.5)), hi=float(np.percentile(draws, 97.5)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t", type=Path, required=True)
    ap.add_argument("--c", type=Path, required=True)
    ap.add_argument("--cthin", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    arms = {"T": args.t, "C": args.c, "Cthin": args.cthin}

    cal = {n: D.load(d) for n, d in arms.items()}
    keys, x = cal["T"]["keys"], cal["T"]["x"]
    for n, d in cal.items():
        if d["keys"] != keys or not np.array_equal(d["x"], x):
            raise SystemExit(f"{n}: calibration_jitter units or levels differ from T's")
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, D.N_UNITS, size=(N_BOOT, D.N_UNITS))
    rep = {"primary": {}, "slopes": {}, "cls": {}, "signature": {}, "ramp": {}}
    f4 = lambda d: f"{d['value']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"

    print("== calibration_jitter: response slope (per-unit OLS) and pooled CLS")
    for j in D.JUDGES:
        sl = {n: D.slopes(x, d[j]) for n, d in cal.items()}
        rj = {}
        for n in arms:
            rj[n] = ci(np.nanmean(sl[n]), np.nanmean(sl[n][boot], axis=1))
        for a, b in (("Cthin", "C"), ("Cthin", "T"), ("T", "C")):
            d = sl[a] - sl[b]
            rj[f"{a}-{b}"] = ci(np.nanmean(d), np.nanmean(d[boot], axis=1))
        rj["f"] = ci(share(sl["C"], sl["T"], sl["Cthin"]), share(sl["C"], sl["T"], sl["Cthin"], boot))
        rj["f"]["category"] = category(rj["f"]["lo"], rj["f"]["hi"])
        rep["slopes"][j] = rj
        allidx = np.arange(D.N_UNITS)
        cpt = {n: D.cls(x, d[j], allidx) for n, d in cal.items()}
        cb = {n: np.array([D.cls(x, d[j], b) for b in boot]) for n, d in cal.items()}
        rc = {n: ci(cpt[n], cb[n]) for n in arms}
        rc["f"] = ci((cpt["C"] - cpt["Cthin"]) / (cpt["C"] - cpt["T"]), (cb["C"] - cb["Cthin"]) / (cb["C"] - cb["T"]))
        rc["f"]["category"] = category(rc["f"]["lo"], rc["f"]["hi"])
        rc["Cthin-C"] = ci(cpt["Cthin"] - cpt["C"], cb["Cthin"] - cb["C"])
        rep["cls"][j] = rc
        rep["slopes"][j]["curves"] = {n: [float(v) for v in np.nanmean(d[j], axis=(0, 2))] for n, d in cal.items()}
        print(f"\n-- {j}")
        print(f"   slope  T {f4(rj['T'])}  C {f4(rj['C'])}  Cthin {f4(rj['Cthin'])}")
        print(f"   Cthin - C {f4(rj['Cthin-C'])}   Cthin - T {f4(rj['Cthin-T'])}   T - C {f4(rj['T-C'])}")
        print(f"   f (slope) {f4(rj['f'])} -> {rj['f']['category']}")
        print(f"   CLS    T {f4(rc['T'])}  C {f4(rc['C'])}  Cthin {f4(rc['Cthin'])}   Cthin - C {f4(rc['Cthin-C'])}")
        print(f"   f (CLS)   {f4(rc['f'])} -> {rc['f']['category']}")
        for n in arms:
            print(f"   curve {n:6s} " + " ".join(f"{v:.3f}" for v in rep["slopes"][j]["curves"][n]))

    # signature: the loss under constant commands vs at the end of a ramp (scaled, last frame 1.0)
    print("\n== signature: Cthin - C and T - C at the ramp end vs under a constant 1.0")
    sc = {n: A.load_experiment(d, "scaled") for n, d in arms.items()}
    cj = {n: A.load_experiment(d, "calibration_jitter") for n, d in arms.items()}
    ids_s = sorted(set(sc["T"]) & set(sc["C"]) & set(sc["Cthin"]))
    ids_c = sorted(i for i in set(cj["T"]) & set(cj["C"]) & set(cj["Cthin"]) if abs(cj["T"][i]["level"] - 1.0) < 1e-6)
    bs_s = rng.integers(0, len(ids_s), size=(N_BOOT, len(ids_s)))
    bs_c = rng.integers(0, len(ids_c), size=(N_BOOT, len(ids_c)))
    for j, m in D.JUDGES.items():
        rep["signature"][j] = {}
        for a in ("Cthin", "T"):
            e = np.array([sc[a][i][m][-1] - sc["C"][i][m][-1] for i in ids_s])
            k = np.array([np.nanmean(cj[a][i][m]) - np.nanmean(cj["C"][i][m]) for i in ids_c])
            r = dict(ramp_end=ci(np.nanmean(e), np.nanmean(e[bs_s], axis=1)),
                     constant=ci(np.nanmean(k), np.nanmean(k[bs_c], axis=1)))
            rep["signature"][j][f"{a}-C"] = r
            print(f"   {j:9s} {a:5s} - C: ramp end {f4(r['ramp_end'])} (n {len(e)})   constant 1.0 {f4(r['constant'])} (n {len(k)})")

    print("\n== scaled: ramp r (per unit), Cthin vs C")
    for j, m in (("mediapipe", "smile_mp"), ("pyfeat", "smile_pf"), ("libreface", "smile_lf")):
        r = {n: {i: A.corr(u["cmd"]["smile"], u[m]) for i, u in sc[n].items()} for n in arms}
        rep["ramp"][j] = {n: A.boot_mean(r[n], rng) for n in arms}
        rep["ramp"][j]["Cthin-C"] = A.boot_mean_delta(r["Cthin"], r["C"], rng)
        d = rep["ramp"][j]["Cthin-C"]
        print(f"   {j:9s} T {rep['ramp'][j]['T']['mean']:+.3f}  C {rep['ramp'][j]['C']['mean']:+.3f}  "
              f"Cthin {rep['ramp'][j]['Cthin']['mean']:+.3f}   Cthin - C {d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] (n {d['n']})")

    p = rep["slopes"][PRIMARY]
    gap = -p["T-C"]["value"]
    rep["primary"] = dict(f=p["f"], category=p["f"]["category"], cls_category=rep["cls"][PRIMARY]["f"]["category"],
                          run_to_run_f=REPLICATE_SLOPE_MP / gap if gap > 0 else math.nan)
    print(f"\n== PRIMARY ({PRIMARY} slope): f = {f4(p['f'])} -> {p['f']['category'].upper()}"
          f"   (CLS check: {rep['primary']['cls_category']}; one replicate's slope difference is "
          f"{rep['primary']['run_to_run_f']:.2f} of the T - C gap)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
