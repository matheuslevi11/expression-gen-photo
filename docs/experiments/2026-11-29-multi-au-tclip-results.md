# Multi-AU T-clip: results (November 29, 2026)

> **Correction notice (December 2, 2026):** two findings below did not replicate with a second training seed; see [`2026-12-02-multi-au-seeds-results.md`](2026-12-02-multi-au-seeds-results.md).
> - **T-clip's MediaPipe slope gain** over T is +0.0021 here but −0.0019 at seed 142. Pooled with run variation, it is +0.0001 [−0.0041, +0.0044].
> - **The brow-lower ramp gain** is +0.19 here but +0.06 at seed 142. Pooled, it is +0.12 [−0.08, +0.33].
>
> Both were run-to-run variation. So "clip-level brow labels help the brows" is withdrawn: they stay an option, not the default.
>
> What holds is that T-clip leaves the top-of-scale smile deficit unchanged (constant 1.0: −0.0008 here, −0.0007 at seed 142). The measurements below remain valid for this run.

Results of the design pre-registered in [2026-11-28 T-clip design](2026-11-28-multi-au-tclip-design.md).

**How the pre-registration was frozen:**
- **Not in git:** the design, the code and `scripts/analyze_multiau_tclip.py` were not committed before scoring.
- **A hashed snapshot instead:** `output/multiau/code_snapshot_2026-11-28/` (the tracked diff, the new files, sha256 of the analysis scripts, the changed modules and the design) was taken at 22:36 on November 28. The evaluation started at 00:28 on November 29.
- **Checked before the analysis:** every hash, the tracked diff and the new files still matched.

**Follow-up:** one check, marked *not pre-registered*, was added after the results.

**Outcome: unresolved** by the pre-registered rule.

| | g | category |
|---|---|---|
| **primary** (MediaPipe slope) | 0.39 [0.06, 0.75] | partial |
| **check** (MediaPipe CLS) | 0.49 [−0.01, 1.21] | unresolved: its CI touches 0 |

- **The two categories differ,** which makes the outcome unresolved.
- **The gate fails as well:** T-clip's LibreFace brow CLS is 0.03–0.04 below T's, with CI lower bounds of −0.080 and −0.073, past −0.05. With agreeing categories, the outcome would have been "confounded".
- **The pre-registered consequence:** a second training seed of T-clip, and of T if needed, before deciding.
- **Run-to-run:**
  - g is 0.39 from 0, just outside the 0.38 flag margin;
  - in slope units, T-clip − T (+0.0021) is the size of the main model's seed-replicate difference (0.0020).

**What the descriptive results add:**
- **The top of the scale is unchanged:** T-clip does not recover T's smile amplitude at the top, the deficit E1 found. Under a constant 1.0, its deficit against C is as large as T's on all three judges.
- **The slope gain is lower down:** on MediaPipe it comes from a lower smile at c = 0 and c = 0.5 (follow-up).
- **Against the prediction, the brows improved:** clip-level brow labels raised brow-lower ramp following from 0.20 to 0.39 (CI excludes 0).

## Runs

| job | what | node | wall time |
|---|---|---|---|
| 832620 / 832636 | smoke: training (8 steps) / evaluation (3 units × 2 protocols) | sdumont2nd2044 | 3 min / 1 min |
| 832638 | T-clip training, 25k steps, 1 node × 4 H100 | sdumont2nd2045 | 1 h 57 |
| 832679 | `calibration_jitter`, `raise_calibration_jitter`, `lower_calibration_jitter`, exact holds, 3 H100 | sdumont2nd2045 | 2 h 45 |
| 832680 | `scaled`, `raise_scaled`, `lower_scaled`, exact holds, 3 H100 | sdumont2nd2048 | 20 min |
| 832681 | `calibration_jitter` with T's jittered holds (sensitivity), 1 H100 | sdumont2nd2052 | 2 h 09 |
| 832682 → 834309 | LibreFace on the seven manifests | sdumont2nd2048 | 5 min |

- **LibreFace was rerun:**
  - 832682 failed at start: the submission script did not pass `WEIGHTS` (LibreFace's weights directory).
  - It was resubmitted unchanged otherwise as 834309 (48 processes × 2 threads, as for C-thin), before any analysis.
- **Coverage:**
  - all seven directories are fully scored by all three judges (990 units per calibration protocol, 120 per ramp protocol);
  - MediaPipe found no face in one frame (`lower_scaled`).
- **Commands, as designed:**
  - **Unit ids and smile commands:** equal to T's in every manifest.
  - **Exact-hold manifests:** the brows are exactly constant outside the brow ramps.
  - **Sensitivity manifests:** the brow commands are T's.
- **Training:** the step-1 loss equals T's, and the training log has no errors.
- **Analysis files,** in `/petrobr/crono/matheus.aidano/e1_multiau/results/`:
  - `tclip_report.json` and `tclip_report.log` (pre-registered);
  - `tclip_posthoc.log`, from `../posthoc_tclip.py` (the follow-up);
  - `tclip_submit.log`, from `../submit_tclip_eval.sh`.

## Pre-registered reading

- **Response slope:** the per-unit OLS slope of the detected smile on the commanded level, on `calibration_jitter` (90 units × 11 levels).
- **g** = (T-clip − T) / (C − T).
- **CIs:** 2,000-draw unit bootstraps, with the arms resampled together.
- **T-clip (jit):** the sensitivity run, i.e. T-clip under T's jittered brow holds.

**Slopes:**

| judge | T | C | T-clip | T-clip (jit) | T-clip − T | g | g (jit) |
|---|---|---|---|---|---|---|---|
| **MediaPipe** | 0.0201 | 0.0254 | 0.0222 | 0.0224 | +0.0021 [+0.0002, +0.0039] | **0.39 [0.06, 0.75] partial** | 0.42 [0.11, 0.80] partial |
| py-feat AU12 | 0.411 | 0.463 | 0.422 | 0.427 | +0.011 [−0.031, +0.052] | 0.21 [−1.35, 1.61] unresolved | 0.30 [−1.00, 1.83] unresolved |
| LibreFace AU12 | 0.722 | 0.975 | 0.846 | 0.830 | +0.124 [+0.008, +0.252] | 0.49 [0.05, 1.10] noise | 0.43 [−0.00, 1.03] unresolved |

**Pooled CLS:**

| judge | T | C | T-clip | T-clip (jit) | T-clip − T | g |
|---|---|---|---|---|---|---|
| **MediaPipe** | 0.331 | 0.395 | 0.362 | 0.363 | +0.031 [+0.000, +0.066] | **0.49 [−0.01, 1.21] unresolved** |
| py-feat AU12 | 0.464 | 0.541 | 0.463 | 0.467 | −0.001 [−0.050, +0.048] | −0.01 [−1.15, 0.61] competition |
| LibreFace AU12 | 0.320 | 0.422 | 0.391 | 0.379 | +0.071 [+0.019, +0.125] | 0.69 [0.23, 1.71] noise |

**Gate (LibreFace brow CLS; T-clip with exact holds, T with jittered holds):**

| channel | T-clip | T | T-clip − T | rule: lower > −0.05 |
|---|---|---|---|---|
| brow raise | 0.338 | 0.377 | −0.039 [−0.080, +0.002] | fails |
| brow lower | 0.201 | 0.232 | −0.031 [−0.073, +0.008] | fails |

**The outcome:**
- **Primary:** partial.
- **Check:** unresolved.
- **So the outcome is unresolved.** The gate fails too, which would have made a partial or noise outcome "confounded".
- **Sensitivity:** with T's own brow commands, T-clip gives the same slope category (partial) and nearly the same g. The exact holds do not drive the result.

## Also reported (pre-registered, descriptive)

**T's signature remains in T-clip.** That signature is a deficit against C that is larger under a constant 1.0 than at the ramp end:

| judge | T-clip − C, ramp end (n 120) | T-clip − C, constant 1.0 (n 90) | T − C, ramp end | T − C, constant 1.0 |
|---|---|---|---|---|
| MediaPipe | −0.0051 [−0.0074, −0.0028] | −0.0082 [−0.0103, −0.0060] | −0.0025 [−0.0046, −0.0003] | −0.0074 [−0.0095, −0.0051] |
| py-feat | −0.085 [−0.121, −0.052] | −0.115 [−0.152, −0.082] | −0.060 [−0.090, −0.030] | −0.095 [−0.129, −0.064] |
| LibreFace | −0.011 [−0.148, +0.125] | −0.273 [−0.401, −0.150] | −0.006 [−0.150, +0.133] | −0.332 [−0.455, −0.214] |

**Curve ends** (mean detected smile):

| judge | c = 0: T / C / T-clip | c = 1: T / C / T-clip |
|---|---|---|
| MediaPipe | −0.001 / 0.000 / −0.004 | 0.020 / 0.027 / 0.019 |
| py-feat | 0.310 / 0.321 / 0.284 | 0.716 / 0.811 / 0.696 |
| LibreFace | 0.425 / 0.339 / 0.370 | 1.213 / 1.545 / 1.272 |

At every level, the sensitivity run's curve is within 0.001 (MediaPipe), 0.023 (py-feat) and 0.015 (LibreFace) of T-clip's.

**Smile ramp r (`scaled`):** T-clip is no better than T, and lower on py-feat.

| judge | T | C | T-clip | T-clip − T |
|---|---|---|---|---|
| MediaPipe | 0.780 | 0.704 | 0.774 | −0.006 [−0.037, +0.023] |
| py-feat | 0.834 | 0.793 | 0.784 | −0.050 [−0.083, −0.018] |
| LibreFace | 0.724 | 0.625 | 0.703 | −0.021 [−0.068, +0.027] |

**Brow ramp following (LibreFace; E1's threshold is 0.5):** better than T, against the design's prediction. T-clip never sees a graded brow change within a clip, only the step of a bridge.

| channel | T (fail rate) | C (fail rate) | T-clip (fail rate) | T-clip − T |
|---|---|---|---|---|
| brow raise (`raise_scaled`) | 0.566 (0.28) | 0.119 (0.70) | 0.635 (0.23) | +0.069 [−0.032, +0.169] |
| brow lower (`lower_scaled`) | 0.201 (0.60) | 0.006 (0.76) | **0.389** (0.41) | **+0.188 [+0.081, +0.301]** |

Brow lower is still below 0.5.

**Leakage** (Spearman of the smile command with LibreFace brows along `scaled`):

| brow | T | C | T-clip | T-clip − T |
|---|---|---|---|---|
| raise | 0.460 | 0.441 | 0.389 | −0.071 [−0.165, +0.015] |
| lower | 0.199 | 0.080 | 0.129 | −0.070 [−0.171, +0.028] |

**Identity** (min-adjacent cosine), T-clip − T, with no trade-off:

| protocol | T-clip − T |
|---|---|
| `scaled` | +0.008 [+0.001, +0.016] (n 119) |
| `raise_scaled` | +0.010 [−0.004, +0.024] |
| `lower_scaled` | +0.006 [−0.006, +0.019] |

## Follow-up (not pre-registered): where on the scale the slope changes

The per-level difference is the mean detected smile at a commanded level (90 units, unit bootstrap); the range is the value at c = 1 minus the value at c = 0. Script: `/petrobr/crono/matheus.aidano/e1_multiau/posthoc_tclip.py`.

| judge | comparison | c = 0 | c = 0.5 | c = 1 | range |
|---|---|---|---|---|---|
| MediaPipe | T-clip − T | −0.0023 [−0.0036, −0.0010] | −0.0030 [−0.0044, −0.0017] | −0.0008 [−0.0020, +0.0005] | +0.0015 [−0.0001, +0.0030] |
| MediaPipe | T-clip − C | −0.0040 [−0.0059, −0.0021] | −0.0038 [−0.0056, −0.0019] | −0.0082 [−0.0104, −0.0062] | −0.0042 [−0.0065, −0.0018] |
| MediaPipe | T − C | −0.0017 [−0.0036, +0.0003] | −0.0007 [−0.0025, +0.0011] | −0.0074 [−0.0097, −0.0053] | −0.0057 [−0.0082, −0.0033] |
| py-feat | T-clip − T | −0.026 [−0.055, +0.002] | −0.047 [−0.078, −0.018] | −0.019 [−0.042, +0.005] | +0.006 [−0.030, +0.040] |
| LibreFace | T-clip − T | −0.056 [−0.113, +0.002] | −0.052 [−0.115, +0.019] | +0.059 [−0.027, +0.147] | +0.114 [+0.008, +0.224] |
| LibreFace | T-clip − C | +0.031 [−0.032, +0.099] | +0.027 [−0.071, +0.123] | −0.273 [−0.395, −0.148] | −0.304 [−0.440, −0.175] |

The sensitivity run gives the same pattern (log).

- **On MediaPipe, T-clip's smile is below T's at c = 0 and c = 0.5, and equal at c = 1.** The slope gain behind g comes from the lower and middle part of the scale, not from a bigger smile at the top.
- **On py-feat, T-clip is lower than T at every level,** most clearly at c = 0.5, and its range is unchanged.
- **On LibreFace, the range widens** (+0.11): a lower floor, and a top that rises (+0.06) but with a CI that includes 0.
- **On every judge, the deficit against C at c = 1 is about T's.** That deficit is E1's smile loss.

## What this means

- **Pre-registered: unresolved.** The slope reads partial, CLS cannot exclude 0, and the gate fails narrowly. The planned next step is a second training seed of T-clip, and of T if needed.
- **E1's smile loss is the amplitude at the top of the scale, and clean brow labels do not repair it** (one run per arm):
  - under a constant 1.0, T-clip's deficit against C is as large as T's on MediaPipe and py-feat (T-clip − T at c = 1: −0.0008 and −0.019, CIs including 0);
  - on LibreFace it is about 0.06 smaller (T-clip − T +0.06, CI including 0);
  - whatever part of the slope a second seed might confirm lies lower on the scale;
  - so within-clip brow-label noise is at most a minor part of the top-of-scale loss.
- **Remaining candidates:**
  - **Excluded so far:** training length (2026-11-22), the input layout (2026-11-28) and, for the top of the scale, the within-clip brow noise.
  - **Remaining "content" reading:** competition. Learning to produce brows from the conditioning costs the smile's absolute-level response in the layers the keys share.
  - **Not tested directly yet:** no arm here removes the brow information while keeping the brow inputs.
- **Clip-level brow labels help the brows:**
  - brow-lower ramp following rises from 0.20 to 0.39, and brow raise from 0.57 to 0.64 (n.s.);
  - leakage falls by about 0.07 (n.s.), and identity rises slightly;
  - brow CLS falls by about 0.03–0.04.
  - **What that implies:** per-frame brow labels were hurting brow control, as finding 3 (2026-11-22) suggested. This bears on the multi-AU line's label choice independently of the smile question.
- **Run-to-run variation is now the binding limit.** Every multi-AU comparison since E1 rests on one run per arm, and borrows the main model's seed replicate as the yardstick. The effects in this entry are of that size: the T-clip − T slope difference is +0.0021, against a replicate difference of 0.0020.
