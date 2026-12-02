# Multi-AU seed replicates: results (December 2, 2026)

Results of the design pre-registered in [2026-11-29 seed replicates design](2026-11-29-multi-au-seeds-design.md).
- **Frozen beforehand:** the design, the configs and `scripts/analyze_multiau_seeds.py` were committed in `ca2b7f0` before any seed-142 sample was generated.
- **Unchanged since:** the analysis code at run time was identical to that commit.
- **One added note,** marked *not pre-registered*.

**Outcomes:**
- **R1, replicated.** E1's smile loss reappears at seed 142, smaller (seed 42 in parentheses):
  - MediaPipe CLS T − C: −0.047 [−0.087, −0.007] (−0.064);
  - smile under a constant 1.0: −0.0044 [−0.0063, −0.0024] (−0.0074).
  - The CLS lower bound is again past E1's −0.05 tolerance, so E1's reading 4 fails at both seeds.
- **R2, unresolved,** as the design expected.
  - T-clip − T on the MediaPipe slope is +0.0001 [−0.0041, +0.0044]: +0.0021 at seed 42 and −0.0019 at seed 142.
  - T-clip's seed-42 slope gain was run-to-run variation.
  - Per the pre-registration, this is below what the design resolves and is not pursued further.
- **R3, inconclusive** by a narrow margin.
  - T-clip − T under a constant 1.0 is −0.0007 [−0.0048, +0.0033]; half the T − C gap there is 0.0030.
  - The two seeds agree: −0.0008 and −0.0007.
- **R4, not replicated.**
  - T-clip − T on brow-lower ramp r is +0.12 [−0.08, +0.33]: +0.19 at seed 42 and +0.06 at seed 142.
  - T's own brow-lower ramp r moved from 0.20 to 0.33 between seeds.
  - Per the pre-registration, clip-level brow labels stay an option, not the default.

**What holds across runs is the top of the scale.**
- **At a constant 1.0, T − C excludes 0 on all three judges** with the run-inclusive CIs.
- **The slope and CLS gaps do not,** once run-to-run variation is counted. At c = 0 there is no gap.

## Runs

| job | what | node | wall time |
|---|---|---|---|
| 834383 / 834384 / 834385 | training T / C / T-clip, seed 142, 1 node × 4 H100 each | sdumont2nd2048 / 2052 / 2053 | 1 h 56 / 1 h 49 / 1 h 58 |
| 834386 / 834387 | T: calibration protocols (3 H100) / ramp protocols (3 H100) | 2048 / 2053 | 2 h 44 / 21 min |
| 834388 | C: `calibration_jitter` + `scaled` (2 H100) | 2052 | 1 h 54 |
| 834389 / 834390 | T-clip: calibration protocols / ramp protocols (3 H100 each) | 2053 / 2052 | 2 h 40 / 21 min |
| 834391 | LibreFace on the 14 manifests | 2048 | 8 min |

- **Logs:** no errors in any job.
- **Coverage:** every manifest is fully scored by all three judges. MediaPipe found no face in one frame (C, `scaled`).
- **Commands:** every manifest's unit ids and commands equal its seed-42 counterpart's. T-clip has exact brow holds and T and C jittered ones, as at seed 42.
- **Within seed 142, the arms share frames and noise:** the step-50 loss is 0.0018 in all three.
- **Analysis files,** in `/petrobr/crono/matheus.aidano/e1_multiau/results/`:
  - `seeds_report.json` and `seeds_report.log`;
  - `seeds_submit.log`, from `../submit_seeds_eval.sh`.

## Per-run values (MediaPipe unless stated; seed 42 / seed 142)

| metric | T | C | T-clip |
|---|---|---|---|
| slope | 0.0201 / 0.0236 | 0.0254 / 0.0249 | 0.0222 / 0.0217 |
| CLS | 0.331 / 0.388 | 0.395 / 0.435 | 0.362 / 0.345 |
| smile at constant 1.0 | 0.0195 / 0.0218 | 0.0270 / 0.0262 | 0.0188 / 0.0211 |
| smile at constant 0 | −0.0012 / −0.0011 | 0.0005 / 0.0004 | −0.0035 / −0.0012 |
| smile at constant 1.0, py-feat | 0.716 / 0.730 | 0.811 / 0.783 | 0.696 / 0.703 |
| smile at constant 1.0, LibreFace | 1.213 / 1.390 | 1.545 / 1.504 | 1.272 / 1.239 |
| smile ramp r (`scaled`) | 0.780 / 0.761 | 0.704 / 0.774 | 0.774 / 0.777 |
| brow CLS raise / lower (LibreFace) | 0.377 / 0.362, 0.232 / 0.301 | — | 0.338 / 0.390, 0.201 / 0.284 |
| brow ramp r raise / lower (LibreFace) | 0.566 / 0.534, 0.201 / 0.326 | — | 0.635 / 0.586, 0.389 / 0.382 |

## Pre-registered readings

**R1** (seed 142 only, unit bootstrap; T − C):

| measure | seed 142 | seed 42 | rule: upper < 0 |
|---|---|---|---|
| MediaPipe CLS | −0.047 [−0.087, −0.007] | −0.064 [−0.106, −0.023] | replicated |
| MediaPipe smile under a constant 1.0 | −0.0044 [−0.0063, −0.0024] | −0.0074 [−0.0097, −0.0053] | replicated |

**R2** (both seeds, run-inclusive; Welch–Satterthwaite df ≈ 4):

| measure | D1 = T-clip − T | D2 = C − T-clip | category |
|---|---|---|---|
| MediaPipe slope | +0.0001 [−0.0041, +0.0044] | +0.0032 [−0.0010, +0.0074] | unresolved |
| MediaPipe CLS | −0.005 [−0.092, +0.081] | +0.061 [−0.024, +0.146] | unresolved |

The gate fails, though that no longer matters:

| channel | brow CLS, T-clip − T |
|---|---|
| raise | −0.005 [−0.093, +0.082] |
| lower | −0.024 [−0.237, +0.189] |

**R3:** T-clip − T under a constant 1.0 (MediaPipe) is −0.0007 [−0.0048, +0.0033]. Half of C − T there is 0.0030, and the upper bound sits 0.0003 above it, so the reading is **inconclusive**.

**R4:**

| channel | brow ramp r, T-clip − T | category |
|---|---|---|
| brow lower | +0.122 [−0.082, +0.327] | **not replicated** |
| brow raise (descriptive) | +0.060 [−0.038, +0.159] | — |

## Also reported (pre-registered, descriptive)

**Pooled contrasts** (both seeds, run-inclusive):

| measure | T − C | T-clip − T | T-clip − C |
|---|---|---|---|
| MediaPipe slope | −0.0033 [−0.0075, +0.0008] | +0.0001 [−0.0041, +0.0044] | −0.0032 [−0.0074, +0.0010] |
| MediaPipe CLS | −0.056 [−0.140, +0.029] | −0.005 [−0.092, +0.081] | −0.061 [−0.146, +0.024] |
| **MediaPipe, constant 1.0** | **−0.0059 [−0.0099, −0.0020]** | −0.0007 [−0.0048, +0.0033] | **−0.0067 [−0.0106, −0.0028]** |
| **py-feat, constant 1.0** | **−0.074 [−0.114, −0.034]** | −0.023 [−0.062, +0.015] | **−0.097 [−0.138, −0.057]** |
| **LibreFace, constant 1.0** | **−0.223 [−0.442, −0.003]** | −0.046 [−0.273, +0.180] | **−0.269 [−0.489, −0.049]** |
| MediaPipe, constant 0 | −0.0016 [−0.0045, +0.0012] | −0.0012 [−0.0040, +0.0017] | −0.0028 [−0.0057, +0.0000] |
| smile ramp r (MediaPipe) | +0.031 [−0.054, +0.116] | +0.005 [−0.082, +0.092] | +0.036 [−0.049, +0.122] |

- **Robust:** the smile deficit at the top of the scale, of T and of T-clip against C.
- **Not robust:** the gaps on slope and CLS, the bottom of the scale, and T's ramp advantage over C.

**Yardstick:** the run-to-run SD per run, pooled over the arms, against one run's unit-bootstrap SE.

| metric | seed 142 − 42 per arm (T / C / T-clip) | run SD | unit SE (one run) |
|---|---|---|---|
| MediaPipe slope | +0.0034 / −0.0005 / −0.0005 | 0.0014 | 0.0011 |
| MediaPipe CLS | +0.057 / +0.040 / −0.017 | 0.029 | 0.024 |
| MediaPipe, constant 1.0 | +0.0023 / −0.0007 / +0.0023 | 0.0013 | 0.0020 |
| MediaPipe, constant 0 | +0.0001 / −0.0001 / +0.0024 | 0.0010 | 0.0017 |
| py-feat slope | +0.020 / −0.031 / −0.027 | 0.019 | 0.025 |
| py-feat, constant 1.0 | +0.014 / −0.029 / +0.006 | 0.013 | 0.020 |
| LibreFace slope | +0.249 / +0.021 / −0.049 | 0.104 | 0.077 |
| LibreFace, constant 1.0 | +0.177 / −0.041 / −0.033 | 0.075 | 0.075 |
| smile ramp r (MediaPipe) | −0.019 / +0.069 / +0.003 | 0.029 | 0.027 |
| brow CLS raise / lower | −0.015 / —, +0.069 / — ; T-clip +0.052, +0.083 | 0.027 / 0.054 | 0.030 / 0.028 |
| brow ramp r raise / lower | T −0.032, +0.125; T-clip −0.049, −0.006 | 0.029 / 0.063 | 0.041 / 0.052 |

**How large run variation is:**
- **It is about the size of the unit-bootstrap error, or larger.** So a difference between two single runs has a run-only SD of √2 × the run SD, which the unit bootstrap does not see.
- **MediaPipe slope:** 0.0014 here, the same as the main model's replicate gave (0.0020 / √2).

## Note (not pre-registered): shared seed effects

The run-inclusive variance assumes run effects independent across arms. Within a seed, though, the arms share frames, diffusion noise and initialization, so their seed effects can move together.
- **At a constant 1.0 on MediaPipe:** T and T-clip both rise by +0.0023 from seed 42 to 142, while C falls by 0.0007.
- **If shared effects are real,** the pooled run variance overstates the uncertainty of within-seed contrasts, which makes R2 and R3 conservative.
- **Two seeds cannot estimate that correlation.** The per-seed contrasts are the plainer evidence: T-clip − T at a constant 1.0 is −0.0008 and −0.0007.

## What this means

- **E1's smile loss is real, and it lies at the top of the scale.**
  - Under a constant 1.0, T falls short of C at both seeds and on all three judges. The run-inclusive CIs exclude 0: MediaPipe −0.0059, py-feat −0.074, LibreFace −0.22.
  - The slope and CLS gaps also replicate at seed 142 alone, on CLS, but not once run variation is counted.
  - Readings aimed at this loss should use the constant-1.0 level.
- **T-clip's two seed-42 findings were run-to-run variation:**
  - its slope gain (+0.0021, then −0.0019);
  - its brow-lower ramp gain (+0.19, then +0.06).
  - T-clip does not change the top-of-scale deficit at either seed (−0.0008, −0.0007).
  - **Clip-level brow labels neither help nor hurt measurably,** so they remain an option.
- **Earlier single-run entries, against the yardstick:**
  - **C-thin (2026-11-28):** its slope-based f used E1's seed-42 T − C slope gap (−0.0053). The pooled gap is −0.0033 with a CI that includes 0. The conclusion holds where the loss is robust: at a constant 1.0, C-thin (0.028) is next to both C runs (0.027, 0.026) and above both T runs (0.020, 0.022), with gaps 5 to 6.5 times the run SD.
  - **Dose–response (2026-11-22):** its per-checkpoint T − C gaps come from one run pair. At 25k, seed 142's slope gap is −0.0014 against seed 42's −0.0053, so the details of that trajectory (closing at 15k–20k, reopening at 25k) may be specific to that pair.
- **Next (the pre-registered consequence of R1 replicated): the competition test.**
  - **The arm:** T with each clip's brow labels taken from a random other training clip.
  - **The primary reading:** the constant-1.0 smile.
  - **Sizing with this yardstick:**
    - MediaPipe run SD at a constant 1.0 is 0.0013, against a T − C gap of 0.0059;
    - with the arm at two seeds, a contrast of 0.006 against T has SE about 0.0016 (run SD 0.0013 plus unit SE about 0.001), comfortably resolvable;
    - with one seed, SE is about 0.0019.
