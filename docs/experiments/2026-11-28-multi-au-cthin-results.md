# Multi-AU C-thin: results (November 28, 2026)

Results of the design pre-registered in [2026-11-27 C-thin design](2026-11-27-multi-au-cthin-design.md).
- **Frozen beforehand, but not in git:**
  - the design, the code and `scripts/analyze_multiau_cthin.py` were not committed before scoring;
  - instead, a snapshot (`output/multiau/code_snapshot_2026-11-27/`: the tracked diff, the new files, sha256 of the analysis scripts and the changed modules) was taken at 14:43 on November 27, before training started; the evaluation started at 16:33;
  - before the analysis ran, every hash, the tracked diff and the new files still matched the snapshot.
- **Follow-up:** one check on the training labels, marked *not pre-registered*, was added after the results.

**Outcome: content.**
- **The layout does not reproduce T's smile loss:** f = −0.13 [−0.57, +0.14] on the MediaPipe slope. The CLS check agrees (content), and so do py-feat and LibreFace on both measures.
- **C-thin's smile is C's:**
  - slope C-thin − C: +0.0007 [−0.0008, +0.0022];
  - slope C-thin − T: +0.0060 [+0.0037, +0.0083], three times the run-to-run yardstick (0.0020).
- **The pre-registered consequence:** the layout is not the cause; what T's brow channels carry costs the smile. Next comes the brow training signal, before any representation change.
- **Run-to-run flag:**
  - The point estimate (−0.13) is 0.13 from the content / both boundary at 0, inside the pre-registered 0.38 margin. A second run could land at a small positive f, i.e. "both" with a minor layout share.
  - It is 1.13 from the layout boundary, three times the margin. The layout as the main cause is excluded.

## Runs

| job | what | node | wall time |
|---|---|---|---|
| 829483 | C-thin training, 25k steps, 1 node × 4 H100 | sdumont2nd2053 | 1 h 48 |
| 829485 | `calibration_jitter` + `scaled` on EMA 25k, 2 H100 | sdumont2nd2046 | 1 h 50 |
| 829486 | LibreFace on both manifests | sdumont2nd2059 | 1 min |

- **Training:**
  - The step-1 loss was 0.5186, identical to T and C, so the frames and noise are the same.
  - Steps 50–200 stayed within 0.0003 of C's loss.
- **Coverage:**
  - 990 of 990 `calibration_jitter` samples and 120 of 120 `scaled` samples, scored by all three judges.
  - MediaPipe found no face in one frame in each of C-thin's protocols (C: one in `calibration_jitter`; T: none).
  - The manifests record `layout: thin` and C-thin's EMA-25k checkpoint; the smile commands equal T's and C's.
- **Logs:** no errors.
- **Analysis files,** in `/petrobr/crono/matheus.aidano/e1_multiau/results/`:
  - `cthin_report.json` and `cthin_report.log` (pre-registered);
  - `cthin_posthoc_labels.log`, from `../posthoc_cthin_labels.py` (the follow-up).

## Pre-registered reading

- **Response slope:** the per-unit OLS slope of the detected smile on the commanded level, on `calibration_jitter` (90 units × 11 levels).
- **f** = (C − C-thin) / (C − T).
- **CIs:** 2,000-draw unit bootstraps, with the three arms resampled together.

**Slopes:**

| judge | T | C | C-thin | C-thin − C | C-thin − T | f | category |
|---|---|---|---|---|---|---|---|
| **MediaPipe** | 0.0201 | 0.0254 | 0.0261 | +0.0007 [−0.0008, +0.0022] | +0.0060 [+0.0037, +0.0083] | **−0.13 [−0.57, +0.14]** | **content** |
| py-feat AU12 | 0.411 | 0.463 | 0.481 | +0.018 [−0.011, +0.045] | +0.070 [+0.024, +0.118] | −0.33 [−3.05, +0.32] | content |
| LibreFace AU12 | 0.722 | 0.975 | 0.984 | +0.009 [−0.074, +0.093] | +0.262 [+0.143, +0.385] | −0.04 [−0.62, +0.25] | content |

**Pooled CLS:**

| judge | T | C | C-thin | C-thin − C | f | category |
|---|---|---|---|---|---|---|
| **MediaPipe** | 0.331 | 0.395 | 0.414 | +0.019 [−0.007, +0.043] | **−0.29 [−1.35, +0.08]** | **content** |
| py-feat AU12 | 0.464 | 0.541 | 0.549 | +0.008 [−0.026, +0.042] | −0.10 [−1.26, +0.31] | content |
| LibreFace AU12 | 0.320 | 0.422 | 0.422 | +0.000 [−0.035, +0.038] | −0.00 [−0.60, +0.32] | content |

The primary (MediaPipe slope) and the check (MediaPipe CLS) agree, so the outcome is **content**.

## Also reported (pre-registered, descriptive)

**C-thin has none of T's signature.** T's deficit against C is larger under a constant 1.0 than at the end of a ramp to 1.0. C-thin shows no deficit in either case:

| judge | C-thin − C, ramp end (n 120) | C-thin − C, constant 1.0 (n 90) | T − C, ramp end | T − C, constant 1.0 |
|---|---|---|---|---|
| MediaPipe | +0.0004 [−0.0013, +0.0021] | +0.0008 [−0.0006, +0.0022] | −0.0025 [−0.0047, −0.0002] | −0.0074 [−0.0096, −0.0052] |
| py-feat | +0.009 [−0.013, +0.029] | +0.021 [+0.001, +0.042] | −0.060 [−0.090, −0.029] | −0.095 [−0.128, −0.064] |
| LibreFace | +0.087 [−0.005, +0.182] | +0.073 [−0.017, +0.164] | −0.006 [−0.144, +0.136] | −0.332 [−0.455, −0.208] |

**C-thin follows C's curve over all 11 levels on every judge.** At every level it is within 0.002 (MediaPipe), 0.021 (py-feat) and 0.073 (LibreFace) of C. T − C at c = 1 is −0.007, −0.095 and −0.33 on the same judges. At c = 1 C-thin is slightly above C:

| judge | c = 0: T / C / C-thin | c = 1: T / C / C-thin |
|---|---|---|
| MediaPipe | −0.001 / 0.000 / 0.001 | 0.020 / 0.027 / 0.028 |
| py-feat | 0.310 / 0.321 / 0.324 | 0.716 / 0.811 / 0.832 |
| LibreFace | 0.425 / 0.339 / 0.365 | 1.213 / 1.545 / 1.618 |

**Ramp following (`scaled`, per-unit r):** C-thin sits between C and T on MediaPipe and LibreFace, but no CI excludes 0:

| judge | T | C | C-thin | C-thin − C |
|---|---|---|---|---|
| MediaPipe | 0.780 | 0.704 | 0.742 | +0.037 [−0.008, +0.086] |
| py-feat | 0.834 | 0.793 | 0.799 | +0.005 [−0.047, +0.051] |
| LibreFace | 0.724 | 0.625 | 0.670 | +0.045 [−0.018, +0.104] |

In E1, T followed ramps at least as well as C. Part of that advantage may come from the layout; one run per arm cannot resolve it.

## Follow-up (not pre-registered): is T's command outside the training data?

At inference, T gets a smile command with the brows at rest (≤ 0.04). One version of "content" is that T never saw a high smile with the brows at rest, so it extrapolates there. E1's training labels (`train_e1.json`, 522,680 frames) do not support it:

- **On happy frames, the brow labels do not change with the smile label:**
  - brow raise is 0.14–0.15 in every 0.2-wide smile bin (SD 0.19–0.21);
  - brow lower is 0.06–0.09 (SD 0.10–0.13).
- **Brows at rest are common at a high smile:** of the 67,745 frames with a smile ≥ 0.8, 20,896 (31%) have both brows < 0.05, and 19,766 of those are happy.

So the combination T is commanded is common in training, and this reading is unlikely. It could still be tested at inference by setting T's brows to the happy mean, but the data give no reason to.

**A side finding:**
- **Where the high smiles come from:** 23% of the frames with a smile ≥ 0.8 are not happy: angry 5,966, fear 4,432, sad 3,940 and surprised 1,578. This is consistent with E0's finding that py-feat AU12 fires on non-smiling expressions such as angry.
- **Why it does not explain T:** these frames are in all three arms' data, so they do not explain T against C-thin. They may contribute to C's "no smile" being filled with other emotions' brows (E1 post hoc).

## What this means

- **Pre-registered: content.**
  - C-thin has the same frames, labels and recipe as C, and the smile's input layout of T. Its smile matches C's on every judge, on slope and CLS, under constant commands and at ramp ends.
  - What T has and C-thin lacks is brow labels in channels 1–2 and 4–5, and that is what costs the smile.
- **The input-capacity mechanism is refuted.** The design's candidate was that Adam scales the encoder's progress along the smile with the number of input weights carrying it. But the smile reaches C's level through 128 of the 384 encoder inputs. A redesign does not need per-key input capacity independent of the number of keys.
- **"Content" still covers two readings,** and the next experiment has to separate them (the out-of-data reading is unlikely, per the follow-up):
  1. **Noisy brow labels:**
     - within a clip, the brow labels are mostly noise (lag-1 r 0.08–0.15, 2026-11-22);
     - so in T, the two brow CCL channels, which carry frame-to-frame change, carry mostly noise;
     - the two physical brow channels carry real between-clip levels plus that noise;
     - this may cost the smile through the layers the keys share.
  2. **Brow learning competes with the smile,** whatever the label quality: the same encoder and merge layers have to produce three expressions instead of one.
- **Next (the pre-registered consequence): the brow training signal.**
  - **The arm:** T with denoised brow labels (smoothed in time, or one level per clip), on the same frames and recipe.
  - **How it separates the readings:** if the smile returns to C's level, noise was the cause. If it stays at T's, the cause is competition, which leads back to the representation: how the keys share the encoder.
  - **A second test for free:** it also retests E1's failed brow-lower ramp reading.
  - It needs its own pre-registration.
- **Broader, not tested here:** within happy clips, the smile labels also have a low lag-1 autocorrelation (+0.33, 2026-11-22). The noise is not specific to the brows: it limits every channel's training signal, the main model's included.
