# Multi-AU C-thin: design (November 27, 2026)

**Question:** is T's smile loss under constant commands caused by the **input layout**, or by **what the brow channels carry**?
- **The layout difference:** in T, the smile gets 1 of the 3 physical channels and 1 of the 3 CCL channels. In C, it gets all six.
- **The arm:** C-thin trains C with T's layout for the smile and nothing in the other four channels.

The answer decides where the redesign agreed on 2026-11-22 should start.

## Background: mechanism checks (November 22, not pre-registered)

These checks followed the [dose–response results](2026-11-22-multi-au-e1-dose-response-results.md). Script: `/petrobr/crono/matheus.aidano/e1_multiau/posthoc_mechanism.py`; output: `results/mechanism.log` in the same folder.

**1. T's loss sits in the absolute-level path.** The two halves of the conditioning carry different information:
- **The CCL channels** carry the difference between the CLIP embeddings of consecutive frames' prompts (`build_ccl_embedding`), i.e. change, never level.
- **The physical channel**, a spatially uniform scalar, is the only path for absolute level.

So a ramp exercises both paths, and a constant command only the physical one. T − C (EMA 25k, mean [unit-bootstrap 95% CI]):

| judge | at the end of a ramp to 1.0 (`scaled`, n 120) | under a constant 1.0 (`calibration_jitter`, n 90) |
|---|---|---|
| MediaPipe | −0.002 [−0.005, −0.000] | −0.007 [−0.010, −0.005] |
| py-feat AU12 | −0.060 [−0.089, −0.030] | −0.095 [−0.130, −0.064] |
| LibreFace AU12 | −0.006 [−0.145, +0.133] | −0.332 [−0.452, −0.206] |

When the change arrives through the CCL, T reaches C's smile, and on LibreFace the difference vanishes.

**Candidate mechanism (layout):**
- In C, the smile fills all six input channels. After the 8× pixel unshuffle, that is 384 of the encoder's 384 inputs; in T it is 128.
- With Adam, each weight's step is about the learning rate regardless of its gradient. So the number of weights that carry a signal scales how fast the encoder can change its response to it, and C has three times T's along the smile.
- That fits the dose–response: T stopped gaining in the low-LR tail of the cosine schedule while C kept gaining.

**Alternative (content):** what T's brow channels carry could cost the smile. Candidates are noisy brow labels on happy clips, or capacity spent on the brows.

**2. The CCL map is not an image.** The 128 × 768 difference matrix is reshaped to 256 × 384. Token positions 77–127 are zero padding and fill the bottom 40% of the map, where the mouth is (rows ~150–175 of the 256-row frame). No effect of this has been measured. It is a property of the inherited design, not something C-thin tests.

**3. In MEAD, within-clip label variation is mostly noise for the brows.** The table shows the lag-1 autocorrelation of each label between consecutive sampled frames (every 4th video frame, about 0.13 s apart), the mean within-clip SD, and the SD of clip means:

| channel / emotion | lag-1 r | within-clip SD | SD of clip means |
|---|---|---|---|
| smile / happy | +0.33 | 0.195 | 0.185 |
| brow raise / surprised | +0.15 | 0.091 | 0.177 |
| brow raise / fear | +0.14 | 0.089 | 0.232 |
| brow lower / angry | +0.13 | 0.140 | 0.227 |
| brow lower / sad | +0.08 | 0.130 | 0.221 |

An expression measured at this rate should be strongly autocorrelated. Ramps built by sorting one clip's frames therefore order mostly detector and speech noise for the brows, and the real intensity variation lies between clips. This bears on E1's weak brow-lower ramps (r 0.20), but C-thin does not test it; it is for a later step.

## Arm

| | T (E1) | C (E1) | **C-thin (new)** |
|---|---|---|---|
| keys | smile, brow raise, brow lower | smile | smile |
| physical channels | one key each | the smile in all 3 | the smile in channel 0, channels 1–2 zero |
| CCL channels | one per key | the smile's CCL in all 3 | the smile's CCL in channel 3, channels 4–5 zero |

- **Everything else is C's:** data (`train_e1.json`), frames, labels, recipe (25k steps, cosine LR 1e-4 → 0, EMA 0.999, 1 node × 4 H100, seed 42) and checkpoints every 2.5k.
- **Config:** `configs/train_genphoto/expression_multiau_cthin.yaml`, which is `expression_multiau_c.yaml` plus `conditioning_layout: "thin"` and its own output dir.
- **Primary checkpoint:** EMA 25k.
- **T and C are E1's EMA-25k models,** not retrained.

**Code:**
- `build_conditioning(layout=...)`, `ExpressionMEAD(conditioning_layout=...)`, and the inference and batch-eval paths read `conditioning_layout` from the config.
- The default, `broadcast`, leaves every earlier model unchanged. Against `fea0aea`'s dataset module, 300 training draws and 36 validation clips (with and without fixed targets) are identical (`/petrobr/crono/matheus.aidano/e1_multiau/checks/check_equivalence.py`).
- 24 tests pass. The three new ones check:
  - the thin layout's channels;
  - that a thin layout is rejected with 3 keys;
  - that C-thin sees C's frames and labels, with embeddings equal on channels 0 and 3 and zero elsewhere.

## Predictions

- **Layout:** C-thin's smile under constant commands falls toward T's, with T's signature: a deficit against C that is larger under constants than at the ramp end.
- **Content:** C-thin behaves like C.
- **Both:** in between.

## Pre-registered evaluation

**Protocols:** `calibration_jitter` (prompts 10–39 × seeds 48–50, 90 units × 11 levels) and `scaled` (40 prompts × seeds 48–50, 120 units), on E1's units.
- C-thin receives C's smile lists, so the commands and initial noise are identical to T's and C's.
- Judges: MediaPipe (primary), py-feat AU12, LibreFace AU12.

**Primary reading:** f = (slope_C − slope_Cthin) / (slope_C − slope_T), on MediaPipe `calibration_jitter`.
- **Meaning:** the share of T's constant-command gap that the layout alone reproduces.
- **Slope:** the per-unit OLS slope of the detected smile on the commanded level, averaged over the 90 units, as in the dose–response.
- **CI:** 2,000-draw bootstrap over units; T, C and C-thin are resampled together.

| category | rule on f's 95% CI | meaning |
|---|---|---|
| **layout** | lower > 0, upper ≥ 1 | the layout reproduces the gap; no evidence the brow content adds to it |
| **both** | inside (0, 1) | the layout reproduces part of the gap |
| **content** | lower ≤ 0, upper < 1 | the layout does not reproduce the gap |
| **unresolved** | lower ≤ 0, upper ≥ 1 | — |

**Check:** the same rule on the MediaPipe CLS version of f. If the two categories differ, the outcome is **unresolved**.

**Run-to-run caveat:** there is one training run per arm.
- The main model's seed replicate differs by 0.0020 in MediaPipe slope, 0.38 of the T − C gap (0.0053). f therefore carries about that much run-to-run uncertainty that its CI does not include.
- The write-up flags a point estimate within 0.38 of a category boundary.

**Consequences:**
- **layout:** the representation is the cause. Next: a conditioning whose capacity per key does not depend on the number of keys and that encodes absolute level explicitly. It is tested single-axis against the main model first (calibration), then with three keys.
- **content:** the layout is not the cause; the brow channels' content costs the smile. Next: the brow training signal (finding 3) before any representation change.
- **both:** both lines.
- **unresolved:** a second training seed of C-thin, and of T and C if needed, before deciding.

**Secondary (descriptive):**
- **Signature:** C-thin − C and T − C at the ramp end against under a constant 1.0, on all three judges.
- **Calibration measures:** slopes, CLS and per-level curves of T, C and C-thin on all three judges; f on py-feat and LibreFace.
- **Ramp following:** ramp r on `scaled`, C-thin against C.

## Runs (planned)

- **Smoke:** 8 steps on 2 H100 (`h100_dev`), job 829478.
- **Training:** `TRAIN_CONFIG=<configs_local>/expression_multiau_cthin.local.yaml sbatch --nodes=1 --time=05:00:00 scripts/slurm/train_expression_sdumont2nd.srm`, excluding nodes 2047, 2049–2051 and 2056 (about 2 h).
- **Evaluation:** `batch_eval_sdumont2nd.srm` with `EXPERIMENTS="calibration_jitter scaled" SUBSET_OFFSET=10 SUBSET_PROMPTS=30 SEEDS=48,49,50`, on 2 H100, after training (about 2 h 30). The inference config points at C-thin's EMA-25k checkpoint, with `conditioning_layout: "thin"`.
- **Scoring:** LibreFace on both manifests, after the evaluation.
- **Analysis:** `scripts/analyze_multiau_cthin.py`, frozen before any C-thin sample is scored. On E1's data it returns:
  - layout (f = 1) with T's directory in place of C-thin;
  - content (f = 0) with C's;
  - content (f < 0) with the main model's.

```
python scripts/analyze_multiau_cthin.py --t inference_output/batch_eval/e1/multiau_t_ema25000 \
  --c inference_output/batch_eval/e1/multiau_c_ema25000 --cthin inference_output/batch_eval/e1/multiau_cthin_ema25000 \
  --out /petrobr/crono/matheus.aidano/e1_multiau/results/cthin_report.json
```
