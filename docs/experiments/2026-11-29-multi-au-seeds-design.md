# Multi-AU seed replicates: design (November 29, 2026)

**Question:** with a second training seed of T, C and T-clip,
- is E1's smile loss (T against C) robust?
- what is left of T-clip's partial recovery?
- how large is run-to-run variation in this line?

[T-clip](2026-11-29-multi-au-tclip-results.md) ended unresolved, with the pre-registered consequence of "a second training seed of T-clip, and of T if needed". C is added because every multi-AU comparison since E1 rests on one run per arm. Those comparisons borrow the main model's seed replicate (2026-11-14) as the run-to-run yardstick, and the effects are now that size: T-clip − T in MediaPipe slope was +0.0021, against a replicate difference of 0.0020.

## Arms

| | seed 42 (existing) | seed 142 (new) |
|---|---|---|
| T | E1 | `expression_multiau_t_s142.yaml` |
| C | E1 | `expression_multiau_c_s142.yaml` |
| T-clip | 2026-11-28 | `expression_multiau_tclip_s142.yaml` |

- **The configs:** each new config is its seed-42 template with `global_seed: 142` and its own output dir; nothing else changes. Seed 142 is the seed of the main model's replicate.
- **What the seed changes:** data order, sequence modes, frame picks, diffusion noise and initialization.
- **Pairing:** within a seed the three arms still see the same frames. At step 50 all three seed-142 runs log the same loss (0.0018), as the seed-42 arms did with each other.
- **Recipe:** unchanged; EMA 25k is the primary checkpoint.
- **Code:** no change to training or evaluation code. The analysis is new: `scripts/analyze_multiau_seeds.py`.

## Evaluation

The seed-142 models are evaluated exactly as their seed-42 counterparts, on E1's units:

| arm | protocols | brow holds |
|---|---|---|
| T | `calibration_jitter`, `raise_calibration_jitter`, `lower_calibration_jitter`, `scaled`, `raise_scaled`, `lower_scaled` | jittered |
| T-clip | the same six | exact (`exact_hold_channels`) |
| C | `calibration_jitter`, `scaled` | — |

- **Judges:** MediaPipe, py-feat AU12, LibreFace (AU12, mean(AU01, AU02), AU04).
- **Inference configs:** each is the seed-42 config with the seed-142 checkpoint, written when training started by `/petrobr/crono/matheus.aidano/e1_multiau/submit_seeds_eval.sh`.

## Statistics

**Within one seed:** unit-bootstrap percentile CIs (2,000 draws over the 90 calibration units or the 120 ramp units), as in every earlier entry.

**Across seeds (run-inclusive):** a contrast between two arms is the difference of their two-seed means.
- **CI:** d ± t(0.975, df) · √(var_units + s²_run).
- **var_units:** the variance of d over the unit-bootstrap draws, with all runs resampled together.
- **s²_run:** the per-run variance, estimated as the mean over arms of (seed 142 − seed 42)² / 2. It is also the variance of a difference of two-seed means.
  - **Smile metrics:** pooled over T, C and T-clip (3 df).
  - **Brow metrics:** pooled over T and T-clip (2 df); C's brow metrics are a null.
- **df:** Welch–Satterthwaite with the unit term taken as known. It is 2–3 when runs dominate and normal when they are negligible.
- **Conservative by construction:** the run-by-unit interaction enters both terms.

**Expected resolution:**
- **Assumption:** with the main model's yardstick (run SD ≈ 0.0020 / √2 = 0.0014) and the unit SE of these contrasts (≈ 0.0009), a MediaPipe slope contrast has SE ≈ 0.0017 and df ≈ 6.
- **So:** differences above about 0.004 are resolvable.
- **For T − C** (0.0053 at seed 42), this design can replicate.
- **For T-clip − T** (0.0021), it probably cannot, unless run variation is smaller than assumed.

## Pre-registered readings

**R1 — replication of E1's smile loss.** Seed 142 alone, T − C, unit bootstrap:
- **Measures:**
  - MediaPipe CLS on `calibration_jitter` (E1's reading 4);
  - the MediaPipe smile under a constant 1.0 (the top of the scale, where the loss lies).
- **Rule:** each is replicated if its CI upper bound is < 0.
- **Outcome:** replicated (both), partly replicated (one) or not replicated (neither).

**R2 — T-clip, both seeds, run-inclusive.** The T-clip rule, restated without the ratio:
- **The two differences:** D1 = T-clip − T and D2 = C − T-clip, on the MediaPipe slope.

  | category | rule |
  |---|---|
  | noise | D1 lower > 0, D2 lower ≤ 0 |
  | partial | both lower bounds > 0 |
  | competition | D1 lower ≤ 0, D2 lower > 0 |
  | unresolved | both lower bounds ≤ 0 |

  This is the g rule of 2026-11-28: g's lower bound > 0 ⇔ D1's > 0, and g's upper bound ≥ 1 ⇔ D2's lower bound ≤ 0.
- **Check:** the same rule on MediaPipe CLS; if the categories differ, the outcome is unresolved.
- **Gate:** LibreFace brow CLS T-clip − T must have a lower bound > −0.05 on both channels. If it fails, noise or partial becomes confounded.

**R3 — the top of the scale, both seeds, run-inclusive.** This confirms the 2026-11-29 follow-up on new runs.
- **Measure:** T-clip − T on the MediaPipe smile under a constant 1.0.
- **Categories:**
  - **restores:** lower bound > 0;
  - **half excluded:** lower bound ≤ 0 and upper bound below half of C − T there (two-seed means);
  - **inconclusive:** otherwise.
- **Prediction:** half excluded.

**R4 — clip-level brows, both seeds, run-inclusive.** T-clip − T on LibreFace brow-lower ramp r, on `lower_scaled`.
- **Rule:** replicated if the lower bound is > 0.
- **Brow raise** is reported alongside, descriptively.

**Yardstick (descriptive):** for each metric, each arm's seed difference, the pooled run SD and one run's unit-bootstrap SE.
- **Smile metrics:** slope, CLS and the constant-0 and constant-1 levels on three judges; smile ramp r.
- **Brow metrics:** CLS and ramp r.
- **Use:** it is the run-to-run reference for every later multi-AU design.

**Also reported:** every pooled contrast (T − C, T-clip − T, T-clip − C) on all metrics, and the per-seed contrasts.

## Consequences

**R1:**
- **replicated:** E1's smile loss is a property of the 3-key model, not of one run. The next design tests competition directly (below), sized with the new yardstick.
- **partly / not replicated:** the loss may be partly run-to-run variation. The pooled run-inclusive T − C decides whether there is a loss left to explain before any further arm.

**R2:**
- **noise / partial / competition / confounded:** read as in the T-clip design.
- **unresolved:** T-clip's effect on the slope is below what this design resolves, and it is not pursued further with more seeds.

**R3:**
- **half excluded:** clean brow labels do not restore the top of the scale, confirming the follow-up.
- **restores:** the follow-up was wrong, and the top-of-scale reading of T-clip is revised.

**R4:**
- **replicated:** clip-level brow labels become the multi-AU line's default for brows.
- **not replicated:** they stay an option.

**The competition test, planned rather than pre-registered here:** T with each clip's brow labels taken from a random other clip of the training set, with the same distribution but no relation to the video.
- **Competition predicts** C's smile: there is nothing about the brows to learn from the conditioning.
- **"Varying inputs cost the smile" predicts** T's.

## Runs (submitted November 29)

| job | what |
|---|---|
| 834383 / 834384 / 834385 | training T / C / T-clip at seed 142, 1 node × 4 H100 each |
| 834386 / 834387 | T: calibration protocols / ramp protocols |
| 834388 | C: `calibration_jitter` + `scaled` |
| 834389 / 834390 | T-clip: calibration protocols / ramp protocols |
| 834391 | LibreFace on the 14 manifests |

- **Dependencies:** each evaluation job waits for its training (`afterok`), and LibreFace waits for all evaluations.
- **Analysis:** `scripts/analyze_multiau_seeds.py`, committed before any seed-142 sample is scored.
- **Validation on seed-42 data:**
  - **Each seed-42 run given as its own seed 142:** run SD is 0, R1 reproduces E1's T − C (constant 1.0: −0.0074 [−0.0097, −0.0053]), and R2's slope reading reproduces T-clip's (partial).
  - **T and T-clip swapped at seed 142:** T-clip − T is exactly 0, and its CI widens with the run SD.

```
B=inference_output/batch_eval/e1
python scripts/analyze_multiau_seeds.py --t42 $B/multiau_t_ema25000 --t142 $B/multiau_t_s142_ema25000 \
  --c42 $B/multiau_c_ema25000 --c142 $B/multiau_c_s142_ema25000 \
  --tclip42 $B/multiau_tclip_ema25000 --tclip142 $B/multiau_tclip_s142_ema25000 \
  --out /petrobr/crono/matheus.aidano/e1_multiau/results/seeds_report.json
```
