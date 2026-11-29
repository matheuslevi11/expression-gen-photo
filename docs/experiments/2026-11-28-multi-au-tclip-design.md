# Multi-AU T-clip: design (November 28, 2026)

**Question:** does T lose its smile because its brow labels are noisy within a clip, or because learning the brows competes with the smile whatever the labels?
- **The arm:** T-clip is T trained with each brow label replaced by its clip's median on every frame. The smile stays per frame.
- **Why this arm:** it removes the within-clip brow noise and keeps the real brow information, which lies between clips.

[C-thin](2026-11-28-multi-au-cthin-results.md) ruled out the input layout: T's smile loss comes from what its brow channels carry ("content"). The pre-registered consequence was to turn to the brow training signal before any representation change. This is that step.

## Background

**Brow labels within a clip are mostly noise** (2026-11-22). Sampled frames are 0.13 s apart, but consecutive labels barely correlate: lag-1 r is 0.08–0.15 on the brow channels of their own emotions.

**Clip medians on E1's training data** (`train_e1.json`, 21,779 clips, 24 sampled frames per clip):

| emotion | clips | brow raise: mean of clip medians (SD) | brow lower: mean of clip medians (SD) | both medians < 0.05 |
|---|---|---|---|---|
| neutral | 1,796 | 0.059 (0.065) | 0.047 (0.058) | 45% |
| happy | 4,028 | 0.141 (0.193) | 0.044 (0.075) | 40% |
| surprised | 4,000 | 0.575 (0.183) | 0.031 (0.037) | 1% |
| fear | 3,982 | 0.496 (0.242) | 0.085 (0.114) | 1% |
| angry | 3,936 | 0.022 (0.047) | 0.499 (0.247) | 3% |
| sad | 4,037 | 0.109 (0.152) | 0.429 (0.236) | 2% |

- **The medians separate the emotions,** and their spread across clips is large.
- **Within a clip, the per-frame labels vary:**

  | emotion | mean within-clip SD, brow raise | brow lower |
  |---|---|---|
  | happy | 0.064 | 0.059 |
  | surprised | 0.091 | 0.054 |
  | angry | 0.014 | 0.140 |

  By the lag-1 result, that variation is mostly noise.
- **The smile commands are inside T-clip's data:** a happy clip whose brows sit at rest is common (40% of happy clips), so a smile with brows held at rest is something T-clip's training shows.

**The candidate mechanisms** under "content" (C-thin results):
1. **Noise:** T's brow inputs vary from frame to frame with little relation to the video. The two brow CCL channels carry almost only that noise.
2. **Competition:** the encoder and merge layers have to produce brows as well as the smile, whatever the label quality.

- **Noise predicts** T-clip gets the smile back.
- **Competition predicts** T-clip keeps T's loss.
- **Off-support is unlikely:** high smiles with brows at rest are common in training (C-thin follow-up).

## Arm

| | T (E1) | **T-clip (new)** |
|---|---|---|
| keys and layout | smile, brow raise, brow lower; one physical + one CCL channel each | same |
| smile label | per frame | per frame |
| brow labels fed to the encoder | per frame | the clip's median on every frame |
| brow CCL within a clip | non-zero (frame-to-frame change) | exactly zero; non-zero only where a bridge crosses from the neutral clip to the emotion clip |
| frames shown | — | T's: ordering, constant pools and bridges still use per-frame labels |

- **Everything else is T's:** data (`train_e1.json`), recipe (25k steps, cosine LR 1e-4 → 0, EMA 0.999, 1 node × 4 H100, seed 42) and checkpoints every 2.5k.
- **Config:** `configs/train_genphoto/expression_multiau_tclip.yaml`, which is `expression_multiau_t.yaml` plus `clip_level_keys: ["brow_raise", "brow_lower"]` (training and validation) and its own output dir.
- **Primary checkpoint:** EMA 25k.
- **Comparison models:** T and C are E1's EMA-25k models, not retrained.

**Code:**
- **Dataset:** `ExpressionMEAD(clip_level_keys=...)` feeds those keys as the clip median, computed once over all the clip's frames. Frame selection is untouched.
- **Default path unchanged:** without the option, 300 training draws and every validation clip (own labels and fixed targets) are identical to `3490d44`. This holds for T's, C's, C-thin's and the single-axis setups (`/petrobr/crono/matheus.aidano/e1_multiau/checks/check_equivalence_tclip.py`).
- **Tests:** 29 pass. The five new ones check that:
  - T-clip sees T's frames and smile, with channels 0 and 3 equal to T's;
  - the brow values are the clip median, and the brow CCL is zero within a single clip;
  - a clip-level key must be a label key;
  - validation keeps the smile targets;
  - the exact holds below behave as specified.

## Evaluation commands: exact brow holds

E1 holds a channel it does not vary at 0.02 with a ±0.02 jitter. The jitter exists because an exactly constant list zeroes the CCL, an input the per-frame models never saw (2026-10-07). For T-clip the situation is reversed: in training, its brow CCL is zero within every clip, so a jittered hold is the input it never saw.

T-clip's inference config therefore sets `exact_hold_channels: ["brow_raise", "brow_lower"]` (`scripts/batch_eval.py`). On those channels:
- a held list becomes exactly [0.02] × 5;
- a varied `*_calibration_jitter` list becomes exactly [level] × 5;
- ramps are unchanged;
- the smile is never changed.

Unit ids, smile commands and initial noise stay those of E1, so units pair with T's and C's. The manifests record the commands actually used.

Each model is evaluated with the brow commands its training shows. As a pre-registered **sensitivity run**, T-clip also runs `calibration_jitter` with T's jittered holds, i.e. commands identical to T's.

## Predictions

- **Noise:** T-clip's smile under constant commands reaches C's, and T's signature disappears. That signature is a deficit against C that is larger under a constant than at the ramp end.
- **Competition:** T-clip's smile stays at T's.
- **Brow ramps** (descriptive): T-clip sees within-clip brow change only as one step in a bridge, so its brow ramp following may fall below T's. The brow level, which the clip median keeps, should not.

## Pre-registered evaluation

**Protocols:**
- **Calibration protocols** (prompts 10–39 × seeds 48–50, 90 units × 11 levels): `calibration_jitter`, `raise_calibration_jitter` and `lower_calibration_jitter`.
- **Ramp protocols** (40 prompts × seeds 48–50, 120 units): `scaled`, `raise_scaled` and `lower_scaled`.
- **Units:** E1's.
- **Judges:**
  - smile: MediaPipe (primary), py-feat AU12 and LibreFace AU12;
  - brows: LibreFace mean(AU01, AU02) and AU04, as in E1.

**Primary reading:** g = (slope_T-clip − slope_T) / (slope_C − slope_T), on MediaPipe `calibration_jitter`.
- **Meaning:** the share of T's constant-command smile gap to C that T-clip recovers.
- **Slope:** the per-unit OLS slope of the detected smile on the commanded level, averaged over the 90 units, as in the dose–response and C-thin.
- **CI:** 2,000-draw bootstrap over units, with T, C and T-clip resampled together.

| category | rule on g's 95% CI | meaning |
|---|---|---|
| **noise** | lower > 0, upper ≥ 1 | clean brow labels give the smile back; no evidence of a remaining cost |
| **partial** | inside (0, 1) | the noise explains part of the loss |
| **competition** | lower ≤ 0, upper < 1 | the loss does not depend on the brow-label noise |
| **unresolved** | lower ≤ 0, upper ≥ 1 | — |

**Check:** the same rule on the MediaPipe CLS version of g. If the two categories differ, the outcome is **unresolved**.

**Gate (brow learning kept):**
- **Why:** T-clip could regain the smile simply because it learns the brows less, which is competition, not noise.
- **Rule:** LibreFace brow CLS T-clip − T on `raise_calibration_jitter` and `lower_calibration_jitter` must have a CI lower bound > −0.05 on both channels. That is E1's non-inferiority tolerance; each model gets its own brow commands (above).
- **If it fails:** a noise or partial outcome becomes **confounded**.

**Run-to-run caveat:** one training run per arm.
- The main model's seed replicate moved the MediaPipe slope by 0.0020, which is 0.38 of the T − C gap. g therefore carries about that much uncertainty that its CI does not include.
- The write-up flags a point estimate within 0.38 of 0 or 1.

**Sensitivity (pre-registered, does not change the outcome):** g and its category with T-clip under T's jittered holds.

**Consequences:**
- **noise:** within-clip brow noise costs the smile.
  - The multi-AU line keeps clip-level brow labels.
  - Next, does the smile's own label noise (lag-1 r 0.33 within happy clips) cost the main model the same way? And can within-clip brow change get a cleaner source than per-frame py-feat?
- **partial:** keep the clip-level labels, and open the representation line for the rest.
- **competition:** label quality is not the cause; the keys compete in the shared layers.
  - Next: the representation. Keys that do not share the encoder's pathway, tested against T.
- **confounded:** the smile came back with less brow control, so noise and competition cannot be separated.
  - Next: brow labels smoothed in time (between per-frame and clip-level), keeping more of the brow signal.
- **unresolved:** a second training seed of T-clip, and of T if needed, before deciding.

**Secondary (descriptive):**
- **Calibration measures:** slopes, CLS and per-level curves of T, C and T-clip on the three smile judges, plus g on py-feat and LibreFace.
- **Signature:** T-clip − C and T − C at the ramp end against under a constant 1.0.
- **Smile ramp r** on `scaled`.
- **Brow ramp following:** LibreFace ramp r and fail rate on `raise_scaled` and `lower_scaled` (E1's readings 1–2, threshold 0.5).
- **Leakage:** the smile command against LibreFace brow raise and brow lower along `scaled`.
- **Identity:** min-adjacent cosine on `scaled`, `raise_scaled` and `lower_scaled`. A drop > 0.03 with a CI excluding 0 is reported as a trade-off.

## Runs (submitted November 28)

- **Smoke, passed:**
  - **Training, job 832620:** 8 steps on 2 H100. Step-1 loss 0.5186, as T's, C's and C-thin's (same frames and noise). Checkpoints at steps 4 and 8 and a validation sample were written.
  - **Evaluation, job 832636:** `raise_calibration_jitter` and `scaled`, 3 units each, on the smoke checkpoint. Unit ids and smile commands equal T's, the brows get exact holds and exact levels, and all 6 samples were scored.
  - **Early training:** steps 50–200 stayed within 0.001 of T's loss.
- **Jobs:**

  | job | what |
  |---|---|
  | 832638 | training |
  | 832679 | the three calibration protocols |
  | 832680 | the three ramp protocols |
  | 832681 | the sensitivity run |
  | 832682 | LibreFace |

  Each evaluation job depends on the one before it (`afterok`). The two inference configs were written when training started, by `/petrobr/crono/matheus.aidano/e1_multiau/submit_tclip_eval.sh`.
- **Training:** `TRAIN_CONFIG=<configs_local>/expression_multiau_tclip.local.yaml sbatch --nodes=1 --time=05:00:00 scripts/slurm/train_expression_sdumont2nd.srm`, excluding nodes 2047, 2049–2051 and 2056 (about 2 h).
- **Evaluation:** `batch_eval_sdumont2nd.srm` with `SUBSET_OFFSET=10 SUBSET_PROMPTS=30 SEEDS=48,49,50`, after training:
  - `calibration_jitter`, `raise_calibration_jitter` and `lower_calibration_jitter` on 3 H100 (about 2 h);
  - `scaled`, `raise_scaled` and `lower_scaled` on 3 H100;
  - these two use the inference config with `exact_hold_channels`;
  - the sensitivity run: `calibration_jitter` on 1 H100 with a second config that differs only by not setting `exact_hold_channels`.
- **Scoring:** LibreFace on the seven manifests, after the evaluation.
- **Analysis:** `scripts/analyze_multiau_tclip.py`, committed before any T-clip sample is scored. On E1's data it returns:
  - competition (g = 0) with T's directory in place of T-clip;
  - confounded (g = 1, gate failed: C has no brow control) with C's.

```
python scripts/analyze_multiau_tclip.py --t inference_output/batch_eval/e1/multiau_t_ema25000 \
  --c inference_output/batch_eval/e1/multiau_c_ema25000 --tclip inference_output/batch_eval/e1/multiau_tclip_ema25000 \
  --tclip-jitter inference_output/batch_eval/e1/multiau_tclip_ema25000_jitter \
  --out /petrobr/crono/matheus.aidano/e1_multiau/results/tclip_report.json
```
