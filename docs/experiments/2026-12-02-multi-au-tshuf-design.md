# Multi-AU T-shuf: design (December 2, 2026)

**Question:** T loses smile amplitude at the top of the scale against C. Is that because it learns to read brow information from the shared conditioning (**competition**), or because its brow channels carry varying inputs at all (**interference**)?
- **The arm:** T-shuf is T-clip whose brow levels come from a random other clip, drawn anew for every sample.
- **What it keeps:** the brow channels keep their distribution and their within-clip structure.
- **What it removes:** any relation to the video.

This is the next step pre-registered as the consequence of [seed replicates R1 replicated](2026-12-02-multi-au-seeds-results.md).

## Background

- **The loss is robust only at the top of the scale.** Pooled over two seeds with run variation, T − C under a constant 1.0 is −0.0059 [−0.0099, −0.0020] on MediaPipe, and excludes 0 on py-feat and LibreFace too. The slope and CLS gaps do not.
- **Excluded so far:**
  - training length (2026-11-22);
  - the input layout: C-thin, with the smile in T's 2 of 6 channels and the brow channels zero, keeps C's smile (2026-11-28);
  - within-clip brow-label noise: T-clip, with clip-level brow labels, keeps T's deficit at both seeds (2026-11-29, 2026-12-02).
- **What separates T-clip from C-thin is the brow channels' content:**
  - **T-clip** carries clip-level brow levels that describe the video, and it learns to use them: brow CLS is about 0.36 for raise and 0.24 for lower, against C's 0.
  - **C-thin** carries zeros there.

  T-shuf carries the same kind of levels as T-clip, but uninformative ones.

## Arm

| | T-clip | **T-shuf (new)** | C-thin (reference) |
|---|---|---|---|
| smile channels | per-frame smile in physical channel 0 + CCL channel 3 | same | same |
| brow channels | the clip's own median levels | the median levels of a donor clip drawn uniformly from the training set, per sample and per source clip | zero |
| brow information about the video | yes | none | none |
| frames, noise, recipe | T's | T-clip's | C's |

- **Seeds:** 42 and 142, like T, C and T-clip, so every arm in the comparison has two seeds. Within a seed, T-shuf sees the same frames and smile labels as T, C and T-clip.
- **Configs:**
  - `configs/train_genphoto/expression_multiau_tshuf.yaml` and `_s142.yaml`;
  - each is the T-clip config plus `clip_level_donor: "random"` (training and validation) and its own output dir.
- **Evaluation commands:** as T-clip's, with exact brow holds (`exact_hold_channels`). T-shuf's brow channels are clip-level, so they never change within a clip in training. Any level in their distribution is equally uninformative.

**Code:** `ExpressionMEAD(clip_level_donor=...)`.
- **`"own"` (the default)** is T-clip.
- **`"random"`** draws one donor per source clip of a sequence, so a bridge's two clips get independent donors.
- **The donor generator:** a separate `random.Random`, seeded from torch's per-process seed plus a fixed offset. It is reproducible given `global_seed` and distinct per DataLoader worker and rank, and it does not consume the global `random` stream that selects frames.
- **Checks:**
  - **Default path unchanged:** without the option, 300 training draws and every validation clip are identical to `bfbf529`, for the single-axis, T, C, C-thin and T-clip setups (`/petrobr/crono/matheus.aidano/e1_multiau/checks/check_equivalence_tshuf.py`).
  - **Tests:** 34 pass. The five new ones check that:
    - T-shuf sees T-clip's frames and smile;
    - its brow levels are other clips' levels, drawn anew;
    - the global `random` stream is untouched;
    - donors are reproducible given the torch seed;
    - the option needs `clip_level_keys`.
  - **Manipulation on E1's real training annotations,** 3,000 draws with CLIP and images stubbed (`check_tshuf_manipulation.py`, same folder). The brow levels received, by the shown clip's emotion:

    | arm | brow raise | brow lower |
    |---|---|---|
    | T-clip | from 0.02 (angry) to 0.62 (surprised) | from 0.03 (surprised) to 0.54 (angry) |
    | T-shuf | 0.25–0.28 for every emotion | 0.17–0.22 for every emotion |

    The per-emotion sequence counts are identical in both arms.

## Predictions

- **Competition:** with nothing to learn from the brow inputs, T-shuf behaves like C at the top of the scale.
- **Interference:** T-shuf keeps T-clip's deficit. Varying inputs in the brow channels cost the smile's absolute level even when they carry nothing; zeros (C-thin) do not.
- **Brow control:** T-shuf should have none, with brow CLS and brow ramp r near C's (about 0). That is the manipulation check.

## Pre-registered evaluation

**Protocols** (E1's units, exact brow holds), per seed:
- `calibration_jitter`, `raise_calibration_jitter` and `lower_calibration_jitter` (90 units × 11 levels);
- `scaled`, `raise_scaled` and `lower_scaled` (120 units).

**Judges:** MediaPipe, py-feat AU12, and LibreFace (AU12, mean(AU01, AU02), AU04).

**Statistics:** as in the seed replicates (`scripts/analyze_multiau_seeds.py`).
- Each arm is the mean of its two seeds.
- **CIs are run-inclusive:** unit bootstrap plus the run variance pooled over the arms' seed pairs, with Welch–Satterthwaite df.
- **Pools:** smile metrics use T, C, T-clip and T-shuf; brow metrics use T, T-clip and T-shuf.

**Primary:** the MediaPipe smile under a constant 1.0 (the `calibration_jitter` level 1.0, 90 units), on two differences: D1 = T-shuf − T-clip and D2 = C − T-shuf.

| category | rule | meaning |
|---|---|---|
| **competition** | D1 lower > 0, D2 lower ≤ 0 | T-shuf leaves T-clip and is not distinguishable from C |
| **partial** | both lower bounds > 0 | some of the cost comes from learning the brows |
| **interference** | D1 lower ≤ 0, D2 lower > 0 | T-shuf keeps T-clip's deficit |
| **unresolved** | both lower bounds ≤ 0 | — |

**Check:** the same rule on py-feat AU12 under a constant 1.0. If the category differs, the outcome is **unresolved**.

**Manipulation check:**
- **Rule:** LibreFace brow CLS T-shuf − T-clip must have an upper bound < 0 on both channels.
- **If it fails,** the arm did not remove the brow information, and the outcome is **manipulation failed**, whatever the smile does.

**Resolution:**
- **Expected:** with the seed-replicate yardstick (MediaPipe run SD at a constant 1.0 ≈ 0.0013), the CIs on D1 and D2 have half-widths of about 0.004. On E1's data, C − T-clip is +0.0067 [+0.0028, +0.0105].
- **What it can and cannot separate:** full recovery (competition) from none (interference). A recovery of about half the gap would most likely read as **unresolved**.

**Analysis:** `scripts/analyze_multiau_tshuf.py`, committed before any T-shuf sample is scored. With T-clip's directories given as T-shuf, it returns D1 = 0 exactly, "interference" and a failed manipulation check, hence "manipulation failed", as it should.

**Consequences:**
- **competition:** learning to read the brow keys from the shared encoder costs the smile's top. The fix belongs in the representation: keys that do not share the encoder pathway (per-key encoders merged at injection), tested against T at the top of the scale.
- **interference:** uninformative varying inputs in the brow channels cost it as much, and zeros do not (C-thin). The cost comes from mixing the keys' inputs in the shared input layers, not from learning.
  - **Next:** input isolation between keys (per-key encoders, or no cross-key mixing before the attention injection), tested the same way.
  - **Also:** a probe of where in the encoder the smile's level is diluted.
- **partial:** both. Isolation first, since it addresses both readings.
- **unresolved:** the effect is below this design's resolution (about half the gap). Decide with the measured effect sizes whether a third seed is worth it.
- **manipulation failed:** fix the donor mechanism before interpreting anything.

**Secondary (descriptive):**
- **Other smile measures:** the LibreFace smile under a constant 1.0, slope, CLS, the constant-0 level and smile ramp r, for T-shuf against T-clip, T and C.
- **Brow measures:** brow CLS and ramp r against T-clip and T.
- **Identity:** min-adjacent cosine on `scaled`.
- **Per-seed contrasts** at a constant 1.0.
- **T-shuf − C-thin at seed 42,** brow inputs random against zero, with unit CIs only.

## Runs (planned)

- **Smoke:** 8 training steps on 2 H100 (`h100_dev`). It must show step-1 loss equal to T's smoke (0.5186), checkpoints, and no DataLoader-worker error from the donor generator.
- **Training:**
  - **What:** `expression_multiau_tshuf.local.yaml` (seed 42) and `expression_multiau_tshuf_s142.local.yaml` (seed 142), each on 1 node × 4 H100 (about 2 h), excluding nodes 2047, 2049–2051 and 2056.
  - **Check:** the step-50 loss must equal that seed's T, C and T-clip runs.
- **Evaluation:**
  - **What:** per seed, the three calibration protocols on 3 H100 and the three ramp protocols on 3 H100, with `SUBSET_OFFSET=10 SUBSET_PROMPTS=30 SEEDS=48,49,50`.
  - **Configs:** the T-clip inference config with the T-shuf checkpoint.
  - **Then:** LibreFace on the 12 manifests, with `WEIGHTS` set.

```
B=inference_output/batch_eval/e1
python scripts/analyze_multiau_tshuf.py --t42 $B/multiau_t_ema25000 --t142 $B/multiau_t_s142_ema25000 \
  --c42 $B/multiau_c_ema25000 --c142 $B/multiau_c_s142_ema25000 \
  --tclip42 $B/multiau_tclip_ema25000 --tclip142 $B/multiau_tclip_s142_ema25000 \
  --tshuf42 $B/multiau_tshuf_ema25000 --tshuf142 $B/multiau_tshuf_s142_ema25000 \
  --cthin42 $B/multiau_cthin_ema25000 --out /petrobr/crono/matheus.aidano/e1_multiau/results/tshuf_report.json
```
