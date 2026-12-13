# Experiment 013: conclusion

Two separately reported primary comparisons on relative VO2 peak (measured, not VO2 max).
Participant-mean MAE difference, confirmatory model minus demographics-only, with a paired 95%
participant-bootstrap interval:

| Validation | Result | Verdict |
| --- | --- | --- |
| **Within-laboratory** (Málaga sealed internal test set, 141 people) | -0.368 (-0.765 to +0.042) | **not supported** |
| **External laboratory** (TCD, corrected re-run, see deviation 13.5) | -5.218 (-5.650 to -4.767) | **supported** |

Unexpected: not shown in the same lab, but shown in the second lab. No claim that the method works generally.

The TCD result comes from a **corrected re-run after an invalid first opening** (height units;
deviations 13.4-13.5). One TCD label value was seen during preparation (deviation 13). Details:
`summary_malaga.md`, `summary_tcd_corrected.md`; the invalid run is kept in `summary_tcd.md`.

## Interpretation (written after both runs)

Every number is **measured VO2 peak** from gas analysis, not VO2 max. All models were frozen on
Málaga development participants. Nothing was refitted or recalibrated.

### Within-laboratory validation (Málaga, 141 unseen people): not supported

- The frozen model (`ridge_DS`) had a lower error than demographics alone: 5.26 against 5.62
  mL/kg/min, a difference of −0.37.
- The 95% interval (−0.77 to +0.04) just includes zero, so by the pre-registered rule the
  gain is **not shown** on this set.
- **Consistency with development.** The development estimate was −0.55 (−0.77 to −0.34). The
  two estimates are consistent, and the plan had warned that 141 people give about ±0.45 of
  precision.
- **What this result is not.** It is not evidence of no effect. It is a failure to confirm at
  this sample size.
- **Secondary.** The model beat the recalibrated textbook method by 0.86 (0.25 to 1.47).
- **Shared offset.** The sealed participants happened to be slightly less fit than the
  development group (mean 45.5 against 47.7 mL/kg/min; the split was a seeded hash, so this
  is chance). Every model therefore over-predicts by about 2.4. The offset is shared, so the
  paired comparison is unaffected.

### External-laboratory validation (TCD, 157 people; corrected re-run): supported, with a large caveat

**Confirmatory result.**
- The frozen stage-level model (`ridge_DS_stage_ext`) beat demographics alone: 8.93 against
  14.15 mL/kg/min, a difference of −5.22 (−5.65 to −4.77). **Supported.**
- This comes from a corrected re-run after an invalid first opening, which passed TCD heights
  in metres to a model trained in centimetres (deviations 13.4-13.5).
- One TCD label value had been seen during preparation (deviation 13).

**Most of that gain is a difference between the labs, not between people.**
- TCD's athletes are much fitter: mean VO2 peak 63.7 against Málaga's 47.7 mL/kg/min.
- Both frozen models under-predict:
  - demographics-only by 13.7 on average;
  - the stage model by 8.3.
- The stage model is closer because TCD runners reach 85% of their predicted maximum HR at
  higher speeds (median 14.5 against 11.6 km/h), and the model was trained to read speed as
  fitness. Demographics cannot see that.
- So the confirmatory "supported" mostly says that **pace at a given heart-rate effort carries
  a population's fitness level across labs, and demographics do not**.
- **Absolute accuracy in the new lab is poor.** R² is negative because of the offset, and
  the calibration slope of 1.18 shows predictions too compressed for TCD's wider, higher
  range.

**Post hoc, descriptive.** This analysis was not pre-registered and uses TCD labels. After
removing each model's mean offset, the stage model still predicts individuals better:

- 4.42 against 5.17 mL/kg/min, a difference of −0.75 (−1.09 to −0.41);
- participant-level correlation 0.73 against 0.67.

That within-lab improvement is about the size of the development gain (0.55). It suggests the
model also ranks people better within the new lab, but it is not a confirmatory result.

### What the two results mean together

The pre-registered mapping for this combination reads: "Unexpected: not shown in the same lab,
but shown in the second lab. No claim that the method works generally." In plain terms:

- **The direction is consistent everywhere.** Development, the Málaga sealed set and TCD
  (before and after bias removal) all favour adding submaximal HR and speed.
- **The within-lab gain is real in development but too small to confirm with 141 people.**
- **Across labs, the method is not ready to use as is.** It transfers the ordering and much
  of the level, but would need recalibration, which was not allowed here, to give accurate
  numbers for a new population.
