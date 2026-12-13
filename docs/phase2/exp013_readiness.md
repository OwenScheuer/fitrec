# Is Exp 013 ready? Recommendation for review (2026-11-09)

Nothing sealed has been opened. This note is for deciding together whether to write and run
Exp 013, the one-time evaluation on the Málaga internal test set and TCD.

## What is fixed

- **Model.** `ridge_DS` from Exp 010: ridge on age, sex, mass and height plus four submaximal
  features (`hr_start`, `hr_slope`, `speed_at_cutoff`, `protocol_ramp`) from the input window
  ending at 85% of age-predicted maximum HR. It was chosen by Exp 010's pre-registered rule.
  Exp 011 and 012 did not change it, as agreed.
- **Comparators.** `ridge_D` (demographics only) and `acsm_cal` (recalibrated textbook method),
  both named in Exp 010.
- **Development evidence.** Relative VO2 peak MAE is 5.09 against 5.64 for demographics only,
  a difference of −0.55 (−0.77 to −0.34).
  - The gain held across folds, at 75% and 80% cutoffs, in maximal tests only, on first
    tests only and within each protocol.
  - Exp 011 and 012 reproduced `ridge_DS` exactly (5.088).
- **Labels.** Measured VO2 peak, not VO2 max.

## Ready: the Málaga internal test set (141 people, 170 tests)

- The same lab, protocol and breath-level data mean the features and labels are computed
  exactly as in Exp 010.
- The code exists and is tested, including the causal cutoff and the sealing logic.
- The final model is refitted once on all 553 development participants with Exp 010's
  settings.
- Only the pre-registration is missing.

## Not ready yet: TCD (158 people, 240 tests)

TCD releases **one row per 3-minute stage** (end-of-stage HR and speed), not breaths. Exp 010's
features are breath-level, so they need stage-level versions, fixed **before** TCD is
opened:

| Exp 010 feature | Stage-level counterpart to pre-register | Issue |
| --- | --- | --- |
| `hr_start` | Resting HR (TCD's speed-0 row) | Available for only part of the tests (Exp 009 records the share); the missing rule applies |
| `hr_slope` | Slope of stage HR on stage speed, over stages below the cutoff | The median eligible test has 3 such stages |
| `speed_at_cutoff` | Speed interpolated linearly between the last stage below and the first stage at or above the 85% HR threshold | The interpolation rule must be written down |
| `protocol_ramp` | 0 for every TCD test (3-minute steps) | A constant: the model's ramp term only shifts every prediction |

**Recommended approach.**
1. Simulate stage-level data from the Málaga **development** breaths: end-of-stage HR at
   matching speeds.
2. Refit `ridge_DS` on those stage features, still on development folds only, and report its
   development MAE next to the breath-level 5.09. That shows how much the stage format costs
   before any sealed data is touched.
3. Apply that stage-level model, frozen, to TCD once.

Two smaller TCD points belong in the same pre-registration:

- **Label.** TCD's own VO2 peak is the highest 10-breath mean in the last minute of the final
  stage. Ours is the highest 10-breath mean anywhere in the exercise phase. They are close,
  but not identical.
- **Interpretation.** TCD is a different population (multi-sport athletes) and a different
  lab. A worse error there is expected and should be reported as it is.

## Recommendation

- **Yes to writing the Exp 013 pre-registration now, but not to running it yet.**
- It should fix:
  1. the Málaga internal evaluation as above;
  2. the TCD stage-feature definitions and the stage-format check on development data;
  3. one primary test per sealed set: `ridge_DS` against `ridge_D` on relative VO2 peak,
     participant-mean MAE, with the paired 95% interval below 0;
  4. that both sets are opened exactly once, Málaga first.
- After you review that document, the stage-format dry run on development data can be done
  and committed. Only then should either sealed set be opened.

## Not carried into Exp 013 (development-only findings)

- The 2-minute curve result (Exp 011: 5.36 against 5.64).
- The FitRec residual features (Exp 012: 5.32 without Exp 010's features).

Both are interesting but were not pre-registered for the sealed sets. Adding them now would
be choosing after seeing development results, and the agreed plan keeps Exp 013 unchanged.
