# What a research mentor could help investigate next

Written 2026-11-10, after Exp 014 closed Phase 2's experiments.

**Where things stand.**
- Submaximal heart rate and treadmill speed carry information about measured VO2 peak beyond
  age, sex and body size. This held in development and in both Exp 013 test sets.
- The gain was not confirmed on unseen people in the same lab (Málaga, 141 people; the interval
  just touched zero).
- In a second lab (TCD), both models under-predicted fitter athletes by 8-14 mL/kg/min.
- Exp 014 showed the under-prediction cannot be trained away without losing accuracy for
  everyone else. The inputs explain about 40% of the variance, and that is the binding limit.

## Recommended next questions, in order

1. **Paired wearable and lab data (the main gap).**
   - The project's goal is fitness from everyday watch runs. No public dataset pairs workout
     histories with lab-measured VO2.
   - A mentor could help design a small study: about 30-50 runners, one lab CPET each, plus 2-4
     weeks of watch runs.
   - They could also help with ethics approval and with access to lab equipment or existing
     departmental CPET archives.
2. **How few local lab tests fix a new population?**
   - Exp 013-014 point to recalibration, not a better model, as the fix for a population shift.
   - A pre-registered study could measure how many lab tests (5, 10, 20) from a new population
     bring the offset within one MET (3.5 mL/kg/min).
   - It needs a fresh external dataset, because TCD is consumed.
3. **What is the noise floor of the label itself?**
   - Málaga has participants with repeat tests. Test-retest variation of VO2 peak would show how
     much of the "under-prediction of the fittest" is irreducible label noise and how much is
     missing information.
   - Statistical guidance on measurement-error models would help here.
4. **Which additional submaximal signals could raise the ceiling?**
   - Candidates: HR recovery after a stage, HR variability, running economy and longer
     submaximal stages.
   - Physiology expertise would help choose which are measurable on a watch and worth testing.

## What to bring to the first meeting

- The proposal (`docs/phase2/proposal.md`, sections 6a-6f and 10).
- The Exp 013 conclusion (`reports/experiments/exp013/summary.md`).
- The Exp 014 tradeoff figure (`reports/experiments/exp014/figures/calibration_tradeoff.png`).
- A one-paragraph account of the deviations in Exp 013. The handling of the invalid run is a
  strength to show, not something to hide.
