# Phase 2 dataset survey: directly measured oxygen uptake

Checked 2026-11-09 from each dataset's own documentation page. Málaga and TCD were then
downloaded (hash-checked, git-ignored) and their structure verified in Exp 009; facts confirmed
from the files are marked *(Exp 009)*. Items still marked *unverified* need the authors.

Rule used throughout: a label counts as **measured** only if it comes from gas analysis
(indirect calorimetry) during the test. VO2 max values estimated from heart rate, submaximal
work rate or a watch algorithm are **predicted labels** and are not ground truth for this project.

## Summary

| | Málaga treadmill (PhysioNet) | TCD graded tests (Zenodo 10841412) | ACTES cycle (PhysioNet) | Empatica wearable (PhysioNet) |
| --- | --- | --- | --- | --- |
| Measured VO2 | **Yes**, breath-by-breath (CPX MedGraphics) | **Yes**, breath-by-breath (Cosmed); released as stage values | **Yes**, breath-by-breath (Metalyzer 3B), projected onto beats | **No** |
| VO2 max label provided | No; derive it. Docs call a test maximal if VO2 plateaued | VO2 peak: highest 10-breath mean in the last minute of the final stage | Max of 5-breath mean | — |
| Tests / participants | 992 tests / 857 participants | 835 tests from 515 people; 284 running tests from 179 people *(Exp 009)* | 18 / 18 | 30 aerobic sessions; no VO2 |
| Exercise | Treadmill run, incremental to exhaustion | Treadmill run, cycle, rowing, kayak; 3-min stages | Cycle ergometer | Cycle, Wingate |
| HR | Yes, 12-lead ECG, per breath | Yes, chest telemetry; stage values | RR intervals from ECG | Wrist PPG |
| Speed / power | Speed (km/h) | Speed (run), watts (others) | Watts | Resistance only |
| Grade / elevation | Not recorded: speed only *(Exp 009)* | Not stated | n/a | n/a |
| Age, sex, mass | Yes, plus height, temperature, humidity | Yes, plus body composition, blood values, lactate | Age, mass, height; sex in paper text only | Not checked |
| Raw time series | Yes (575,087 rows, median ~580 breaths and ~18 min per test) | **No**: one row per stage (speed, HR, VO2, lactate) plus resting HR *(Exp 009)* | Yes, beat level | Yes (no VO2) |
| Setting | Lab, 2008-2018 | Lab | Lab | Lab |
| Population | Amateur and professional athletes, aged 10-63, 15% of tests female | Athletes (cycling, running, rowing, kayak) | 18 teenage athletes | 18-30-year-old volunteers |
| Licence / access | PhysioNet Contributor Review Health Data Licence 1.5.0 + DUA; open download; research use only; no re-identification; also on AWS Open Data | CC BY 4.0, open | ODC-By 1.0, open | ODC-By 1.0, open |
| Size | 6.3 MB zip | 6.7 MB zip | 0.4 MB zip | — |
| Fit for this project | **Primary candidate** | **External validation candidate** | Too small and wrong mode; sanity checks only | **Excluded**: no oxygen measurement |

## 1. Málaga treadmill maximal exercise tests

Mongin, García Romero, Alvero Cruz (2021). PhysioNet, DOI 10.13026/7ezk-j442.
<https://physionet.org/content/treadmill-exercise-cardioresp/1.0.1/>

- **Contents.** `subject-info.csv` (age, weight, height, sex, temperature, humidity per test) and
  `test_measure.csv` (time, speed, HR, VO2, VCO2, respiratory rate, VE per breath).
- **Protocol.** Warm-up walk at 5 km/h, then continuous ramp or 0.5-1 km/h steps to exhaustion,
  then recovery walk at 5 km/h. Two protocol types are mixed.
- **Label.** No VO2 max column. The label has to be derived from the VO2 series, with a
  pre-registered rule: averaging window, maximality criteria (plateau, respiratory exchange
  ratio from VCO2/VO2, HR near predicted maximum), and VO2 peak when criteria fail. VO2, VCO2
  and VE are missing for 30 tests.
- **Repeated tests.** 992 tests from 857 people, so up to 135 tests are repeats. The number of
  people with more than one test is 116 *(Exp 009)*. Splits must be by participant.
- **Known prior work.**
  - Rosoł et al., *PLOS ONE* 2024: predicted VO2 peak from warm-up and submaximal stages of
    485 filtered recordings. Best R² was 0.47, best MAE 4.63 mL/kg/min. It used respiratory
    features (VE, respiratory rate) as well as HR, and found that they help.
  - Hong and Sun, *Applied Sciences* 2024: regressors on age, mass, height, HR, sex and time.
    A reviewer flagged a VO2 max category variable as a top feature, which is a leakage
    concern.
  - So this dataset is **not new territory**. Any contribution must be a cleaner question or
    design, not first use.
- **Strengths.** Measured VO2, large for an open CPET set, raw series, the HR and speed a
  wearable can record, permissive access.
- **Limits.**
  - Athletes only, mostly male, includes minors.
  - One lab and equipment, with ECG-quality HR.
  - Treadmill speed, not outdoor GPS; no grade or terrain.
  - One test per person for most participants, so it cannot represent "a few everyday workouts".

## 2. Trinity College Dublin graded incremental test data

Donne, Fleming, Campbell, Ward, Crampton, Mahony. Zenodo 10.5281/zenodo.10841412 (v2, 2024).
<https://zenodo.org/records/10841412>

- **Contents.** 835 test files, 284 of them running. Variables: VO2 (absolute and relative),
  VCO2, VE, respiratory rate, HR, blood lactate, speed (running) or power, age, sex, height,
  mass, body composition and haematology.
- **Label.** VO2 peak is the highest 10-consecutive-breath VO2 in the last minute of the final
  stage. This is a documented, measured definition.
- **Format.** The description emphasises values averaged over the last minute of each 3-minute
  stage. The files contain only stage rows; there are no breath-level series *(Exp 009)*.
- **Unique participants.** No ID column and the name field is blank. Participants are
  reconstructed as unique (gender, date of birth) pairs: 179 people for the 284 running tests,
  up to 8 tests each *(Exp 009)*. The running files mislabel the speed column "Actual Power"
  in 265 of 283 readable files.
- **Use.** A second lab, protocol and population makes this the natural **external validation
  set** for a model whose inputs are stage-level HR and speed. Models would be trained on Málaga
  and tested here unchanged.
- **Licence.** CC BY 4.0. The terms describe it as a research and educational resource.

## 3. Other datasets checked

- **ACTES cycle ergometer** (Chabert et al., PhysioNet 2022). 18 teenage athletes, one cycling
  test each, beat-level RR, VO2 and power. Too small, and cycling, not running.
- **Wearable stress and exercise dataset** (PhysioNet, Empatica E4). No VO2 measurement.
  Excluded.
- **Fenland / UK Biobank validation** (Spathis et al., *npj Digital Medicine* 2022;
  `github.com/sdimi/cardiofitness`).
  - Free-living wearable HR and movement over 11,059 people.
  - The Fenland labels are VO2 max **estimated from a submaximal treadmill test** (HR versus
    work-rate extrapolation), so they are predicted, not measured. Follow-up work (UDAMA)
    calls them "silver-standard" and uses a smaller directly measured cohort as the gold
    standard.
  - Access only on request to the MRC Epidemiology Unit. This is the closest existing match
    to our end use case, and a collaboration target, not a download.
- **Small lab-plus-wearable validation studies.**
  - Pixel Watch 3 (*PLOS ONE*): 34 people with a maximal treadmill CPET and outdoor runs.
  - "From Lab to Wrist" (ACM 2025): 10 runners with a Garmin 965, chest strap and portable
    Cosmed K5.
  - A 2018 *PLOS ONE* study: 31 runners with accelerometers and HR, plus a maximal test.
  - Public release *unverified* for all three; they would require author contact.
- **HUNT3 Fitness Study** (Norway): measured treadmill VO2 peak in a large general
  population. Access through the HUNT application process; not open.
- **Excluded by rule.** Any dataset whose "VO2 max" comes from a watch (Garmin, Apple and
  similar) or from an equation.

## What this means for the project

No open dataset pairs **measured VO2 max** with **multiple everyday workouts from the same
person**, which is our true use case. The open datasets with measured VO2 are single lab tests
on a treadmill or ergometer.

Phase 2 can therefore answer a narrower but real question with open data: how much of measured
VO2 max can be recovered from the HR and speed a wearable records during submaximal running,
across two independent labs. The full field question needs a partner with paired lab tests
and wearable data. That is a reason to involve university researchers, not a reason to
substitute predicted labels.
