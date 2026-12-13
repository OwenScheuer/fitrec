# FitRec in plain English

A short guide for a high-school researcher. The detailed, technical version is
[`research_handoff.md`](research_handoff.md). Status: 2026-11-08.

## What are we trying to do?

The big goal is to estimate how aerobically fit someone is (their **VO2 max**, the most
oxygen their body can use) from the runs their watch records, without a lab test.

We are **not there yet, and we can't be with this dataset.** It has no lab-measured VO2
max, and no body weight, age or maximum heart rate. So we started with a smaller question
we *can* test:

> If we know how fast someone is running, how steep the hill is, and how long they've been
> going, how well can we predict their heart rate? And what about the person helps?

Fitter people usually have a lower heart rate at the same pace, so a good heart-rate model
is a building block toward a fitness estimate. On its own it is not a fitness estimate:
heat, tiredness, illness, caffeine or a loose watch strap can all raise heart rate too.

## The data

We used the public Endomondo dataset: about 253,000 workouts from 1,104 people, recorded
second by second-ish (heart rate, GPS position, altitude). It's for academic use only, so
we never share it.

We kept only steady, reasonably normal runs (20-90 minutes, plausible speeds, not too
hilly, good heart-rate signal). We predict a run only if the person had at least 10 such
runs in the previous six months. That left about 30,000 runs from 442 people for
experiments.

**Fairness rules we never break:**

- A model never sees the heart rate of the run it's predicting, or any future run.
- People are split into groups. A model is always tested on people it never trained on,
  and accounts that look like the same person (or duplicate recordings) are kept together.
- 15% of people are locked away as a **final exam** (the test set). Only Experiment 008
  opened it, once, at the very end.
- Each model's score is the average error in beats per minute (bpm). We average per
  person first, so people with hundreds of runs don't dominate. Every score comes with a
  range showing how sure we are (a 95% interval).

## What we found

| Experiment | What we tried | Average error |
| --- | --- | --- |
| 001 | One formula for everyone (pace, hill, time) | 12.5 bpm |
| 001 | Same formula plus "this person usually runs X bpm higher or lower" | 8.6 bpm |
| 002 | Same, but recent runs count more | 8.5 bpm |
| 003 | Personal formula that also cares about pace, hills and familiar routes | 7.9 bpm |
| 003 | A small neural network that reads the person's last 32 runs | 7.1 bpm |
| 004 | Non-neural methods that look up "how did this person's heart respond at this pace and hill before?" | 7.4-7.6 bpm |
| 004 | Decision-tree model (gradient boosting) given the same summaries as the network | 7.25 bpm |
| 004 | Decision-tree model given extra, more detailed history | **6.99 bpm** |

**Big lessons:**

1. **Knowing the person matters most.** Using someone's own past heart rate cuts the
   error from 12.5 to about 7 bpm. If we give a model *someone else's* history by mistake,
   it does worse than knowing nothing (about 16 bpm). The improvement comes from that
   specific person's heart.
2. **Recent and similar runs help a little.** Runs on the same route at a similar pace are
   the most useful. Runs from more than 32 workouts ago add nothing.
3. **You don't need a neural network, but it's good.** Given the same information, the
   neural network was slightly better than the tree model (by 0.15 bpm). A tree model
   given more detailed information was slightly better than the network (by 0.11 bpm).
   So *what information you give the model* mattered more than *what kind of model* it is.
   The network trained about 30 times faster.
4. **Every model struggles with new routes and slow stretches** (warm-ups, stops,
   walking). The "look-up" methods also fail when someone runs faster than they ever
   have, because there's nothing to look up.

These differences are small: 0.1 bpm is tiny compared with heart-rate monitor error. They
show up consistently across all five groups of people we tested on, though.

## Experiment 005: can a model learn a new person from just a few runs?

Every earlier test used people with at least 10 earlier runs. To test "few-shot" learning,
we built a new group: people's **earliest recorded usable runs**, predicting run 2 from
run 1, run 3 from runs 1-2, and so on. That's 556 people with 1-3 earlier runs.

We set the goal *before* looking at any results. A new, compact neural network built for
this job had to beat the best non-neural method by at least 0.3 bpm, and clearly, not by
luck.

| Earlier runs the model sees | 1 | 2-3 | 4-5 | 6-10 | more than 10 |
| --- | --- | --- | --- | --- | --- |
| No personal history (one formula for everyone) | 12.6 | 12.8 | 12.4 | 12.4 | 12.4 |
| Best decision-tree model | **7.6** | **7.3** | **7.0** | **7.0** | **7.0** |
| New compact neural network | 7.8 | 7.4 | 7.1 | 7.2 | 7.1 |

**What we learned:**

1. **The goal was not met.** The neural network was about 0.1 bpm *worse* than the
   decision-tree model, not 0.3 bpm better. It was never better in any of the five groups
   of people (in one group it tied).
   Training the networks longer helped a little but still didn't beat the trees. A
   negative result is still a result: for this data, the simpler method wins.
2. **One run tells you a lot.** A single earlier run cuts the error from about 12.6 to
   7.6 bpm. After about 4-5 runs, more history barely helps.
3. **It really is about the person.** Give any model the wrong person's runs and it does
   worse than using no personal history at all.
4. **"First recorded" isn't "brand new".** Almost everyone in this group had dozens of
   earlier runs that weren't usable (no heart rate, or not steady enough). So this tests
   "few good runs", not "first week with a watch".

## Experiment 006: was it what the trees knew, or how they think?

The decision-tree model kept beating the neural network. The trees get one extra kind of
clue: for each moment of a run, "how did this person's heart respond at this speed (and
hill, and point in the run) before?" The network only got rougher summaries of past runs.

We wrote the test down before running it: give the network the same five clues and see
whether it catches up.

| Model | Average error (bpm) |
| --- | --- |
| Neural network, without the clues | 7.09 |
| Decision trees (with the clues) | 6.99 |
| **Neural network, with the clues** | **6.92** |
| **Simple neural network on exactly the trees' inputs** | **6.84** |

**What we learned:**

1. **It was what they knew.** With the same clues, the network beats the trees by about
   0.06 bpm, and a plain network fed exactly what the trees see beats them by 0.15 bpm.
   Both results held in all five groups of people.
2. **Training tricks weren't the reason.** Retraining the network the trees' way without
   the clues changed nothing.
3. **The clues are personal.** Swap in someone else's clues and the error jumps from about
   7 to about 12 bpm.
4. **The biggest fix was at unusual speeds,** like running slower than normal, which is
   exactly where the network used to struggle.

## Experiment 007: picking the model for the final exam

Before opening the locked final-exam set, we had to pick **one** model, using only the
practice data, with the rules for picking written down first (and saved to the project
history before the run).

- We tried 22 versions: the decision trees with 6 different settings, and the two neural
  networks from Experiment 006 at two sizes and two training lengths, each on its own and
  as an average of 3 copies.
- Rule: lowest error on the practice "validation" groups; if several are within 0.02 bpm
  of the best, take the simplest.

**What we learned:**

1. **The winner is the simple network from Experiment 006, averaged over 3 copies.** The
   very best score belonged to a bigger, longer-trained network, but only by 0.0199 bpm,
   just inside the 0.02 cut-off, so the simpler one won. Honestly, it was a near coin-flip
   between almost identical models.
2. **Bigger or longer-trained networks barely helped** (at most 0.02-0.03 bpm). Averaging 3
   copies helped a bit more, every time.
3. **Re-tuning the trees didn't close the gap.** The chosen network beat the original trees
   by about 0.17 bpm (6.82 vs 6.99), in all five groups of people, and also on people with
   only 1-3 earlier runs.

## Experiment 008: the final exam

We trained the chosen model on the practice data, wrote down beforehand what would count as
passing (beating the decision trees, clearly, not by luck), saved that to the project
history, and only then opened the locked final-exam set: 78 people no model had ever seen.

| Model | Average error (bpm) |
| --- | --- |
| One formula for everyone | 14.05 |
| Personal offset | 9.07 |
| Decision trees | 7.44 |
| **Chosen network** | **7.14** |

**What we learned:**

1. **It passed.** The chosen network beat the trees by 0.30 bpm on brand-new people, and
   the range we're sure about (0.09 to 0.63 bpm) doesn't include zero. About 3 in 4 people
   were predicted better.
2. **Don't read too much into "0.30".** The practice data said 0.17. With only 78 people the
   final exam's range is wide, so "about 0.2 to 0.3 bpm better" is the honest version.
3. **Knowing the person still matters most.** Their own history takes the error from about
   14 to about 7 bpm, on people the models had never seen.
4. **The exam is now used up.** We can't tune anything on it any more; a new model would need
   new, unseen data.

## What we don't know yet

- Whether any of this says anything about **fitness** or VO2 max. We can't check without
  lab measurements.
- How well it works for **truly brand-new users**. Experiment 005's people had few usable
  runs but many earlier unusable ones.

## What's next

Experiments 001 to 008 are checked and saved to the project history (privately; the data
itself is never uploaded).

The heart-rate part is done. The big open question is still fitness: to learn anything about
VO2 max we need data with real lab measurements, which this dataset doesn't have. Another
option is checking the finished model on a different heart-rate dataset.
