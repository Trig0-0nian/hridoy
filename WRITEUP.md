# Hridoy: heart-murmur triage for children, tested on a locked test set

**Tagline:** A stethoscope recording in, Refer / Re-record / No murmur found out, with the evidence for every answer. Runs in the browser.

## The problem and who has it

A heart murmur in a child can be the first sign of a hole in the heart, a narrow or leaking valve, or rheumatic heart disease, which is still the most common acquired heart disease of children and young people in low- and middle-income countries. The knowledge of what a murmur sounds like is old and well taught. What is missing is attention: a trained ear next to every child. Where I live, in Bangladesh, a child is much more likely to meet a health worker with a stethoscope than a paediatric cardiologist.

Hridoy (হৃদয়, Bangla for "heart") is for that health worker. They record the heart at the four standard chest sites. Hridoy listens to every recording and says which children a clinician should hear first.

## What it does

For each recording, Hridoy computes a heart-band spectrogram, a recording-quality score and a murmur score from a small CNN. The child's score is the loudest site. A rule fixed before testing then decides:

* **Refer** if the score is at least 0.528 (set on cross-validation to catch 90% of murmurs)
* **Re-record** if it is lower but even the best recording is noisy (quality below 0.338)
* **No murmur found** otherwise

Bad audio can only turn an all-clear into a re-record. It can never hide a referral. The demo shows six children from the locked test set, chosen to include a missed murmur and a false referral, plus an upload box for your own recordings.

## Method

* **Data:** CirCor DigiScope v1.0.3 (PhysioNet, ODC-By): 942 rows, 3,163 recordings, 20 hours, from mass screening in Northeast Brazil. Every file is checked against PhysioNet's SHA-256 list.
* **Leak-free split:** 70 children appear twice (both campaigns), so I group by child (872 children), stratify on murmur x outcome, and lock 25% (236 children) as the test set before any training.
* **Signal processing:** 64 ms Hann frames every 20 ms, log power from 31 to 766 Hz, standardised per recording. Quality score = autocorrelation peak of the 31 to 156 Hz envelope at heart-rate lags (40 to 214 bpm).
* **Model:** 4-block CNN, 46,609 weights, on 4 s windows; trained with crops, SpecAugment-style masking and class weighting; 5-fold cross-validation for out-of-fold predictions, then one final model. Site score = mean over windows; child score = loudest site.
* **Baselines:** refer everyone, refer no one, and a random forest on demographics plus per-site signal statistics (the idea behind the official PhysioNet example classifier).
* **Browser:** the FFT, spectrogram, quality score and CNN are re-implemented in plain JavaScript; they match Python to a largest difference of 1.1e-7 on 40 held-out recordings.

## Evaluation

**Task:** child-level murmur detection (expert label Present vs Absent). Unknown children are reported separately because there is no right answer for them. **Reference:** the CirCor expert annotations and the cardiologist's overall outcome. **Measurement:** thresholds chosen only on 5-fold cross-validation inside 706 training children; the locked test set opened once; Wilson intervals for proportions, 2,000-resample child-level bootstrap for AUROC and cost; seed 42 throughout.

| Locked test set | Hridoy | Random forest | Refer everyone |
|---|---:|---:|---:|
| AUROC (95% CI) | **0.916** (0.855 to 0.968) | 0.748 (0.654 to 0.837) | |
| Sensitivity | **86.7%** (39/45) | 93.3% (42/45) | 100% |
| Specificity | **87.9%** (153/174) | 20.1% (35/174) | 0% |
| Referred per 100 children | **35.6** | 81.8 | 100 |
| Murmurs missed per 100 children | 2.5 | 1.3 | 0 |
| PhysioNet 2022 cost per child | 15,479 | **11,806** | 14,841 |

**What the result means.** Hridoy sends fewer than half as many children for a closer look as the baseline does (36 against 82 per 100), while catching almost as many murmurs (39 against 42 of 45). Every one of its 6 test misses was a soft grade I/VI murmur; grades II and III were caught every time (all 942 children: 28/28 and 46/46, grade I/VI 85/104). Against the world: the 2022 PhysioNet Challenge's best murmur entry scored 0.780 weighted accuracy on its hidden test set and fifth place 0.767; Hridoy scores 0.767 on my locked test set. Different test sets, so that is context, not a ranking.

**Where it stops being useful.** A murmur is not a diagnosis. 114 test children had an abnormal heart on the cardiologist's full assessment and only 37 had an audible murmur, so under the PhysioNet cost model, which charges heavily for every missed abnormal heart, murmur-only triage costs more than referring everyone. Positive predictive value is 65% at this test set's prevalence but 27% at 5% and 3.5% at 0.5%, so mass screening would mostly produce false alarms. Sensitivity falls to 78% in the noisiest third of recordings.

## Who benefits, and who could be harmed

* **Benefits:** health workers who screen many children but cannot get a cardiologist to listen to each one, and children whose murmur would otherwise wait for a specialist visit.
* **Harmed by a miss:** a child with a soft murmur from a real defect who is told "no murmur found" and does not get an echocardiogram. Also a child with heart disease but no murmur, who will pass Hridoy just as they would pass a stethoscope.
* **Harmed by a false referral:** families who travel, pay and worry for nothing (21 of 174 test children without a murmur), and a scarce echo clinic that fills up.

## Limitations

* One dataset, one region, one recording setup; phone stethoscopes and other populations are untested.
* Labels are expert listening, not echocardiography.
* Only 6 neonates in the data: nothing can be said about newborns.
* The re-record rule is unproven: on the test set it rescued none of the 6 misses (in cross-validation it rescued 3 of 13).
* The test set is modest (45 murmurs), so intervals are wide.

## What I would do with another month

1. Record children who are getting an echocardiogram anyway at a paediatric cardiology clinic in Dhaka (with ethics approval and consent), to measure pathological versus innocent murmurs against echo.
2. Test and adapt the model on low-cost digital and phone stethoscopes.
3. Add heart-cycle segmentation so the model compares systole with diastole directly, aimed at soft murmurs.
4. Prove or drop the re-record rule with children who are actually re-recorded.
5. A Bangla interface with live recording guidance that works offline.

## Built with

Python, PyTorch, NumPy, SciPy, pandas, scikit-learn, Matplotlib, plain JavaScript (Web Audio, Canvas), Google Colab.

## Attribution

Data: Oliveira J. et al., The CirCor DigiScope Phonocardiogram Dataset v1.0.3, PhysioNet (2022), doi:10.13026/tshs-mw03, ODC-By 1.0; Oliveira J.H. et al., IEEE JBHI (2021), doi:10.1109/JBHI.2021.3137048. Cost model and Challenge results: Reyna M.A. et al., PLOS Digital Health (2023). PhysioNet: Pollard T. et al., Nature Health (2026). Clinical background: Islam & Majumder, Indian Heart Journal (2016). Fonts: Atkinson Hyperlegible, Hanken Grotesk, Inter (SIL OFL). AI tools: I used Claude (Anthropic) as an AI assistant to help write the code, the browser demo and the documentation.
