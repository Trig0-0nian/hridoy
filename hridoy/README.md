<p align="center"><img src="assets/logo.png" alt="Hridoy" width="420"></p>

# Hridoy: heart-murmur triage for children, tested on a locked test set

**Hridoy** (হৃদয়, Bangla for "heart") listens to a child's stethoscope recordings from up to four chest sites and answers **Refer**, **Re-record**, or **No murmur found**. It runs fully in the browser.

* **Live demo:** https://claude.ai/artifact/QmifWC3VMjffNE8ACCVYBR (the same page is in [`docs/`](docs/) and can be served with GitHub Pages)
* **Demo video:** [`assets/hridoy_demo.mp4`](assets/hridoy_demo.mp4) (95 s)
* **Rerun everything:** [`notebooks/Hridoy_reproduce_in_Colab.ipynb`](notebooks/Hridoy_reproduce_in_Colab.ipynb), Runtime > Run all

**Headline result.** On 219 children the model never saw during training or tuning, Hridoy caught **39 of 45 murmurs** (sensitivity 86.7%, 95% CI 73.8 to 93.7) and cleared **153 of 174** children without a murmur (specificity 87.9%, 82.3 to 92.0). AUROC 0.916 (0.855 to 0.968) against 0.748 (0.654 to 0.837) for a random forest baseline. All 6 misses were soft grade I/VI murmurs. And one result goes against me: a murmur is not a diagnosis, and under the PhysioNet 2022 cost model murmur-only triage costs more per child than referring everyone. I report that below instead of hiding it.

<p align="center"><img src="results/figures/roc_test.png" width="380"> <img src="results/figures/sensitivity_by_grade.png" width="440"></p>

---

## 1. The problem and who has it

Care is bottlenecked on attention, not knowledge. Doctors know what a heart murmur sounds like and what it can mean: a hole between the heart's chambers, a narrow or leaking valve, or the valve damage of rheumatic heart disease, which is still the most common acquired heart disease of children and young people in low- and middle-income countries (Islam & Majumder, 2016). What is scarce is a trained ear next to every child. In many places, including Bangladesh where I live, a child is far more likely to meet a health worker with a stethoscope than a paediatric cardiologist.

Hridoy is for that health worker. It does not replace the cardiologist. It decides which children should go to one first.

## 2. What it does

1. The health worker records the heart at the four standard sites (aortic, pulmonary, tricuspid, mitral).
2. For each recording Hridoy computes a heart-band spectrogram, a **quality score** (how regularly the beat repeats) and a **murmur score** from a small CNN.
3. The child's score is the loudest site. Then a fixed rule decides:

| If | Then | Why |
|---|---|---|
| child score ≥ 0.528 | **Refer** | threshold chosen on cross-validation to catch 90% of murmurs |
| score < 0.528 and best quality < 0.338 | **Re-record** | a quiet recording of bad audio is not proof of a quiet heart |
| otherwise | **No murmur found** | |

Bad audio can only turn an all-clear into a re-record. It can never hide a referral.

## 3. Evaluation

**What I measure.** Child-level detection of a heart murmur (expert label Present vs Absent). Children the expert could not label ("Unknown") have no right answer, so I report what Hridoy does with them separately.

**Reference.** The CirCor DigiScope expert annotations (murmur, grade, sites) and the cardiologist's overall outcome (Normal/Abnormal).

**How I measure it.**
* **Leak-free split.** 942 rows belong to 872 distinct children: 70 children took part in both screening campaigns and appear twice (140 rows, linked by `Additional ID`). I group them so no child sits on both sides of any split. I stratify on murmur x outcome.
* **Locked test set.** 25% of children (236) were set aside before any training: [`splits/patient_split.csv`](splits/patient_split.csv), fingerprint `b6bff9b87ac6ebe9`. I opened it once, after the decision rule was frozen.
* **Model choice and thresholds** use only 5-fold cross-validation inside the other 706 children.
* **Metrics.** Sensitivity and specificity with Wilson 95% intervals; AUROC with a bootstrap 95% interval (2,000 child-level resamples, seed 42); referrals and missed murmurs per 100 children screened; the PhysioNet 2022 Challenge cost per child; the Challenge's murmur weighted accuracy; positive predictive value at other prevalences.
* **Baselines.** Refer everyone, refer no one, and a random forest on age, sex, height, weight, pregnancy and simple per-site signal statistics (the idea behind the official PhysioNet example classifier).

### Results on the locked test set

| | Hridoy CNN | Random forest | Refer everyone | Refer no one |
|---|---:|---:|---:|---:|
| AUROC (95% CI) | **0.916** (0.855 to 0.968) | 0.748 (0.654 to 0.837) | | |
| Sensitivity | **86.7%** (39/45) | 93.3% (42/45) | 100% | 0% |
| Specificity | **87.9%** (153/174) | 20.1% (35/174) | 0% | 100% |
| PPV / NPV | 65.0% / 96.2% | 23.2% / 92.1% | | |
| Referred per 100 children¹ | **35.6** | 81.8 | 100 | 0 |
| Murmurs missed per 100 children | 2.5 | 1.3 | 0 | 19.1 |
| PhysioNet cost per child² | 15,479 | **11,806** | 14,841 | 24,188 |
| Weighted accuracy (Challenge metric) | **0.767** | 0.544 | | |

¹ All 236 test children; Hridoy's count includes the 19 asked to re-record. ² Reyna et al. 2023 cost model, lower is better; 95% CI for Hridoy 12,814 to 17,914.

**Cross-validation (706 training children):** AUROC 0.963, sensitivity 90.3% (121/134), specificity 90.8% (473/521). The test set came out a little lower on both, inside its intervals.

**Against the world.** The 2022 PhysioNet Challenge was built on CirCor. On its hidden test set the best murmur entry (HearHeart) scored 0.780 weighted accuracy and fifth place 0.767. Hridoy scores 0.767 on my locked test set. The test sets are different, so this is context, not a ranking.

<p align="center"><img src="results/figures/score_distribution_test.png" width="600"></p>

## 4. Where it fails, and when it stops being useful

* **Soft murmurs.** Grade I/VI murmurs were caught 82% of the time across all 942 children (85/104; out-of-fold for training children, held-out for test). Grades II/VI and III/VI: 100% (28/28 and 46/46). On the test set: 19/25, 7/7, 13/13. All 6 test misses were grade I/VI.
* **Noisy recordings.** Sensitivity was 78% in the lowest-quality third, 87% in the middle and 96% in the best (all 942 children).
* **A murmur is not a diagnosis.** 114 test children had an abnormal heart on the cardiologist's full assessment, but only 37 had a murmur the expert could hear. Hridoy referred 52 of the 114. That is why murmur-only triage costs more than referring everyone under the PhysioNet cost model, which charges heavily for every missed abnormal heart. Hridoy answers "is there a murmur?" well. It must not be used to rule heart disease out.
* **The re-record rule is not proven.** On the test set it asked for 19 re-records and rescued none of the 6 misses (all 6 had clean enough audio). In cross-validation it rescued 3 of 13 murmurs that scored below the line, and it fired 2.4 times as often in expert-undecided children (21.6%) as in children without a murmur (9.0%).
* **Low prevalence.** At the test sensitivity and specificity, positive predictive value is 65% at this test set's prevalence (20.5%), 44% at 10%, 27% at 5%, 13% at 2% and 3.5% at 0.5%. In mass school screening most referrals would be false alarms.
* **Neonates.** Only 6 in the whole dataset. I cannot say anything about the newborn period.
* **One dataset, one setup.** Northeast Brazil, 2014 and 2015, one electronic stethoscope setup, expert-listening labels. Phone stethoscopes and other populations are untested.

Every subgroup with its interval is in [`results/failure_analysis.csv`](results/failure_analysis.csv).

## 5. Who benefits, and who could be harmed

* **Benefits:** health workers who screen many children but cannot get a cardiologist to listen to each one, and the children whose murmur would otherwise wait for a specialist visit that never comes.
* **Harmed by a miss:** a child with a soft murmur from a real defect who is told "no murmur found" and does not get an echocardiogram. In this evaluation that risk sits almost entirely with grade I/VI murmurs. A second harm is false reassurance: a child with heart disease but no murmur will pass Hridoy, as they would pass a stethoscope.
* **Harmed by a false referral:** families who travel, pay and worry for nothing (21 of 174 test children without a murmur were referred), and a scarce echo clinic that fills up.

## 6. Reproduce it

**In Google Colab (no install):** open `notebooks/Hridoy_reproduce_in_Colab.ipynb`, set `REPO_URL` to this repository in the first cell, then Runtime > Run all. Fast mode (about 10 minutes) uses my saved weights and reproduces the numbers above exactly; full mode retrains the CNN.

**Locally:**
```bash
pip install -r requirements.txt
export HRIDOY_DATA_DIR=/path/to/circor        # where the data will go
python scripts/00_download_data.py            # PhysioNet download + SHA-256 check of all 3,163 .wav files
python scripts/01_prepare.py                  # uses the committed split; caches spectrograms and quality
python scripts/02_baselines.py                # random forest, 5-fold CV
python scripts/03_train_cnn.py                # optional: 5-fold CV + final CNN (42 min on 2 CPU cores)
python scripts/04_evaluate.py                 # freezes the rule on CV, then opens the test set
python scripts/05_export_web.py               # writes docs/model.json, examples.json, results.json
python scripts/06_parity_check.py             # browser code vs Python on 40 held-out recordings
```
Every setting is in [`src/hridoy/config.py`](src/hridoy/config.py). Seed 42 everywhere. The versions I used are in [`results/environment.json`](results/environment.json). The browser code matches Python to a largest score difference of 1.1e-7 ([`results/parity_check.json`](results/parity_check.json)).

## 7. How it works

* **Signal.** 4 kHz audio, 64 ms Hann frames every 20 ms, log power in bins from 31 to 766 Hz (where heart sounds and murmurs live), standardised per recording so stethoscope gain does not matter.
* **Quality score.** The 31 to 156 Hz energy envelope (where S1 and S2 sit) is autocorrelated over lags of 0.28 to 1.5 s (40 to 214 beats per minute). A clean heartbeat repeats; talking, rubbing and crying do not.
* **Labels.** A recording is positive only if the child has a murmur and the expert heard it at that site. Recordings from other sites of a murmur child, and Unknown children, are not used for training.
* **Model.** A 4-block CNN (16, 32, 48, 64 channels; 46,609 weights) on 4 s windows (48 bins x 197 frames), BatchNorm, global average pooling, dropout 0.3. AdamW, one-cycle learning rate 2e-3, 40 epochs, two random crops per recording per epoch, SpecAugment-style masking, positive-class weighting.
* **Aggregation.** Site score = mean probability over half-overlapping 4 s windows. Child score = loudest site.
* **Browser.** [`docs/hridoy_core.js`](docs/hridoy_core.js) repeats the FFT, spectrogram, quality score and CNN (BatchNorm folded into the convolutions) in plain JavaScript. No audio leaves the device.

## 8. Repository map

```
src/hridoy/        config, signal processing, data and split, CNN, metrics, baseline features
scripts/           00 download -> 01 prepare -> 02 baseline -> 03 CNN -> 04 evaluate -> 05 export -> 06 parity
splits/            the locked child-level split and PhysioNet's SHA-256 list for v1.0.3
models/            final CNN weights and the baseline random forest
results/           all metrics (JSON/CSV), out-of-fold and test predictions, figures
docs/              the browser demo (GitHub Pages ready)
notebooks/         one-click Colab reproduction
assets/            logo files and the demo video
DATA_CARD.md       what the data is and what it cannot tell me
MODEL_CARD.md      intended use, not intended use, performance, risks
```

## 9. With another month

1. **Echo as the reference.** Partner with a paediatric cardiology clinic in Dhaka to record children who are getting an echocardiogram anyway, with ethics approval and consent, so I can measure pathological versus innocent murmurs instead of expert listening.
2. **Cheap hardware.** Test the same model on low-cost digital and phone stethoscopes and fine-tune for the change in device response.
3. **Soft murmurs.** Add heart-cycle segmentation so the model compares systole with diastole directly, and try an ensemble aimed at grade I/VI.
4. **Prove or drop the re-record rule** with a prospective set where children are actually re-recorded.
5. **A Bangla interface** with live recording guidance, working offline as a phone web app.

## 10. Attribution

* **Data:** Oliveira J. et al. *The CirCor DigiScope Phonocardiogram Dataset* (version 1.0.3). PhysioNet (2022). https://doi.org/10.13026/tshs-mw03. Open Data Commons Attribution License v1.0. Original paper: Oliveira J.H. et al. *The CirCor DigiScope Dataset: From Murmur Detection to Murmur Classification.* IEEE Journal of Biomedical and Health Informatics (2021). https://doi.org/10.1109/JBHI.2021.3137048. The excerpts in `docs/examples.json` are the first 10 s of six test children's recordings from this dataset. `splits/SHA256SUMS_circor_v1.0.3.txt` is PhysioNet's checksum file for this version.
* **PhysioNet:** Pollard T. et al. *PhysioNet as a global platform for biomedical research.* Nature Health (2026).
* **Cost model and weighted accuracy:** Reyna M.A. et al. *Heart murmur detection from phonocardiogram recordings: The George B. Moody PhysioNet Challenge 2022.* PLOS Digital Health 2(9): e0000324 (2023). Challenge scores quoted from the official results tables.
* **Clinical background:** Islam A.K.M.M., Majumder A.A.S. *Rheumatic fever and rheumatic heart disease in Bangladesh: A review.* Indian Heart Journal 68(1): 88 to 98 (2016).
* **Libraries:** PyTorch, NumPy, SciPy, pandas, scikit-learn, Matplotlib, joblib (BSD-style licences).
* **Fonts:** Atkinson Hyperlegible (Braille Institute) and Hanken Grotesk on the demo page, Inter Display for the logo wordmark, all SIL Open Font License.
* **AI tools:** I used Claude (Anthropic) as an AI assistant to help write the code, the browser demo and the documentation.

## 11. License

Code: MIT ([LICENSE](LICENSE)). Data excerpts: ODC-By 1.0, as above. Hridoy is a research prototype, not a medical device, and it does not diagnose.
