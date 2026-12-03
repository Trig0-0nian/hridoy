# Model card: Hridoy murmur CNN

**What it is.** A 4-block convolutional network (46,609 weights) that reads 4 s of heart-band log spectrogram (31 to 766 Hz) and outputs the probability that a murmur is audible. Site score = mean over half-overlapping windows; child score = loudest site. A fixed rule turns the child score and a recording-quality score into Refer, Re-record or No murmur found.

**Intended use.** Triage support for a trained health worker who has already recorded a child's heart with an electronic stethoscope: deciding which children a clinician should listen to first and consider for echocardiography.

**Not intended for.** Diagnosis. Ruling heart disease out (many abnormal hearts have no murmur). Adults, neonates, or recordings from devices it was not tested on. Use without a clinician to follow up referrals. Mass screening of low-prevalence populations without a second step.

**Training data.** 706 children (2,165 labelled site recordings) from CirCor DigiScope v1.0.3. See `DATA_CARD.md`.

**Decision rule** (chosen on 5-fold cross-validation only): refer if child score ≥ 0.528 (90% cross-validated sensitivity); re-record if below that and the best recording's quality < 0.338 (bottom 10% of training children).

**Performance, locked test set (219 labelled children).**

| Metric | Value (95% CI) |
|---|---|
| AUROC | 0.916 (0.855 to 0.968) |
| Sensitivity | 86.7% (73.8 to 93.7), 39/45 |
| Specificity | 87.9% (82.3 to 92.0), 153/174 |
| Grade I/VI sensitivity, all 942 children | 82% (73 to 88), 85/104 |
| Grade II/VI and III/VI sensitivity, all 942 children | 100% (28/28, 46/46) |
| Referred or re-recorded per 100 children screened | 35.6 |

**Known failure modes.** Soft grade I/VI murmurs; noisy recordings (sensitivity 78% in the lowest-quality third); children whose heart disease makes no murmur; low prevalence (PPV 27% at 5% prevalence).

**Risks.** A miss can delay an echocardiogram for a child with a structural defect. A false referral costs a family time, money and worry and uses scarce clinic capacity. A "No murmur found" must never be read as "healthy heart".

**Reproducibility.** Seed 42; CPU training 42 minutes; weights in `models/cnn_final.pt`; browser port matches Python to 1.1e-7.
