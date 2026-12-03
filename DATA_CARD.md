# Data card: CirCor DigiScope v1.0.3 as used in Hridoy

**Source.** The CirCor DigiScope Phonocardiogram Dataset, version 1.0.3, PhysioNet (2022), https://doi.org/10.13026/tshs-mw03. Open access, Open Data Commons Attribution License v1.0.

**Collection.** Two mass screening campaigns in Northeast Brazil (July to August 2014 and June to July 2015). Electronic auscultation at up to four standard sites: AV (aortic), PV (pulmonary), TV (tricuspid), MV (mitral), plus Phc for any other site. Recordings are 4 kHz, 5 to 65 s long (median 21.5 s).

**What I use.** The public training set: 942 rows, 3,163 recordings, 20.1 hours. I verified all 3,163 .wav files and `training_data.csv` against PhysioNet's SHA-256 list (`splits/SHA256SUMS_circor_v1.0.3.txt`).

**Labels.**
* *Murmur:* Present (179), Absent (695), Unknown (68, the expert could not decide). Present children also have the sites where the murmur was heard, the loudest site, timing, shape, pitch, quality and grade (systolic Levine I/VI 104, II/VI 28, III/VI or louder 46; one diastolic-only).
* *Outcome:* the cardiologist's overall assessment, Normal (486) or Abnormal (456).
* *Ages:* neonate 6, infant 126, child 664, adolescent 72, not recorded 74 (70 of them pregnant patients).

**Repeat children.** 70 children took part in both campaigns and appear twice (140 rows), linked by `Additional ID`. I keep both rows of a child on the same side of every split, so there are 872 independent children.

**Split.** Grouped by child, stratified on murmur x outcome, seed 42: 706 training children in 5 cross-validation folds, 236 locked test children (45 Present, 174 Absent, 17 Unknown). File: `splits/patient_split.csv`. Fingerprint of the sorted test IDs (first 16 hex of SHA-256): `b6bff9b87ac6ebe9`.

**Site-level labels.** A recording is positive only if the child has a murmur and the expert heard it at that site (499 recordings). Recordings from other sites of a murmur child (117, "Absent_at_site") and from Unknown children (156) are not used for training, but they are scored at test time like every other recording.

**What this data cannot tell me.**
* One region, one programme, one recording setup. Results may not carry over to cheap phone-based stethoscopes, noisy wards or other populations.
* Murmur labels come from expert listening, not from echocardiography. Murmur and disease differ: 263 children with no murmur had an abnormal outcome, and 29 children with a murmur had a normal one.
* Only 6 neonates, so nothing can be said about the newborn period.
* Small subgroups (grade II/VI, adolescents, neonates) give wide confidence intervals.
