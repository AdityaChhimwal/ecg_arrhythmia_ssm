# State Space Model and ECG Based Arrhythmia Classification

**Abstract**—We compare four lightweight classifiers for annotated electrocardiogram beats using a patient-disjoint development split. Forty MIT-BIH recordings from 39 patients met the two-lead criterion. Each classifier received identical 216-sample windows from each lead. On 14,449 validation beats, the CNN achieved the highest macro-F1 (0.3197) in the matched three-epoch comparison. The convolutional selective state space hybrid achieved 0.3061. At 0 dB, mean macro-F1 across three paired synthetic-noise draws fell to 0.2667 for the CNN and 0.0308 for the hybrid. In a separate eight-epoch comparison on the same six validation patients, the hybrid averaged 0.3077 clean and 0.1280 at 0 dB after clean training. With synthetic noise augmentation, the two-seed means were 0.3221 and 0.2874. The training noise included 0 dB. Independent test evaluation is reserved for the final protocol.

**Keywords**—electrocardiogram, heartbeat classification, patient-disjoint evaluation, convolutional neural network, selective state space model

## I. Introduction

We study a practical question in heartbeat classification. Given the waveforms from two electrocardiogram (ECG) leads around an annotated beat, can a compact model assign the correct beat group for a patient it has never seen? Each example has one reference location and one target. The model receives only the cropped waveform.

Our evaluation keeps each patient in a single partition. This matters because a patient contributes many beats with similar shapes. We also count how many patients contribute examples of each class. For example, the six validation beats in group Q come from only two people, which limits the conclusions that can be drawn about this group.

We compare a convolutional neural network (CNN), a selective state space model (SSM), a Transformer and a CNN–SSM hybrid under a shared protocol. The primary measure is macro-F1. We examine class-wise errors, changes under controlled noise, model size and CPU inference time to determine whether adding a selective state block improves the trade-off on short ECG windows.

## II. Literature Survey

### A. Patient separation and class imbalance

The MIT-BIH Arrhythmia Database [1] contains 48 recordings from 47 people. The original study [2] describes its development, and PhysioNet [3] distributes the data. Records 201 and 202 come from one person. Keeping them together prevents the same patient from contributing to both training and evaluation.

De Chazal et al. [4] used waveform shape and beat intervals on 44 nonpacemaker recordings. For supraventricular ectopic beats (S), sensitivity was 75.9% and precision was 38.5%. The difference illustrates how a detector can find many S beats while raising many false alarms.

Q. Feng et al. [5] combined waveform and rhythm features with an ensemble for minority classes. They reported 93.39% macro-F1 under intra-patient evaluation and 61.60% under inter-patient evaluation. Patient separation therefore matters when interpreting a score.

### B. Comparing heartbeat classifiers

Z. Li et al. [6] used a two-lead residual CNN. Zhou and Wang [7] combined convolutions with a Transformer. In their second experiment, F1 was 97.6% for ventricular ectopic beats and 87.7% for S beats. Reporting each class reveals differences that an overall score can hide.

G. Li et al. [8] reported 99.52% accuracy for TransECG-Net. Their split allowed beats from one person in several subsets. Their five labels were N, L, R, A and V. Our mapping combines N, L and R, assigns A to S and also includes fusion (F) and other beats (Q). The scores answer different questions.

Elsheikhy et al. [9] evaluated a CNN with channel attention on MIT-BIH and INCART. On INCART, overall accuracy reached 99.48%, yet F1 was 41.79% for F and 0% for Q. We report how many beats and patients support each group.

### C. What the model sees

PathFusion-Net combined ECG images and signals. T. Feng et al. [10] reported 75.7% precision and 92.3% recall for S on MIT-BIH. Zhang et al. [11] combined waveforms with 34 clinical features in MKP-ECG. Both studies used four classes. Our five-group comparison gives every model the same two waveforms without extra rhythm features.

Gu and Dao [12] introduced Mamba, a state space model (SSM) whose dynamics depend on its input. Qiang et al. [13] applied a bidirectional SSM to ECG recordings. Jiang et al. [14] varied the use of MixUp during training on 12-lead ECGs. These studies motivate testing whether an SSM helps on a much shorter input and whether adding noise during training improves performance.

### D. Research gap and contribution

Ozturk and Cetintas [15] compared models on 101,315 MIT-BIH beats in four groups with patient-wise splitting. Their IEEE abstract reports 85.91% accuracy and 0.3718 macro-F1 for CNN–Mamba, versus 87.84% and 0.4320 for CNN–BiLSTM. Their hybrid ran faster than their CNN. The abstract gives insufficient detail to compare that timing directly with ours.

Park et al. [16] tested three convolutional models with recorded noise, an external database and an embedded processor. They found that including record 201 in training when 202 was in the test set raised estimates of S recall. This finding reinforces the need to group records by patient.

Our question is whether adding a selective state block to a CNN improves five-group classification enough to justify its CPU cost on 0.60-second beats. We compare four models on the same patients and track which individual beats change from correct to incorrect under identical synthetic noise. This distinguishes robustness gains from improvements in minority-class recall.

The MIT-BIH Noise Stress Test Database [17] provides recorded baseline wander, muscle artefact and electrode motion. The original study concerns arrhythmia detectors [18]. Our Phase 1 noise tests used synthetic disturbances with fixed reference locations. Recorded artefacts remain a Phase 2 comparison.

## III. Methodology

### A. Cohort and reference labels

We used the MIT-BIH Arrhythmia Database v1.0.0 [1]. The audit checked the header, waveform and annotation file checksums for each recording. To give both channels consistent meanings, we retained recordings containing MLII and V1, ordered by lead name. This gave 40 recordings from 39 patients at 360 Hz. We assigned one target to each reference-located beat. The original symbols N, L, R, e and j map to group N. A, a, J and S map to S. V and E map to V. F maps to F. We use the AAMI grouping approach in [4] and map the original paced, paced-fusion and unclassifiable symbols /, f and Q to Q. Our retained-pacing cohort differs from the nonpacemaker cohort in [4]. We excluded nonbeat events and beats without a complete window. The development cohort retains paced recordings and contains 94,142 eligible beats. We record both the source symbol and the number of patients supporting each class.

### B. Partitioning and input construction

Before fitting models, we allocated 27 patients to training, six to validation and six to testing. Records 201 and 202 belong to one patient and share a partition. The assignment used label counts to preserve minority support. Record 217 supplies the only paced-fusion examples and was assigned to training. Record 107 was assigned to testing. The split is therefore a deliberately constrained assessment of this cohort. Training, validation and test contain 63,573, 14,449 and 16,120 eligible beats, respectively. The six validation Q beats represent unclassifiable annotations from two people. These counts describe the split and do not measure predictive performance.

We filtered each continuous two-lead record with a forward-backward Butterworth bandpass designed with order argument four and critical frequencies of 0.5 and 40 Hz. This is an offline procedure. For reference sample s, the crop begins at s minus 72 and ends immediately before s plus 144. Each input therefore contains 216 samples per lead, or 0.6 seconds. We centered and scaled each channel using its own crop mean and standard deviation, with a lower bound of 0.00000001 on the denominator. This crop normalization fits no cross-record parameters. Only training counts enter the class weights. Validation and test patients supply no optimizer updates.

### C. Models and selection

The training-majority classifier provides a reference for the effect of class imbalance. The implemented CNN applies three one-dimensional convolutions with 16, 32 and 48 output channels and kernels of lengths seven, five and three. ReLU follows each convolution. The first two stages halve the temporal dimension by max pooling. Adaptive average pooling produces six positions per channel, and a linear layer returns five logits. The pilot used AdamW with learning rate and weight decay both 0.001, batch size 256 and class weights proportional to the inverse square root of training support. Across five epochs we retained the earliest checkpoint attaining the highest validation macro-F1. A 20-beat memorization check used a separate initialization.

The matched development comparison used identical inputs, training-derived weights, minibatch order and checkpoint selection for all four models. The standalone Mamba-style SSM and Transformer project 27 eight-sample patches. The Transformer adds learned token positions. The hybrid converts the waveform to 27 CNN feature tokens before its selective state block [12]. The CPU implementation uses an unfused scan checked against a sequential recurrence in the forward and backward passes. We trained each architecture for three epochs with AdamW, batch size 128 and shared seed 20261127. The earliest highest validation macro-F1 selected each checkpoint, and rerunning it reproduced its confusion matrix. We will freeze the final tuning and seed budgets before held-out scoring. A matched-capacity CNN and removal of either hybrid stage will test whether a gain depends on the component or on capacity. A separate timing-feature ablation will keep the architecture and patient split fixed.

### D. Metrics, perturbations and computational cost

We pool beat predictions into a five-by-five matrix with reference classes in rows. Primary macro-F1 averages class F1 over classes with positive reference support. Balanced accuracy averages their recalls. We also report overall accuracy, class precision, recall, F1, support and contributing patients. With no predictions for a class, the scorer records precision as zero by convention. With zero reference support, recall and F1 are undefined and the class is omitted from their averages. We will name all averaged classes, retain false-positive counts and examine errors by patient. The held-out test will be scored after the models and selection rules are frozen.

The development noise sweep added synthetic 0.5–40 Hz Gaussian noise after crop normalization. Each beat and lead was perturbed at +24, +12, +6, 0 and −6 dB using per-beat, per-lead RMS. Three deterministic draws were shared across architectures and scaled across levels, giving 60 validation trials.

We repeated the comparison for eight epochs with seeds 20261127 and 20261128, with and without training noise. Each augmented training beat had a 50% probability of receiving a perturbation at 0, 6, 12 or 24 dB, selected uniformly. Each architecture used the same minibatch order and matched perturbations within a seed. Independent evaluation draws were used at validation. We selected the earliest highest clean validation macro-F1 and averaged the three draws per SNR within each seed before averaging the seeds. A compact 1D ResNet [6] is planned as an additional Phase 2 baseline.

For Phase 2 we propose baseline-wander, muscle-artifact and electrode-motion segments from the MIT-BIH Noise Stress Test Database [17]. Each clean beat will be paired with identical noise segments across models at proposed signal-to-noise ratios of 12, 6 and 0 dB, plus its clean control. We will use disjoint noise intervals for development and final evaluation. In the proposed filtered-signal protocol, we filter continuous noise with the ECG filter, center the aligned noise segment, then scale it per lead so that the ratio of mean-square centered clean signal to added noise power equals 10 raised to SNR/10. We will verify achieved SNR before crop normalization and report counts of zero-power segments that cannot be scaled. A separate clean-only versus noise-augmented training comparison will use disjoint development and evaluation noise intervals, an identical perturbation setup at evaluation and training-partition examples only for augmentation. The comparison will report paired changes in macro-F1 and class recall. This procedure simulates additive noise in the specified signal domain.

For each development model we recorded trainable parameters, serialized weights in bytes and batch-one inference time at the same precision, device and thread settings. The three-epoch timing protocol used 50 warm-ups and 500 timed forward passes, excluding input loading and preprocessing. The measurements give the median and 95th percentile. Further backend comparisons will use synchronized accelerator timings where applicable. External testing on INCART is conditional on a documented lead mapping, compatible annotation meanings, sampling-rate conversion and adequate patient support per class. A missing class or a change from modified to standard lead II will be reported explicitly. The final assessment will examine the measured gains, minority errors and costs together.

## References

[1] G. Moody and R. Mark, “MIT-BIH Arrhythmia Database,” PhysioNet, ver. 1.0.0, 2005, doi: 10.13026/C2F305.

[2] G. B. Moody and R. G. Mark, “The impact of the MIT-BIH Arrhythmia Database,” IEEE Eng. Med. Biol. Mag., vol. 20, no. 3, pp. 45–50, 2001, doi: 10.1109/51.932724.

[3] T. Pollard et al., “PhysioNet as a global platform for biomedical research,” Nat. Health, vol. 1, no. 8, pp. 792–795, 2026, doi: 10.1038/s44360-026-00096-z.

[4] P. de Chazal, M. O’Dwyer, and R. B. Reilly, “Automatic classification of heartbeats using ECG morphology and heartbeat interval features,” IEEE Trans. Biomed. Eng., vol. 51, no. 7, pp. 1196–1206, 2004, doi: 10.1109/TBME.2004.827359.

[5] Q. Feng, A.-H. Yu, D.-C. Shi, and X.-L. Wang, “A fuzzy-enhanced broad learning framework with minority-class ensemble for ECG arrhythmia classification,” Biomed. Phys. Eng. Express, vol. 12, no. 5, Oct. 2026, doi: 10.1088/2057-1976/aeb67b.

[6] Z. Li, D. Zhou, L. Wan, J. Li, and W. Mou, “Heartbeat classification using deep residual convolutional neural network from 2-lead electrocardiogram,” J. Electrocardiol., vol. 58, pp. 105–112, 2020, doi: 10.1016/j.jelectrocard.2019.11.046.

[7] F. Zhou and J. Wang, “Heartbeat classification method combining multi-branch convolutional neural networks and transformer,” iScience, vol. 27, no. 3, Art. no. 109307, 2024, doi: 10.1016/j.isci.2024.109307.

[8] G. Li, Z. Zhang, G. Qiao, X. Chen, G. Zhou, and K. Chipusu, “Physiology-guided beat-level arrhythmia classification from ECG using a CNN-transformer hybrid neural network,” Front. Cardiovasc. Med., vol. 13, Art. no. 1802210, 2026, doi: 10.3389/fcvm.2026.1802210.

[9] D. H. Elsheikhy, A. S. Hassan, N. M. Yhiea, A. M. Fareed, and E. A. Rashed, “Lightweight deep learning architecture for multi-lead ECG arrhythmia detection,” Sensors, vol. 25, no. 17, Art. no. 5542, 2025, doi: 10.3390/s25175542.

[10] T. Feng et al., “PathFusion-Net: A rough path theory-based deep learning model for ECG arrhythmia classification,” IEEE J. Biomed. Health Inform., vol. 30, no. 5, pp. 4423–4436, 2026, doi: 10.1109/JBHI.2025.3629717.

[11] T. Zhang, L. Diao, Q. Li, H. Zhang, and Q. Zhou, “MKP-ECG: A knowledge-enhanced dual-stream network for robust arrhythmia classification with medical prior-guided multi-loss optimization,” Interdiscip. Sci., published online Nov. 24, 2026, doi: 10.1007/s12539-026-00892-x.

[12] A. Gu and T. Dao, “Mamba: Linear-time sequence modeling with selective state spaces,” in Proc. Conf. Lang. Model. (COLM), 2024, arXiv:2312.00752.

[13] Y. Qiang et al., “ECGMamba: Towards efficient ECG classification with BiSSM,” preprint, ver. 1, 2024, arXiv:2406.10098v1.

[14] H. Jiang, H. Mutahira, S. Wei, and M. S. Muhammad, “ECG-Mamba: Cardiac abnormality classification with non-uniform-mix augmentation on 12-lead ECGs,” IEEE J. Transl. Eng. Health Med., vol. 13, pp. 461–470, 2025, doi: 10.1109/JTEHM.2025.3613609.

[15] S. Ozturk and D. Cetintas, “A computationally efficient CNN-Mamba architecture for patient-wise ECG arrhythmia classification,” in Proc. 10th Int. Artif. Intell. Data Process. Symp. (IDAP), 2026, doi: 10.1109/IDAP71869.2026.11727958.

[16] H. M. Park et al., “Patient and database shift in lightweight ECG arrhythmia classification: A controlled evaluation of noise, quantization, and embedded inference,” Med. Eng. Phys., vol. 147, no. 10, Oct. 2026, doi: 10.1088/1873-4030/aeb4bc.

[17] G. Moody and R. Mark, “MIT-BIH Noise Stress Test Database,” PhysioNet, ver. 1.0.0, 1999, doi: 10.13026/C2HS3T.

[18] G. B. Moody, W. E. Muldrow, and R. G. Mark, “A noise stress test for arrhythmia detectors,” Comput. Cardiol., vol. 11, pp. 381–384, 1984.
