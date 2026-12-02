# State Space Model and ECG Based Arrhythmia Classification

**Abstract**—Electrocardiogram heartbeat classification studies differ in lead selection, label handling, and patient partitioning. These differences complicate assessment of model performance and computational cost. We study the classification of annotated heartbeats into five groups using two named leads from the MIT-BIH Arrhythmia Database. The proposed evaluation compares convolutional, selective state space, and attention models with a hybrid convolutional and selective state space model. The models share input windows and patient-disjoint partitions. The comparison will measure macro-averaged F1, the performance of individual classes, sensitivity to controlled signal noise, and computational cost.

**Keywords**—electrocardiogram, heartbeat classification, patient-disjoint evaluation, convolutional neural network, selective state space model

## I. Introduction

An electrocardiogram (ECG) measures electrical activity from different lead viewpoints. At the beat level, arrhythmia classification assigns each detected or annotated heartbeat to a group based on its waveform and timing. We study beat classification around provided reference locations. The MIT-BIH Arrhythmia Database contains 48 two-channel recordings from 47 people [1]. Its reference annotations support classification into the Association for the Advancement of Medical Instrumentation groups N (normal and other non-ectopic beats), S (supraventricular ectopic beats), V (ventricular ectopic beats), F (fusion of ventricular and normal beats), and Q (other or unclassifiable beats, including paced symbols under the mapping used here) [2].

Accurate counting of the small classes is essential. Many beats from one person can dominate a minority class, and repeated appearances of that person can inflate estimates of generalization [2]. A beat-wise split can share patients across partitions. A record-wise split is patient-disjoint only when every recording from the same person belongs to the same partition. MIT-BIH records 201 and 202 exemplify this issue [1]. Even with disjoint patients, a class represented by a few patients supports a more limited conclusion than the same number of beats spread across many people.

This project asks how a convolutional neural network (CNN), a Mamba-based selective state space model, a Transformer, and a CNN–Mamba hybrid compare under a common two-lead, five-class protocol. One-dimensional convolution can model local waveform morphology. A sequence model can aggregate evidence across time, although the value of additional temporal processing within a short beat crop is an empirical question. The evaluation will use macro-F1 as the primary measure, supported by class-wise precision, recall, F1, confusion matrices, parameter count, model size, and inference time. The noise experiments will use a shared perturbation procedure. Architecture comparisons will use the same patient splits, lead identities, and input windows.

## II. Literature Survey

### A. Beat representation and patient-independent testing

De Chazal et al. combined ECG morphology and heartbeat-interval features with supervised classification on 44 MIT-BIH records after excluding four paced records [2]. Table VI compares beat-based and recording-based development folds. PhysioNet identifies records 201 and 202 as two recordings from one person [1]. Their work motivates controlling partition independence and reporting S and V performance separately. Its paced-record exclusion also illustrates why the meaning and support of group Q should be reported explicitly.

Acharya et al. used a deep CNN and five heartbeat groups, with synthetic data examined as a response to imbalance [3]. Li et al. developed a residual CNN for heartbeat classification with two ECG channels [4]. These studies show how CNNs can learn local waveform features directly and motivate a two-lead CNN baseline. Channel availability and subject membership must be checked before comparing numerical scores across protocols.

### B. Convolution, attention, and selective state spaces

Zhou and Wang combined multi-branch convolutions with a Transformer and reported separate intra-patient and inter-patient experiments [5]. The study illustrates a practical role for temporal modeling after local feature extraction. The partition protocol affects the interpretation of its reported scores. Gu and Dao introduced input-dependent selection into structured state space models and demonstrated linear scaling with sequence length under their architecture and implementations [6]. Measured speed on short windows also depends on the hardware, batch size, and kernels used.

Qiang et al. evaluated a bidirectional ECG state space model on PTB-XL and CPSC2018 [7]. Jiang et al. paired a bidirectional ECG state space model with Non-Uniform-Mix augmentation for 12-lead recordings [8]. These studies establish ECG-specific precedent for state space modeling and augmentation. Their recording-level inputs and targets differ from the short, fixed two-lead beat task. In particular, a recording-level score provides no direct estimate of performance on rare MIT-BIH beat groups.

### C. Closest prior work and scope of the comparison

The IEEE IDAP 2026 CNN–Mamba study is close prior work [9]. Its published abstract reports a patient-wise MIT-BIH study with 101,315 segmented beats across four AAMI groups. It compares the hybrid with convolutional, recurrent, and attention-based alternatives. We do not assume its exact leads, partition membership, or computational measurement settings from the abstract. It establishes that combining CNN and Mamba for patient-wise MIT-BIH beat classification has already been studied.

The project contribution is a controlled comparison on a specified five-class, two-lead cohort. The proposed model suite isolates whether the CNN front end and selective state space component help, and the evaluation makes the influence of class support visible. Mature accuracy claims will require held-out patient results. Controlled noise tests can use disturbance types represented by the MIT-BIH Noise Stress Test Database [10]. Any external comparison will need compatible lead definitions and label support.

## III. Methodology

### A. Cohort and reference labels

We used the MIT-BIH Arrhythmia Database v1.0.0 [1]. The audit checked the header, waveform and annotation file checksums for each recording. To give both channels consistent meanings, we retained recordings containing MLII and V1, ordered by lead name. This gave 40 recordings from 39 patients at 360 Hz. We assigned one target to each reference-located beat. The original symbols N, L, R, e and j map to group N. A, a, J and S map to S. V and E map to V. F maps to F. We use the AAMI grouping approach in [2] and map the original paced, paced-fusion and unclassifiable symbols /, f and Q to Q. Our retained-pacing cohort differs from the nonpacemaker cohort in [2]. We excluded nonbeat events and beats without a complete window. The proposed primary cohort retains paced recordings and contains 94,142 eligible beats. We record both the source symbol and the number of patients supporting each class.

### B. Partitioning and input construction

Before fitting models, we allocated 27 patients to training, six to validation and six to testing. Records 201 and 202 belong to one patient and share a partition. The assignment used label counts to preserve minority support. Record 217 supplies the only paced-fusion examples and was assigned to training. Record 107 was assigned to testing. The split is therefore a deliberately constrained assessment of this cohort. Training, validation and test contain 63,573, 14,449 and 16,120 eligible beats, respectively. The six validation Q beats represent unclassifiable annotations from two people. These counts describe the split and do not measure predictive performance.

We filtered each continuous two-lead record with a forward-backward Butterworth bandpass designed with order argument four and critical frequencies of 0.5 and 40 Hz. This is an offline procedure. For reference sample s, the crop begins at s minus 72 and ends immediately before s plus 144. Each input therefore contains 216 samples per lead, or 0.6 seconds. We centered and scaled each channel using its own crop mean and standard deviation, with a lower bound of 0.00000001 on the denominator. This crop normalization fits no cross-record parameters. Only training counts enter the class weights. Validation and test patients supply no optimizer updates.

### C. Models and selection

The training-majority classifier provides a reference for the effect of class imbalance. The implemented CNN applies three one-dimensional convolutions with 16, 32 and 48 output channels and kernels of lengths seven, five and three. ReLU follows each convolution. The first two stages halve the temporal dimension by max pooling. Adaptive average pooling produces six positions per channel, and a linear layer returns five logits. The pilot used AdamW with learning rate and weight decay both 0.001, batch size 256 and class weights proportional to the inverse square root of training support. Across five epochs we retained the earliest checkpoint attaining the highest validation macro-F1. A 20-beat memorization check used a separate initialization.

The matched development comparison used identical inputs, training-derived weights, minibatch order and checkpoint selection for all four models. The standalone Mamba-style SSM and Transformer project 27 eight-sample patches. The Transformer adds learned token positions. The hybrid converts the waveform to 27 CNN feature tokens before its selective state block [6]. The CPU implementation uses an unfused scan checked against a sequential recurrence in the forward and backward passes. We trained each architecture for three epochs with AdamW, batch size 128 and shared seed 20261127. The earliest highest validation macro-F1 selected each checkpoint, and rerunning it reproduced its confusion matrix. We will freeze the final tuning and seed budgets before held-out scoring. A matched-capacity CNN and removal of either hybrid stage will test whether a gain depends on the component or on capacity. A separate timing-feature ablation will keep the architecture and patient split fixed. [Development comparison and run evidence](development-comparison.md)

### D. Metrics, perturbations and computational cost

We pool beat predictions into a five-by-five matrix with reference classes in rows. Primary macro-F1 averages class F1 over classes with positive reference support. Balanced accuracy averages their recalls. We also report overall accuracy, class precision, recall, F1, support and contributing patients. With no predictions for a class, the scorer records precision as zero by convention. With zero reference support, recall and F1 are undefined and the class is omitted from their averages. We will name all averaged classes, retain false-positive counts and examine errors by patient. The held-out test will be scored after the models and selection rules are frozen.

The development noise sweep added synthetic 0.5–40 Hz Gaussian noise after crop normalization. Each beat and lead was perturbed at +24, +12, +6, 0 and −6 dB using per-beat, per-lead RMS. Three deterministic draws were shared across architectures and scaled across levels, giving 60 validation trials. [Sweep and class-wise analysis](development-comparison.md#paired-synthetic-noise-sensitivity)

For Phase 2 we propose baseline-wander, muscle-artifact and electrode-motion segments from the MIT-BIH Noise Stress Test Database [10]. Each clean beat will be paired with identical noise segments across models at proposed signal-to-noise ratios of 12, 6 and 0 dB, plus its clean control. We will use disjoint noise intervals for development and final evaluation. In the proposed filtered-signal protocol, we filter continuous noise with the ECG filter, center the aligned noise segment, then scale it per lead so that the ratio of mean-square centered clean signal to added noise power equals 10 raised to SNR/10. We will verify achieved SNR before crop normalization and report counts of zero-power segments that cannot be scaled. A separate clean-only versus noise-augmented training comparison will use disjoint development and evaluation noise intervals, an identical perturbation setup at evaluation and training-partition examples only for augmentation. The comparison will report paired changes in macro-F1 and class recall. This procedure simulates additive noise in the specified signal domain.

For each model we will record trainable parameters, serialized weights in bytes and batch-one inference time at the same precision, device and thread settings. The pilot protocol uses 50 warm-ups and 500 timed forward passes, excluding input loading and preprocessing. We will report the median and 95th percentile, synchronize accelerator timings where applicable and identify any backend differences. External testing on INCART is conditional on a documented lead mapping, compatible annotation meanings, sampling-rate conversion and adequate patient support per class. A missing class or a change from modified to standard lead II will be reported explicitly. The final assessment will examine the measured gains, minority errors and costs together.

## References

[1] G. B. Moody and R. G. Mark, “MIT-BIH Arrhythmia Database,” PhysioNet, ver. 1.0.0, 2005, doi: 10.13026/C2F305.

[2] P. de Chazal, M. O’Dwyer, and R. B. Reilly, “Automatic classification of heartbeats using ECG morphology and heartbeat interval features,” IEEE Trans. Biomed. Eng., vol. 51, no. 7, pp. 1196–1206, 2004, doi: 10.1109/TBME.2004.827359.

[3] U. R. Acharya et al., “A deep convolutional neural network model to classify heartbeats,” Comput. Biol. Med., vol. 89, pp. 389–396, 2017, doi: 10.1016/j.compbiomed.2017.08.022.

[4] Z. Li, D. Zhou, L. Wan, J. Li, and W. Mou, “Heartbeat classification using deep residual convolutional neural network from 2-lead electrocardiogram,” J. Electrocardiol., vol. 58, pp. 105–112, 2020, doi: 10.1016/j.jelectrocard.2019.11.046.

[5] F. Zhou and J. Wang, “Heartbeat classification method combining multi-branch convolutional neural networks and transformer,” iScience, vol. 27, no. 3, Art. no. 109307, 2024, doi: 10.1016/j.isci.2024.109307.

[6] A. Gu and T. Dao, “Mamba: Linear-time sequence modeling with selective state spaces,” in Proc. Conf. Lang. Model., 2024, arXiv:2312.00752.

[7] Y. Qiang et al., “ECGMamba: Towards efficient ECG classification with BiSSM,” arXiv:2406.10098, ver. 1, 2024.

[8] H. Jiang, H. Mutahira, S. Wei, and M. S. Muhammad, “ECG-Mamba: Cardiac abnormality classification with non-uniform-mix augmentation on 12-lead ECGs,” IEEE J. Transl. Eng. Health Med., vol. 13, pp. 461–470, 2025, doi: 10.1109/JTEHM.2025.3613609.

[9] “A computationally efficient CNN-Mamba architecture for patient-wise ECG arrhythmia classification,” in Proc. 10th Int. Artif. Intell. Data Process. Symp. (IDAP), 2026, doi: 10.1109/IDAP71869.2026.11727958. Publisher abstract consulted.

[10] G. B. Moody and R. G. Mark, “MIT-BIH Noise Stress Test Database,” PhysioNet, ver. 1.0.0, 1999. Available: https://physionet.org/content/nstdb/1.0.0/
