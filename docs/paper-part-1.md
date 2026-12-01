# State Space Model and ECG Based Arrhythmia Classification

Dipesh Mehra • Aditya Chhimwal • Harshit
Department of Computer Science and Engineering
Graphic Era Deemed to be University, Dehradun, India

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
