# State Space Model and ECG Based Arrhythmia Classification

**Abstract**—We compare four lightweight classifiers for annotated electrocardiogram beats using a patient-disjoint development split. Forty MIT-BIH recordings from 39 patients met the two-lead criterion. Each classifier received identical 216-sample windows from each lead. On 14,449 validation beats, the CNN achieved the highest macro-F1 (0.3197) in the matched three-epoch comparison. The convolutional selective state space hybrid achieved 0.3061. At 0 dB, mean macro-F1 across three paired synthetic-noise draws fell to 0.2667 for the CNN and 0.0308 for the hybrid. In a separate eight-epoch comparison on the same six validation patients, the hybrid averaged 0.3077 clean and 0.1280 at 0 dB after clean training. With synthetic noise augmentation, the two-seed means were 0.3221 and 0.2874. The training noise included 0 dB. Independent test evaluation is reserved for the final protocol.

**Keywords**—electrocardiogram, heartbeat classification, patient-disjoint evaluation, convolutional neural network, selective state space model

## I. Introduction

We study a practical question in heartbeat classification. Given the waveforms from two electrocardiogram (ECG) leads around an annotated beat, can a compact model assign the correct beat group for a patient it has never seen? Each example has one reference location and one target. The model receives only the cropped waveform.

Our evaluation keeps each patient in a single partition. This matters because a patient contributes many beats with similar shapes. We also count how many patients contribute examples of each class. For example, the six validation beats in group Q come from only two people, which limits the conclusions that can be drawn about this group.

We compare a convolutional neural network (CNN), a selective state space model (SSM), a Transformer and a CNN–SSM hybrid under a shared protocol. The primary measure is macro-F1. We examine class-wise errors, changes under controlled noise, model size and CPU inference time to determine whether adding a selective state block improves the trade-off on short ECG windows.

## II. Literature Survey

### A. Beat representation and patient-independent testing

The MIT-BIH database [1] and its original account [2] document the annotated recordings distributed by PhysioNet [3]. De Chazal et al. combined ECG morphology and heartbeat-interval features with supervised classification on 44 MIT-BIH records after excluding four paced records [4]. Table VI compares beat-based and recording-based development folds. PhysioNet identifies records 201 and 202 as two recordings from one person [1]. Their work motivates controlling partition independence and reporting S and V performance separately. Its paced-record exclusion also illustrates why the meaning and support of group Q should be reported explicitly.

Acharya et al. used a deep CNN and five heartbeat groups, with synthetic data examined as a response to imbalance [5]. Li et al. developed a residual CNN for heartbeat classification with two ECG channels [6]. These studies show how CNNs can learn local waveform features directly and motivate a two-lead CNN baseline. Channel availability and subject membership must be checked before comparing numerical scores across protocols.

### B. Convolution, attention, and selective state spaces

Zhou and Wang combined multi-branch convolutions with a Transformer and reported separate intra-patient and inter-patient experiments [7]. The study illustrates a practical role for temporal modeling after local feature extraction. The partition protocol affects the interpretation of its reported scores. Gu and Dao introduced input-dependent selection into structured state space models and demonstrated linear scaling with sequence length under their architecture and implementations [8]. Measured speed on short windows also depends on the hardware, batch size, and kernels used.

Qiang et al. evaluated a bidirectional ECG state space model on PTB-XL and CPSC2018 [9]. Jiang et al. paired a bidirectional ECG state space model with Non-Uniform-Mix augmentation for 12-lead recordings [10]. These studies establish ECG-specific precedent for state space modeling and augmentation. Their recording-level inputs and targets differ from the short, fixed two-lead beat task. In particular, a recording-level score provides no direct estimate of performance on rare MIT-BIH beat groups.

### C. Closest prior work and scope of the comparison

The IEEE IDAP 2026 CNN–Mamba study is close prior work [11]. Its published abstract reports a patient-wise MIT-BIH study with 101,315 segmented beats across four AAMI groups. Ozturk and Cetintas report 85.91% accuracy and 0.3718 macro-F1 for their hybrid, compared with 87.84% and 0.4320 for CNN–BiLSTM. Their timing comparison applies to their implementation. We do not assume its exact leads, partition membership, or computational measurement settings from the abstract. It establishes that combining CNN and Mamba for patient-wise MIT-BIH beat classification has already been studied.

The project contribution is a controlled comparison on a specified five-class, two-lead cohort. The matched models measure how these architectures perform at their observed sizes. Component-removal and capacity controls are needed to isolate the effect of either hybrid stage. Independent evaluation on held-out patients remains necessary. Controlled noise tests can use disturbance types represented by the MIT-BIH Noise Stress Test Database [12], which supplies recordings for the noise stress test described by Moody et al. [13]. Any external comparison will need compatible lead definitions and label support.

## References

[1] G. B. Moody and R. G. Mark, “MIT-BIH Arrhythmia Database,” PhysioNet, ver. 1.0.0, 2005, doi: 10.13026/C2F305.

[2] G. B. Moody and R. G. Mark, “The impact of the MIT-BIH Arrhythmia Database,” IEEE Eng. Med. Biol. Mag., vol. 20, no. 3, pp. 45–50, 2001.

[3] T. Pollard et al., “PhysioNet as a global platform for biomedical research,” Nat. Health, vol. 1, pp. 792–795, 2026, doi: 10.1038/s44360-026-00096-z.

[4] P. de Chazal, M. O’Dwyer, and R. B. Reilly, “Automatic classification of heartbeats using ECG morphology and heartbeat interval features,” IEEE Trans. Biomed. Eng., vol. 51, no. 7, pp. 1196–1206, 2004, doi: 10.1109/TBME.2004.827359.

[5] U. R. Acharya et al., “A deep convolutional neural network model to classify heartbeats,” Comput. Biol. Med., vol. 89, pp. 389–396, 2017, doi: 10.1016/j.compbiomed.2017.08.022.

[6] Z. Li, D. Zhou, L. Wan, J. Li, and W. Mou, “Heartbeat classification using deep residual convolutional neural network from 2-lead electrocardiogram,” J. Electrocardiol., vol. 58, pp. 105–112, 2020, doi: 10.1016/j.jelectrocard.2019.11.046.

[7] F. Zhou and J. Wang, “Heartbeat classification method combining multi-branch convolutional neural networks and transformer,” iScience, vol. 27, no. 3, Art. no. 109307, 2024, doi: 10.1016/j.isci.2024.109307.

[8] A. Gu and T. Dao, “Mamba: Linear-time sequence modeling with selective state spaces,” in Proc. Conf. Lang. Model., 2024, arXiv:2312.00752.

[9] Y. Qiang et al., “ECGMamba: Towards efficient ECG classification with BiSSM,” arXiv:2406.10098, ver. 1, 2024.

[10] H. Jiang, H. Mutahira, S. Wei, and M. S. Muhammad, “ECG-Mamba: Cardiac abnormality classification with non-uniform-mix augmentation on 12-lead ECGs,” IEEE J. Transl. Eng. Health Med., vol. 13, pp. 461–470, 2025, doi: 10.1109/JTEHM.2025.3613609.

[11] S. Ozturk and D. Cetintas, “A computationally efficient CNN-Mamba architecture for patient-wise ECG arrhythmia classification,” in Proc. 10th Int. Artif. Intell. Data Process. Symp. (IDAP), 2026, doi: 10.1109/IDAP71869.2026.11727958. Publisher abstract consulted.

[12] G. B. Moody and R. G. Mark, “MIT-BIH Noise Stress Test Database,” PhysioNet, ver. 1.0.0, 1999. Available: https://physionet.org/content/nstdb/1.0.0/

[13] G. B. Moody, W. E. Muldrow, and R. G. Mark, “A noise stress test for arrhythmia detectors,” Comput. Cardiol., vol. 11, pp. 381–384, 1984.
