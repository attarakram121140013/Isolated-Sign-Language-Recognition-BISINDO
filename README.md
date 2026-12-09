# BISINDO Isolated Sign Language Recognition
### Evaluating 3D-CNN and Video Transformer Approaches for Word-Level Sign Language Recognition

This repository contains the implementation and experimental evaluation of **Isolated Sign Language Recognition (ISLR)** for Indonesian Sign Language (BISINDO). This research investigates and compares two deep learning paradigms, namely **3D Convolutional Neural Networks (3D-CNN)** and **Video Transformers**, to recognize isolated sign language words from video sequences.

The study evaluates three pretrained architectures:
- **I3D-ResNet**: A 3D-CNN architecture that captures spatial and temporal features through 3D convolutions.
- **VideoViT**: A Video Transformer architecture that models spatiotemporal representations using self-attention mechanisms.
- **VideoMAE**: A Video Transformer pretrained through self-supervised masked autoencoding.

All models are adapted to the BISINDO recognition task through transfer learning and fine-tuning.

## Research Methodology

### 1. Dataset
The primary dataset used in this research is WL-BISINDO, consisting of:
- 32 isolated sign language word classes.
- 1,600 video samples.
- 5 different signers.
- Approximately 2-second video sequences.

An additional BISINDO dataset is used for cross-dataset evaluation to investigate model generalization across different data sources.

### 2. Video Preprocessing
Video preprocessing includes:
- Hand and body region cropping using MediaPipe.
- Frame resizing and extraction.
- Temporal frame sampling.
- Frame-level augmentation during training.
- Frame Caching

The experiments investigate three temporal sampling strategies:
- Random Segment Sampling
- Uniform Sampling
- Dense Sampling

The number of input frames is also evaluated using 8, 16, and 32 frames.

### 3. Hyperparameter Optimization
One-Factor-at-a-Time (OFAT) is employed to investigate the effects of learning rate and weight decay on model performance. Each architecture is evaluated using its corresponding hyperparameter configurations.

### 4. Signer-Independent Evaluation
Leave-One-Subject-Out Cross-Validation (LOSO-CV) is used to evaluate the ability of each model to recognize signs performed by previously unseen signers.

Four evaluation folds are conducted, with one complete signer assigned as the test subject in each fold.

### 5. Final Evaluation
The selected configurations are evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Number of parameters
- GPU memory consumption
- Training time
- Inference latency

### 6. Cross-Dataset Generalization
Additional experiments are conducted using an external BISINDO dataset to investigate the generalization capability of the trained models across different datasets.

## Research Findings

The experiments provide insights into the performance differences between 3D-CNN and Video Transformer architectures for isolated BISINDO recognition.

The main aspects investigated include:

- The influence of learning rate and weight decay on model performance.
- The effects of temporal sampling strategies and input frame counts.
- Differences in signer-independent recognition performance.
- Computational characteristics of each architecture.
- Generalization performance across different datasets.

The results indicate that architecture performance should be considered not only from recognition accuracy but also from its ability to generalize across unseen signers and different data sources.

## Technologies
- Python
- PyTorch
- TorchVision
- Hugging Face Transformers
- MediaPipe
- OpenCV
- NumPy
- Kaggle GPU Environment

## Research Scope
This project focuses on word-level isolated sign language recognition and does not address continuous sign language recognition or sentence-level translation.

---

**Research Project:** Undergraduate Thesis (Tugas Akhir)  
**Topic:** Evaluation of 3D-CNN and Video Transformer Approaches for Indonesian Sign Language Recognition (BISINDO)
