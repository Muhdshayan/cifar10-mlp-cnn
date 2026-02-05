# Assignment 2: Experimental ANN, CNN, and Hybrid CNN+ANN for CIFAR-10

This repository contains the coursework for Assignment 2 in Deep Learning for Perception (CS4045). The work explores experimental ANN designs, compares them to a CNN, and evaluates a Hybrid CNN+ANN model on CIFAR-10.

## Problem Statement
Design and implement fully connected ANN architectures for CIFAR-10 classification, then compare results with a CNN and a Hybrid CNN+ANN model. Report findings on representational capacity, inductive bias, and feature extraction, and aim for >= 70% test accuracy.

## Contents
- 22i_0773_DLP_Ass2.ipynb: Main notebook implementing data loading, ANN/CNN/Hybrid models, training, and evaluation.

## Project Summary
This project investigates how far custom fully connected ANNs can go on CIFAR-10 under strict constraints (no pretrained models or standard architectures). Three models were designed and evaluated from scratch: ANN, CNN, and Hybrid CNN+ANN. The final optimized CNN reaches 78.6% test accuracy, while the best ANN reaches 53.5%, highlighting the importance of inductive bias and feature extraction for image tasks.

## Model Architectures (Final)
- ANN (MLP): Flatten -> Linear(3072->1024) + BatchNorm1d + ReLU -> Linear(1024->512) + BatchNorm1d + ReLU -> Dropout(0.3) -> Linear(512->10)
- CNN: Conv(3->64) + BatchNorm2d + ReLU + MaxPool -> Conv(64->128) + BatchNorm2d + ReLU + MaxPool -> Conv(128->256) + ReLU + MaxPool -> Flatten -> Linear(4096->512) + ReLU + Dropout(0.5) -> Linear(512->10)
- Hybrid CNN+ANN: CNN feature extractor + ANN classifier (same as CNN blocks above, modular split)

## Training Recipe (Final)
- Optimizer: Adam
- Learning Rate: 0.001 with CosineAnnealingLR
- Batch Size: 128
- Epochs: 100
- Data Augmentation: RandomHorizontalFlip, RandomCrop, ColorJitter
- Normalization: CIFAR-10 mean and std
- Loss: CrossEntropyLoss

## Ablation Summary
- Baseline ANN (simple MLP): 49.2%
- ANN + BatchNorm1d: 53.5%
- Baseline CNN (shallow): 68.1%
- CNN + Data Augmentation: 74.3%
- Final CNN (deeper + aug + BN): 78.6%

## Final Results
- Best ANN Accuracy: 53.5%
- Best CNN Accuracy: 78.6%
- Best Hybrid Accuracy: 78.6%

## Discussion Highlights
- CNNs outperform ANNs on images due to spatial inductive bias and hierarchical feature extraction.
- The Hybrid model is effectively a CNN with a modular ANN classifier and matches CNN performance.
- Key improvements came from BatchNorm, data augmentation, and depth.

## Limitations and Future Work
- Add residual connections to improve optimization.
- Try stronger augmentations such as Cutout or Mixup.

## Requirements
- Python 3.8+
- PyTorch
- torchvision
- numpy
- matplotlib
- scikit-learn (for confusion matrix)

## How to Run
1. Open 22i_0773_DLP_Ass2.ipynb in Jupyter or Colab.
2. Run all cells from top to bottom.
3. The notebook will download CIFAR-10, train the models, and report accuracy and plots.

## Reproducibility
- Global seed: SEED = 42 (set in the notebook).
- For deterministic behavior, CUDA deterministic settings are enabled when CUDA is available.

## Notes
- This is an academic assignment submission. No pretrained models or standard CNN architectures are used.
