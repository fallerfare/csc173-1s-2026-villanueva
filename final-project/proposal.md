# CSC173 Deep Computer Vision Project Proposal

**Student** Villanueva

## 1. Project Title

Region-Aware Confidence Calibration Under Controlled Facial Occlusion

## 2. Problem Statement

Facial expression classifiers can become unreliable when occlusions hide important visual cues. A classifier's confidence may fail to reflect how often its predictions are correct under these conditions. This project tests whether knowledge of which facial regions are visible improves calibration on controlled occlusions.

## 3. Objectives

- Build a reproducible pipeline for preprocessing, training, calibration, and evaluation.
- Compare classification and confidence calibration across clean images, targeted occlusions, and matched random-location occlusions.
- Assess whether mask-derived visibility improves calibration over logit-only scaling and explore associations with annotator disagreement.

## 4. Dataset Plan

- Use FER2013, which contains 35,887 grayscale images with seven labels: anger, disgust, fear, happiness, sadness, surprise, and neutral. Obtain the original CSV and preserve its row order. [FER2013 challenge data](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data)
- Use the official FER+ vote annotations for the exploratory disagreement analysis. [Microsoft FER+](https://github.com/microsoft/FERPlus)
- Keep the official training and private test partitions and divide the public partition into model selection and calibration subsets.

## 5. Technical Approach

- Train a custom CNN, a Mini-Xception adaptation, and MobileNetV3-Small in PyTorch on 48 × 48 grayscale images.
- Apply controlled facial masks and fit post-training calibrators using logits, mask-derived visibility, or both.
- Compare accuracy, macro F1, negative log-likelihood, Brier score, and expected calibration error. Use a local CPU for smoke testing and a local GPU for research runs when available.

## 6. Expected Challenges & Mitigations

| Challenge | Mitigation |
| --- | --- |
| Misaligned annotation rows | Use the original ordered CSV and validate partition correspondence. |
| Masks miss the intended region | Inspect occlusion examples on actual FER2013 images before interpreting results. |
| Calibration or test leakage | Use dedicated partitions and check for exact duplicate images across splits. |
| Interrupted training | Save recoverable checkpoints and validate artifacts on restart. |
