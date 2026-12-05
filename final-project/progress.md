# CSC173 Deep Computer Vision Project Progress Report

**Student** Villanueva  
**Date** December 5, 2026  
**Repository** [csc173-1s-2026-villanueva](https://github.com/fallerfare/csc173-1s-2026-villanueva)

## Current Status

| Milestone | Status | Notes |
| --- | --- | --- |
| Dataset preparation | Files validated | FER2013 images and FER+ annotation rows pass dataset checks. |
| Initial training | Synthetic smoke run complete | Custom CNN trained for two CPU epochs. |
| Baseline evaluation | Synthetic smoke run complete | Six methods evaluated across nine conditions. |
| FER2013 pilot | Complete | Both CPU runs produced checkpoints, metrics, and figures. |
| Full experiments | Complete | Nine runs produced metrics, checkpoints, and figures. |

## 1. Dataset Progress

- The FER+ file contains 35,887 annotation rows. Of these, 35,190 pass the disagreement-analysis filters.
- The FER2013 CSV contains 28,709 training, 3,589 public test, and 3,589 private test images. Its partitions correspond row by row to FER+.
- The smoke run used 280 synthetic images and votes. The real-data workflow uses seven expression classes and estimates confidence on clean and masked test images.
- The planned real-data split uses the official training and private test partitions, with the public partition split between model selection and calibration.

## 2. Training Progress

| Synthetic metric | Epoch 1 | Epoch 2 |
| --- | ---: | ---: |
| Training negative log-likelihood | 2.4470 | 2.0700 |
| Selection negative log-likelihood | 1.9475 | 1.9479 |
| Selection accuracy | 14.29% | 14.29% |

[Training history](outputs/smoke/runs/31109b167e97a97a57391da3/history.json) · [Evaluation tables](outputs/smoke/metrics.csv)

Adding region visibility to the logit-only calibrator lowered negative log-likelihood on unseen occlusions in 9 of 9 full-study runs. [Full metrics](outputs/full/metrics.csv) · [Paired comparisons](outputs/full/paired.csv)

## 3. Challenges Encountered & Solutions

| Issue | Status | Resolution |
| --- | --- | --- |
| FER2013 CSV acquisition | Complete | Downloaded the public Kaggle copy and verified image dimensions, class labels, split totals, and FER+ row correspondence. |
| CUDA pipeline | Complete | Full training and evaluation completed on the RTX 5050. |

## 4. Next Steps (Before Final Submission)

- [x] Acquire the FER2013 CSV and check row alignment with FER+.
- [x] Run the real-data pilot.
- [x] Inspect mask placement on the notebook's real-image preview. The fixed grid can vary in alignment across faces.
- [x] Complete the full baseline comparison and update the report with real-data results.
- [ ] Record the project demo after completing real-data evaluation.
