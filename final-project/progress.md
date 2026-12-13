# CSC173 Deep Computer Vision Project Progress Report

**Student** Villanueva  
**Date** December 13, 2026

**Repository** [csc173-1s-2026-villanueva](https://github.com/fallerfare/csc173-1s-2026-villanueva)

## Current Status

| Milestone | Status | Notes |
| --- | --- | --- |
| Dataset preparation | Files validated | FER2013 images and FER+ annotation rows pass dataset checks. |
| Initial training | Synthetic smoke run complete | Custom CNN trained for two CPU epochs. |
| Baseline evaluation | Synthetic smoke run complete | Six methods evaluated across nine conditions. |
| FER2013 pilot | Complete | Both CPU runs produced checkpoints, metrics, and figures. |
| Full experiments | Complete | Nine runs produced metrics, checkpoints, and figures. |
| Recall per expression | Complete | Compared four targeted occlusions with the unmodified images and matched random placements for each of the seven classes. |
| Conflicting expressions | Complete | Evaluated 2,310 conflicting composites and 385 same-class controls using each of the nine saved classifiers. |

## 1. Dataset Progress

- The FER+ file contains 35,887 annotation rows. Of these, 35,190 pass the disagreement-analysis filters.
- The FER2013 CSV contains 28,709 training, 3,589 public test, and 3,589 private test images. Its partitions correspond row by row to FER+.
- The smoke run used 280 synthetic images and votes. The real-data workflow uses seven expression classes and estimates confidence on clean and masked test images.
- After filtering and deduplication, 26,912 images were retained for training, 1,754 for model selection, 1,754 for calibration and 3,557 for testing.

## 2. Training Progress

| Synthetic metric | Epoch 1 | Epoch 2 |
| --- | ---: | ---: |
| Training negative log-likelihood | 2.4470 | 2.0700 |
| Selection negative log-likelihood | 1.9475 | 1.9479 |
| Selection accuracy | 14.29% | 14.29% |

[Training history](outputs/smoke/runs/31109b167e97a97a57391da3/history.json) · [Evaluation tables](outputs/smoke/metrics.csv)

Adding region visibility to the logit-only calibrator lowered negative log-likelihood on unseen occlusions in 9 of 9 full-study runs. [Full metrics](outputs/full/metrics.csv) · [Paired comparisons](outputs/full/paired.csv)

## 3. Additional Experiments

### Recall per Expression

Upon covering the lower face, recall declined by 32.65 percentage points for happiness and by 31.64 points for sadness. In comparison with a random placement of the same overlay, the decreases amounted to 18.20 and 6.92 points, respectively. For anger, recall increased by 7.42 points. However, the mean number of images classified as anger more than doubled.

[Recall per run](outputs/full/expression_occlusion.csv) · [Comparison across expressions](outputs/full/figures/expression_occlusion.png)

### Conflicting Expressions

Of the 495 classifications obtained upon combining the upper portion of an image labeled anger with the lower portion of one labeled happiness, 341 corresponded to happiness. Upon interchanging the portions, this declined to 144. Across the 42 arrangements of distinct labels, 11,702 of the 20,790 classifications corresponded to neither source. The same 2,310 composites were evaluated in each run.

For the 385 unmodified source images, 39.37% of the classifications corresponded to the assigned label. Upon combining different images of the same class, this declined to 37.72%. The labels of the original images cannot establish the expression depicted by a composite.

[Source images by row ID](outputs/full/composite_sources.csv) · [Predictions per pair](outputs/full/composites.csv) · [Comparison across pairs](outputs/full/figures/conflicting_expressions.png)

## 4. Challenges Encountered & Solutions

| Issue | Status | Resolution |
| --- | --- | --- |
| FER2013 CSV acquisition | Complete | Downloaded the public Kaggle copy and verified image dimensions, class labels, split totals, and FER+ row correspondence. |
| CUDA pipeline | Complete | Full training and evaluation completed on the RTX 5050. |

## 5. Next Steps (Before Final Submission)

- [x] Acquire the FER2013 CSV and check row alignment with FER+.
- [x] Run the real-data pilot.
- [x] Inspect mask placement on the notebook's real-image preview. The fixed grid can vary in alignment across faces.
- [x] Complete the full baseline comparison and update the report with real-data results.
- [x] Compare recall per expression under targeted and random placements.
- [x] Evaluate both arrangements of conflicting expressions and include same-class controls.
- [ ] Record the project demo, including the comparison of anger and happiness in both arrangements.
