# Facial Expression Recognition Under Partial Occlusion

**CSC173 Intelligent Systems Final Project**

*Mindanao State University – Iligan Institute of Technology*

**Student** Villanueva · **Semester** First Semester, AY 2026–2027

## Abstract

This study evaluates the contribution of facial regions to the classification of seven expressions on FER2013. Across three architectures and three seeds, mean accuracy declined from 49.17% on 3,557 unmodified images to 41.22% upon covering the eyes and 29.77% upon covering the lower face. For the latter, recall declined by 32.65 percentage points for happiness, while that of anger increased by 7.42 points. Supplementing the logits with the proportion of each region left visible lowered negative log-likelihood on previously unseen occlusion patterns in all nine runs. A subsequent experiment combined portions of images belonging to different classes. Of the 20,790 classifications obtained on 2,310 composites, 5,076 corresponded to the label of the lower portion, 4,012 to that of the upper portion and 11,702 to neither.

## Table of Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Research Gaps](#research-gaps)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction

### Problem Statement

A mask can hide movements around the nose and mouth, while sunglasses can hide cues around the eyes. How much does covering each region affect seven-class facial expression recognition, and does knowing which regions remain visible improve the model's confidence estimates? The study measures agreement with dataset expression labels. Facial movements alone provide limited evidence about what a person feels (Barrett et al., 2019).

### Objectives

- Measure recognition accuracy and macro F1 on unmodified faces, covered facial regions, and matched random-location controls.
- Measure the incremental value of mask-derived visibility over logit-only adaptive temperature scaling.
- Explore associations between FER+ annotator disagreement and predictive uncertainty.
- Determine how the change in recall under occlusion varies across the seven expressions.
- Examine how often the classification of a composite corresponds to the label of either source image.

## Related Work

Digitally added face masks reduced both accuracy and confidence when human observers classified facial expressions (Carbon, 2020). Masks and sunglasses both reduced accuracy on a human expression-matching task (Noyes et al., 2021). These findings motivate testing eye and lower-face occlusion separately in classifiers.

Self-supervised learning improved facial expression recognition on benchmarks with synthetic and realistic occlusions, including tests with the eyes or mouth covered (Wang et al., 2022). Automated recognition under actual mask coverage has also been evaluated on 562 photographs labeled positive, negative, or neutral (Yang et al., 2022).

A single fitted temperature improved the calibration of neural-network confidence in image and document classification experiments (Guo et al., 2017). Learning a separate temperature for each input from its logits also improved calibration on image classification benchmarks (Joy et al., 2023). The present study tests whether facial-region visibility adds information beyond the logits.

## Research Gaps

- **Region versus area.** An accuracy drop under occlusion can reflect both the location and the amount of image content covered. This study applies each targeted overlay and a same-size, same-pattern random-location control to the same held-out images to estimate how much placement matters under this protocol.
- **Confidence under unfamiliar occlusion.** Recognition accuracy leaves open whether the predicted probabilities are reliable. This study holds the classifier fixed and tests whether known visibility adds value beyond logits alone when overlay shape, texture, or both differ from those used for calibration.
- **Transfer to real accessories.** Prior work includes real masked faces, while this study isolates the effect of controlled overlays on a single benchmark. An external evaluation would test actual masks and sunglasses separately, document how expression labels map across datasets, and compare manually annotated visibility with visibility estimated from the image.

## Methodology

### Dataset

- FER2013 supplies 48 × 48 grayscale images labeled anger, disgust, fear, happiness, sadness, surprise, or neutral.
- The notebook uses the official training and private test partitions and splits the public partition into stratified selection and calibration subsets.
- FER+ provides multiple annotator votes per image (Barsoum et al., 2016). The notebook matches the [FER+ annotations](https://github.com/microsoft/FERPlus) in the original CSV row order. The notebook checks partition alignment and filters unusable votes before the disagreement analysis.
- The overlays cover the eyes, nose, mouth, or a lower-face region spanning the mouth, nose, and lower cheeks. Severity is the fraction of pixels covered within the target region. Each random-location control translates the same overlay within the image.

### Architecture

The custom CNN, Mini-Xception adaptation, and MobileNetV3-Small each produce seven logits. The backbone trains with cross-entropy and AdamW. After training, adaptive calibrators learn a positive temperature from logits, known region visibility, or both. Temperature scaling changes the predicted probabilities while preserving the highest-scoring class.

| Parameter | Value |
| --- | --- |
| Batch size | 48 on CPU, 128 on GPU |
| Backbone learning rate | 0.001 |
| Calibration learning rate | 0.01 |
| Backbone epochs | 2 smoke, 4 pilot, up to 35 full |
| Dropout | 0.25 |

### Training Workflow

The notebook [RegionAwareFER.ipynb](RegionAwareFER.ipynb) reads the partitions and occlusion settings from [config.json](config.json). To reproduce the two additional experiments using the saved classifiers, set the mode to `full`, start a fresh kernel and run Phases 1 through 6 followed directly by Phase 15. See the [instructions for reusing the checkpoints](RUNNING.md#reproduce-the-two-additional-experiments-without-retraining).

## Experiments & Results

### Synthetic Smoke Metrics

These values describe the clean condition on 56 synthetic test examples. NLL is negative log-likelihood and ECE is expected calibration error.

| Method | Accuracy | NLL | ECE |
| --- | ---: | ---: | ---: |
| Raw softmax | 14.29% | 1.9497 | 0.0120 |
| Monte Carlo dropout | 12.50% | 1.9493 | 0.0300 |
| Global temperature | 14.29% | 1.9496 | 0.0118 |
| Logit-only temperature | 14.29% | 1.9494 | 0.0114 |
| Visibility-only temperature | 14.29% | 1.9491 | 0.0109 |
| Joint logit and visibility temperature | 14.29% | 1.9493 | 0.0112 |

![Synthetic smoke run reliability, confidence, and risk plots](outputs/smoke/figures/bcf499889cd735f5777004d0/clean_reliability_confidence_risk.png)

### FER2013 Pilot

The CPU pilot trained the custom CNN and Mini-Xception for up to four epochs with seed 42. It evaluated six methods on 17 conditions using 1,024 held-out images per condition.

| Model | Clean softmax accuracy | Clean softmax macro F1 | Clean NLL, logit-only | Clean NLL, joint |
| --- | ---: | ---: | ---: | ---: |
| Custom CNN | 26.95% | 0.1655 | 1.7713 | 1.7718 |
| Mini-Xception | 25.78% | 0.1668 | 1.7837 | 1.7838 |

On unseen occlusions, the paired joint-minus-logit NLL difference was +0.00116 for the custom CNN and -0.00155 for Mini-Xception. The directions differed between models in this single-seed pilot. See the [pilot metrics](outputs/pilot/metrics.csv) and [paired comparisons](outputs/pilot/paired.csv) for the complete tables.


### Full FER2013 Study

The table averages raw-softmax accuracy across all nine architecture–seed runs. Each occluded row also averages over three severity levels and four shape–texture combinations per run. The random controls use the same overlays at other sampled locations.

| Target region | Targeted accuracy | Matched random-location accuracy |
| --- | ---: | ---: |
| Unmodified | 49.17% | — |
| Eyes (sunglasses proxy) | 41.22% | 40.76% |
| Nose | 45.70% | 46.76% |
| Mouth | 39.35% | 43.68% |
| Lower face (mask proxy) | 29.77% | 34.34% |

Lower-face and mouth overlays produced larger accuracy drops than their matched controls. Eye overlays performed close to their controls. The lower-face and eye targets cover different pixel areas, so the within-row comparisons give the clearest evidence about placement.

The full study completed 9 runs on the RTX 5050, using three seeds for each backbone. Each run evaluated six methods across 97 conditions. Accuracy variability is reported across seeds in percentage points (pp). The NLL columns show the mean paired difference across seeds. Negative values favor joint calibration.

| Model | Clean accuracy (mean ± SD) | Clean macro F1 | Joint minus logit NLL, seen | Joint minus logit NLL, unseen |
| --- | ---: | ---: | ---: | ---: |
| Custom CNN | 50.81% ± 0.62 pp | 0.4138 | -0.00170 | -0.00313 |
| Mini-Xception | 54.94% ± 1.34 pp | 0.4634 | -0.00595 | -0.02202 |
| MobileNetV3-Small | 41.77% ± 2.02 pp | 0.3244 | -0.00291 | -0.01211 |

Adding region visibility to the logit-only calibrator lowered negative log-likelihood on unseen occlusions in 9 of 9 full-study runs. See [full metrics](outputs/full/metrics.csv) and [per-run paired comparisons](outputs/full/paired.csv) for the complete results and uncertainty estimates.

![Full-study clean reliability, confidence, and risk for the prespecified run](outputs/full/figures/fa7583fc2d09c820b92e32bc/clean_reliability_confidence_risk.png)

### Recall per Expression Under Partial Occlusion

The decrease in accuracy upon covering the lower portion of the face raises the question of whether the decrease was consistent across the seven expressions. To account for the disparity in the number of images belonging to each class, recall was obtained separately for each expression. The following table presents the mean recall on the unmodified images and the decrease in recall, in percentage points, upon covering each region. A negative value indicates an increase in recall.

| Expression | Test images | Unmodified recall | Eyes | Nose | Mouth | Lower face |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Anger | 484 | 32.64% | 7.46 | −2.82 | −4.73 | −7.42 |
| Disgust | 55 | 3.43% | 2.91 | 1.45 | 1.95 | 2.41 |
| Fear | 521 | 18.28% | 3.43 | 3.09 | 1.42 | 8.86 |
| Happiness | 876 | 78.41% | 5.59 | 4.25 | 10.08 | 32.65 |
| Sadness | 589 | 44.31% | 16.81 | 9.60 | 22.95 | 31.64 |
| Surprise | 407 | 56.27% | 20.52 | 5.58 | 13.43 | 23.70 |
| Neutral | 625 | 50.74% | −0.66 | 0.61 | 13.71 | 17.54 |

Of the 876 images labeled happiness, a smaller proportion was correctly classified upon covering the lower face. The decrease amounted to 32.65 percentage points. In comparison with a random placement of the same overlay, the decrease amounted to 18.20 points. For sadness, the corresponding decreases were 31.64 and 6.92 points. Thus, while the decreases relative to the unmodified images were comparable, the difference attributable to the placement of the overlay was considerably larger for happiness.

For anger, recall increased by 7.42 points upon covering the lower face. However, the mean number of images classified as anger rose from 397 to 893.25 per evaluation, while that of correctly classified images belonging to this class rose from 158 to 193.90. Furthermore, only 55 images were labeled disgust, for which the mean recall prior to occlusion was already 3.43%. As such, the extent to which recall could further decline was limited. See the [per-run comparisons](outputs/full/expression_occlusion.csv) and [confusion matrices](outputs/full/confusion.csv).

![Differences in recall relative to unmodified images and random placements](outputs/full/figures/expression_occlusion.png)

### Classification of Composites With Conflicting Expressions

Given the decrease in recall for happiness, would an image still be classified as happiness if its lower portion were supplied with the upper portion of an image labeled anger?

For this purpose, 55 test images were sampled without replacement from each class, corresponding to the number of images labeled disgust. The same 385 images were used across the nine runs. Each pair was presented in both arrangements. Of the 48 rows of pixels, the first 22 were taken from one image and the last 22 from the other. The intervening four rows were linearly blended. This yielded 2,310 composites across 42 ordered pairs of distinct labels. An additional 385 composites were obtained by pairing different images belonging to the same class.

| Upper source | Lower source | Predictions | Upper label | Lower label | Neither label | Mean confidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Anger | Happiness | 495 | 73 | 341 | 81 | 59.40% |
| Happiness | Anger | 495 | 144 | 85 | 266 | 42.91% |
| Fear | Surprise | 495 | 126 | 105 | 264 | 42.64% |
| Surprise | Fear | 495 | 140 | 95 | 260 | 45.46% |
| All distinct pairs | | 20,790 | 4,012 | 5,076 | 11,702 | 45.13% |

Of the 495 classifications obtained when the lower portion was taken from an image labeled happiness and the upper portion from one labeled anger, 341 corresponded to happiness. Upon interchanging the two portions, the number of classifications corresponding to happiness declined to 144, while that of anger increased from 73 to 85. For fear and surprise, the label of the upper portion was predicted more frequently in either arrangement.

Across all nine runs, the proportion of classifications corresponding to the lower portion was 24.42%, while that of the upper portion was 19.30%. However, 56.29% corresponded to neither. On the same 385 unmodified images, the proportion of classifications corresponding to the assigned label was 39.37%. Upon combining images of the same class, this declined to 37.72%. Mean confidence, taken as the highest softmax probability per image and averaged over predictions, was 47.57% for these controls and 45.13% for the conflicting composites.

The annotations pertain to the original images. As such, agreement with either source label cannot be taken as the accuracy of the classifier on the composite. Differences in pose, alignment and illumination may persist even when both images belong to the same class. The counts include repeated classifications of the same composites across runs. See the [source row IDs](outputs/full/composite_sources.csv) and [prediction counts per pair and run](outputs/full/composites.csv).

![Difference between the percentages of lower and upper source matches for each ordered pair](outputs/full/figures/conflicting_expressions.png)

### Demo

Open the notebook and run it in smoke mode to reproduce the workflow. See [all condition metrics](outputs/smoke/metrics.csv), [training history](outputs/smoke/runs/31109b167e97a97a57391da3/history.json), and the [implementation audit](IMPLEMENTATION_AUDIT.md).

## Discussion

The experiment calculates visibility from the exact pixels covered by each overlay. The fixed grid approximates anatomy on 48 × 48 images, so pose and alignment can change which features an overlay hides. The test images come from FER2013, with synthetic coverings applied after capture. Held-out shapes and textures test transfer within that setup. FER+ votes describe the original images, so they can support an exploratory analysis of label disagreement but cannot measure how observers would label the covered images.

## Ethical Considerations

Expression labels describe how annotators interpret visible appearance. Their votes may differ across observers and contexts. Results on FER2013 may vary across demographic groups or lighting conditions. Keep the study within controlled evaluation and avoid using its predictions to make decisions about individuals. Obtain the original images through their published source and follow its access terms.

## Conclusion

The extent to which covering the lower face affected classification varied across expressions. In particular, happiness and sadness exhibited comparable decreases in recall relative to the unmodified images. Upon accounting for the area covered, the difference in recall between targeted and random placements was greater for happiness. Likewise, for images combining anger and happiness, the frequency with which happiness was predicted depended on which portion was supplied. The predominance of classifications corresponding to neither source limits the extent to which this observation may be generalized to other pairs. Whether the improvement in calibration obtained with known visibility persists with estimated visibility on photographs of individuals wearing actual masks or sunglasses remains open.

## Installation

1. Open a terminal in this `final-project` folder with Python 3.14.
2. Install the matched Torch and TorchVision wheels for your system, then run:

   ```powershell
   python -m pip install -r requirements.txt
   python -m jupyter lab
   ```

3. Open `RegionAwareFER.ipynb` and run all cells. The default smoke mode uses CPU.
4. The datasets are excluded from the repository. For the pilot or full study, create `data/` under `final-project/`. Extract `fer2013.csv` from [FER2013 on Kaggle](https://www.kaggle.com/datasets/deadskull7/fer2013) and place it alongside [Microsoft's fer2013new.csv](https://github.com/microsoft/FERPlus/blob/master/fer2013new.csv) in that directory. Preserve the original row order in both files. Select `pilot` or `full` in `config.json` and restart the kernel.

See [run and recovery instructions](RUNNING.md) for platform setup and checkpoint recovery.

## References

Barrett, L. F., Adolphs, R., Marsella, S., Martinez, A. M., & Pollak, S. D. (2019). Emotional expressions reconsidered: Challenges to inferring emotion from human facial movements. *Psychological Science in the Public Interest, 20*(1), 1–68. <https://doi.org/10.1177/1529100619832930>

Barsoum, E., Zhang, C., Canton Ferrer, C., & Zhang, Z. (2016). Training deep networks for facial expression recognition with crowd-sourced label distribution. In *Proceedings of the 18th ACM International Conference on Multimodal Interaction* (pp. 279–283). Association for Computing Machinery. <https://www.microsoft.com/en-us/research/publication/training-deep-networks-facial-expression-recognition-crowd-sourced-label-distribution/>

Carbon, C.-C. (2020). Wearing face masks strongly confuses counterparts in reading emotions. *Frontiers in Psychology, 11*, Article 566886. <https://doi.org/10.3389/fpsyg.2020.566886>

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In D. Precup & Y. W. Teh (Eds.), *Proceedings of the 34th International Conference on Machine Learning* (pp. 1321–1330). PMLR. <https://proceedings.mlr.press/v70/guo17a.html>

Joy, T., Pinto, F., Lim, S.-N., Torr, P. H. S., & Dokania, P. K. (2023). Sample-dependent adaptive temperature scaling for improved calibration. *Proceedings of the AAAI Conference on Artificial Intelligence, 37*(12), 14919–14926. <https://doi.org/10.1609/aaai.v37i12.26742>

Noyes, E., Davis, J. P., Petrov, N., Gray, K. L. H., & Ritchie, K. L. (2021). The effect of face masks and sunglasses on identity and expression recognition with super-recognizers and typical observers. *Royal Society Open Science, 8*(3), Article 201169. <https://doi.org/10.1098/rsos.201169>

Wang, J., Ding, H., & Wang, S. (2022). Occluded facial expression recognition using self-supervised learning. In *Proceedings of the Asian Conference on Computer Vision* (pp. 1077–1092). Computer Vision Foundation. <https://openaccess.thecvf.com/content/ACCV2022/html/Wang_Occluded_Facial_Expression_Recognition_using_Self-supervised_Learning_ACCV_2022_paper.html>

Yang, B., Wu, J., Ikeda, K., Hattori, G., Sugano, M., Iwasawa, Y., & Matsuo, Y. (2022). Face-mask-aware facial expression recognition based on face parsing and vision Transformer. *Pattern Recognition Letters, 164*, 173–182. <https://doi.org/10.1016/j.patrec.2022.11.004>
