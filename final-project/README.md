# Facial Expression Recognition Under Partial Occlusion

**CSC173 Intelligent Systems Final Project**

*Mindanao State University – Iligan Institute of Technology*

**Student** Villanueva · **Semester** First Semester, AY 2026–2027

- Demo: [https://youtu.be/eGh6YrHWm68](https://youtu.be/eGh6YrHWm68)
- Presentation: [https://youtu.be/PgZ_r3fjlcc](https://youtu.be/PgZ_r3fjlcc)

## Abstract

This study examined the extent to which different facial regions contributed to the classification of seven expressions on FER2013. Across three architectures and three seeds, mean accuracy declined from 49.17% on 3,557 unmodified images to 41.22% upon covering the eyes and 29.77% upon covering the lower face. The change in recall under lower-face occlusion varied across expressions. Recall declined by 32.65 percentage points for happiness and increased by 7.42 points for anger.

Supplementing the logits with the proportion of each facial region left visible reduced negative log-likelihood on previously unseen occlusion patterns in all nine runs. A subsequent experiment examined how the classifiers responded to images whose upper and lower portions came from different expression classes. Of the 20,790 classifications obtained across 2,310 such composites, 5,076 corresponded to the label of the lower portion, 4,012 to that of the upper portion, and 11,702 to neither.

## Table of Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Research Gaps](#research-gaps)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Future work](#future-work)
- [Installation](#installation)
- [References](#references)

## Introduction

### Problem Statement

Face masks can obscure movements around the nose and mouth, whilst sunglasses can obscure those around the eyes. To what extent does the occlusion of each region affect the classification of the seven expressions? Can knowledge of the regions left visible improve the classifier’s confidence estimates?

The study measured agreement with the expression labels provided in the dataset. Facial movements alone provide limited evidence of an individual’s emotional state (Barrett et al., 2019).

### Objectives

- Measure recognition accuracy and macro F1 on unmodified faces, covered facial regions, and matched random-location controls.
- Measure the incremental value of mask-derived visibility over logit-only adaptive temperature scaling.
- Explore associations between FER+ annotator disagreement and predictive uncertainty.
- Determine how the change in recall under occlusion varies across the seven expressions.
- Examine how often the classification of a composite corresponds to the label of either source image.

## Related Work

The implications of facial occlusion for expression recognition have been examined in studies involving human observers. Carbon (2020), in particular, found that digitally adding face masks to images reduced both the accuracy and confidence with which observers classified expressions. Similarly, Noyes et al. (2021) observed a decrease in accuracy on an expression-matching task involving both masks and sunglasses. Such findings motivate the separate examination of eye and lower-face occlusion in automated classifiers.

In the context of automated facial expression recognition, Wang et al. (2022) demonstrated improvements through self-supervised learning on benchmarks involving both synthetic and realistic occlusions, including conditions wherein the eyes or mouth were covered. The recognition of expressions under actual mask coverage has likewise been examined by Yang et al. (2022), whose evaluation involved 562 photographs labeled positive, negative, or neutral.

Beyond the accuracy with which expressions are classified, another consideration is the reliability of the probabilities assigned to them. Guo et al. (2017) demonstrated that fitting a single temperature could improve the calibration of neural networks in image and document classification. Joy et al. (2023), in contrast, examined the use of a temperature specific to each input, learned from its logits, and demonstrated improvements in calibration on image classification benchmarks. Accordingly, the present study examined whether information concerning the visibility of facial regions can further improve calibration beyond that obtained from the logits alone.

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

The study considered three architectures. A custom CNN, an adaptation of Mini-Xception, and MobileNetV3-Small each produced seven logits, one for each expression class. Training used cross-entropy loss and the AdamW optimizer. Once the backbone weights were fixed, adaptive calibrators learned to estimate a positive temperature from the logits, the proportion of each region left visible, or both. Dividing all seven logits by the same positive temperature changed the probabilities assigned to the classes whilst preserving the highest-scoring class.

| Parameter | Value |
| --- | --- |
| Batch size | 48 on CPU, 128 on GPU |
| Backbone learning rate | 0.001 |
| Calibration learning rate | 0.01 |
| Backbone epochs | 2 smoke, 4 pilot, up to 35 full |
| Dropout | 0.25 |

### Training Workflow

The partitions and occlusion settings used by [RegionAwareFER.ipynb](RegionAwareFER.ipynb) are specified in [config.json](config.json). To reproduce the two additional experiments without retraining the classifiers, set the mode to `full` and start a fresh kernel. Run Phases 1 through 6, then skip directly to Phase 15. See the [instructions for reusing the checkpoints](RUNNING.md#reproduce-the-two-additional-experiments-without-retraining).

## Experiments & Results

### Synthetic Smoke Metrics

The following table presents the results obtained under the clean condition of the smoke run, which comprised 56 synthetic test examples. Alongside accuracy, calibration is reported in terms of negative log-likelihood (NLL) and expected calibration error (ECE).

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

For the pilot study, the custom CNN and Mini-Xception were trained on CPU for up to four epochs using seed 42. The evaluation encompassed six methods across 17 conditions, each of which comprised 1,024 held-out images.

| Model | Clean softmax accuracy | Clean softmax macro F1 | Clean NLL, logit-only | Clean NLL, joint |
| --- | ---: | ---: | ---: | ---: |
| Custom CNN | 26.95% | 0.1655 | 1.7713 | 1.7718 |
| Mini-Xception | 25.78% | 0.1668 | 1.7837 | 1.7838 |

In examining the contribution of visibility to calibration under unseen occlusions, the paired difference in NLL between joint and logit-only calibration amounted to +0.00116 for the custom CNN and −0.00155 for Mini-Xception. Thus, the direction of the change differed between the two architectures in this single-seed pilot. The complete results are provided in the [pilot metrics](outputs/pilot/metrics.csv) and [paired comparisons](outputs/pilot/paired.csv).

### Full FER2013 Study

Presented below is the mean accuracy obtained from the raw softmax outputs across the nine architecture–seed runs. For each occluded region, the reported accuracy is further averaged over three severity levels and four shape–texture combinations per run. To account for the amount of image content covered, the same overlays were applied at other sampled locations as random-location controls.

| Target region | Targeted accuracy | Matched random-location accuracy |
| --- | ---: | ---: |
| Unmodified | 49.17% | — |
| Eyes (sunglasses proxy) | 41.22% | 40.76% |
| Nose | 45.70% | 46.76% |
| Mouth | 39.35% | 43.68% |
| Lower face (mask proxy) | 29.77% | 34.34% |

Relative to their respective random-location controls, the overlays targeting the mouth and lower face yielded larger decreases in accuracy, whereas the accuracy obtained under eye occlusion was comparable to that of its control. An important consideration in interpreting these results is that the areas covered by the lower-face and eye overlays differ. As such, comparisons between targeted and random placements within each row provide a clearer basis upon which to examine the contribution of placement.

The full study comprised nine runs conducted on the RTX 5050, with three seeds for each of the three backbones. For each run, six methods were evaluated under 97 conditions. To characterize the variability across seeds, the standard deviation of accuracy is expressed in percentage points (pp), whilst the NLL columns report the mean paired difference across seeds, with negative values indicating lower NLL under joint calibration.

| Model | Clean accuracy (mean ± SD) | Clean macro F1 | Joint minus logit NLL, seen | Joint minus logit NLL, unseen |
| --- | ---: | ---: | ---: | ---: |
| Custom CNN | 50.81% ± 0.62 pp | 0.4138 | -0.00170 | -0.00313 |
| Mini-Xception | 54.94% ± 1.34 pp | 0.4634 | -0.00595 | -0.02202 |
| MobileNetV3-Small | 41.77% ± 2.02 pp | 0.3244 | -0.00291 | -0.01211 |

Across all nine runs, the joint calibrator yielded a lower negative log-likelihood than the logit-only calibrator on unseen occlusions. The complete results and their corresponding uncertainty estimates are provided in the [full metrics](outputs/full/metrics.csv) and [per-run paired comparisons](outputs/full/paired.csv).

![Full-study clean reliability, confidence, and risk for the prespecified run](outputs/full/figures/fa7583fc2d09c820b92e32bc/clean_reliability_confidence_risk.png)

### Recall per Expression Under Partial Occlusion

The decrease in overall accuracy upon covering the lower face raised a further question. How much did recall change for each of the seven expressions? Because the number of test images varied across classes, recall was calculated separately for each expression as the proportion of images with that label that the classifiers identified correctly. The table reports mean recall on unmodified images and the decrease in recall, in percentage points, upon covering each region. A negative value denotes an increase in recall.

| Expression | Test images | Unmodified recall | Eyes | Nose | Mouth | Lower face |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Anger | 484 | 32.64% | 7.46 | −2.82 | −4.73 | −7.42 |
| Disgust | 55 | 3.43% | 2.91 | 1.45 | 1.95 | 2.41 |
| Fear | 521 | 18.28% | 3.43 | 3.09 | 1.42 | 8.86 |
| Happiness | 876 | 78.41% | 5.59 | 4.25 | 10.08 | 32.65 |
| Sadness | 589 | 44.31% | 16.81 | 9.60 | 22.95 | 31.64 |
| Surprise | 407 | 56.27% | 20.52 | 5.58 | 13.43 | 23.70 |
| Neutral | 625 | 50.74% | −0.66 | 0.61 | 13.71 | 17.54 |

Among the 876 images labeled happiness, recall declined by 32.65 percentage points upon covering the lower face. Among the 589 images labeled sadness, the corresponding decrease was 31.64 points. These decreases were similar when measured against the unmodified images.

The difference between targeted and random placements was considerably larger for happiness. With the same overlay placed at random locations, mean recall for happiness was 63.96%. When the overlay covered the lower face, recall fell to 45.76%, a difference of 18.20 percentage points. For sadness, the corresponding values were 19.59% and 12.67%, a difference of 6.92 points.

Recall for anger increased by 7.42 percentage points upon covering the lower face. The classifiers also assigned the anger label more frequently. The mean number of images classified as anger rose from 397 to 893.25 per evaluation, whilst the mean number correctly classified as anger rose from 158 to 193.90. Most of the additional predictions of anger were therefore incorrect.

Only 55 test images were labeled disgust. Mean recall for this class was already 3.43% before occlusion, which limited how far it could decline. The [per-run comparisons](outputs/full/expression_occlusion.csv) and [confusion matrices](outputs/full/confusion.csv) provide further details.

![Differences in recall relative to unmodified images and random placements](outputs/full/figures/expression_occlusion.png)

### Classification of Composites With Conflicting Expressions

The decrease in recall observed for happiness upon covering the lower face motivated a subsequent examination of how classifiers respond to conflicting facial information. Particularly, would an image still be classified as happiness if its lower portion were retained whilst its upper portion were replaced with that of an image labeled anger?

For this purpose, 55 test images were sampled without replacement from each class, corresponding to the number of images belonging to the disgust class, with the same 385 images being used across all nine runs. In constructing the composites, the first 22 of the 48 pixel rows were drawn from one image and the last 22 from another, whilst the intervening four rows were linearly blended. Each pair was presented in both arrangements, yielding 2,310 composites across 42 ordered pairs of distinct labels. For comparison, an additional 385 composites were constructed from different images belonging to the same class.

| Upper source | Lower source | Predictions | Upper label | Lower label | Neither label | Mean confidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Anger | Happiness | 495 | 73 | 341 | 81 | 59.40% |
| Happiness | Anger | 495 | 144 | 85 | 266 | 42.91% |
| Fear | Surprise | 495 | 126 | 105 | 264 | 42.64% |
| Surprise | Fear | 495 | 140 | 95 | 260 | 45.46% |
| All distinct pairs | | 20,790 | 4,012 | 5,076 | 11,702 | 45.13% |

When the lower portion was drawn from an image labeled happiness and the upper portion from one labeled anger, 341 of the 495 classifications corresponded to happiness. Upon interchanging the two portions, however, the number of classifications corresponding to happiness declined to 144, whilst that corresponding to anger increased from 73 to 85. This pattern differed from that observed for fear and surprise, wherein the label of the upper portion was predicted more frequently than the label of the lower portion in both arrangements.

Across all nine runs, 24.42% of the classifications corresponded to the label of the lower portion, compared with 19.30% for the upper portion. A majority of classifications (56.29%) corresponded to neither source label. In examining the effect of compositing itself, the proportion of classifications corresponding to the assigned label declined from 39.37% on the 385 unmodified images to 37.72% upon combining images belonging to the same class. Mean confidence, obtained by averaging the highest softmax probability per image over predictions, amounted to 47.57% for these controls and 45.13% for the conflicting composites.

An important limitation in interpreting these results is that the annotations pertain to the original images rather than the composites constructed from them. As such, the frequency with which the classifier predicts either source label cannot be interpreted as its accuracy on the composites. Furthermore, even among images belonging to the same class, differences in pose, alignment, and illumination may persist. The reported counts also encompass repeated classifications of the same composites across runs. Details concerning the [source row IDs](outputs/full/composite_sources.csv) and [prediction counts per pair and run](outputs/full/composites.csv) are provided separately.

![Difference between the percentages of lower and upper source matches for each ordered pair](outputs/full/figures/conflicting_expressions.png)

### Webcam demo

Double-click [demo/run_demo.cmd](demo/run_demo.cmd) to start the default Webcam mode. To enable the facial mesh, region outlines and aligned cropping at startup, run the following command from `final-project`.

```powershell
.\demo\run_demo.cmd --mesh --regions --align
```

See the [demo guide](demo/README.md) for installation, camera selection, controls and troubleshooting.

### Notebook demo

Open the notebook and run it in smoke mode to reproduce the workflow. See [all condition metrics](outputs/smoke/metrics.csv), [training history](outputs/smoke/runs/31109b167e97a97a57391da3/history.json), and the [implementation audit](IMPLEMENTATION_AUDIT.md).

## Discussion

The study calculated region visibility from the exact pixels covered by each overlay. The fixed grid only approximated facial anatomy on 48 × 48 images, so differences in pose and alignment could affect which features the overlays obscured. The held-out shapes and textures tested how well calibration transferred to unfamiliar synthetic coverings on FER2013. Whether the improvement persists when visibility must be estimated from photographs of people wearing masks or sunglasses remains an open question.

A similar limitation applies to the FER+ annotations. The votes provide a basis for examining disagreement about the original images. They cannot establish how observers would annotate the corresponding occluded images.

## Ethical Considerations

The expression labels used in the study reflect how annotators interpret an individual’s visible appearance, an interpretation that may differ across observers and contexts. Likewise, the results obtained on FER2013 may vary across demographic groups or lighting conditions. Given these considerations, the use of the classifiers should remain within the scope of controlled evaluation rather than serve as a basis for decisions concerning individuals. Furthermore, the original images should be obtained through their published source in accordance with its access terms.

## Conclusion

The extent to which lower-face occlusion affected classification varied across the seven expressions. Happiness and sadness exhibited comparable decreases in recall relative to the unmodified images. After accounting for the area covered, the difference between targeted and random placements was greater for happiness (18.20 percentage points) than for sadness (6.92 points).

For composites drawn from the anger and happiness classes, the classifiers predicted happiness more often when the lower portion came from the image labeled happiness. Across all expression pairs, however, 56.29% of classifications corresponded to neither source label. This limits how far the finding for anger and happiness can be generalized to other pairs.

Joint calibration yielded lower negative log-likelihood than logit-only calibration on unseen occlusions in all nine runs. A further evaluation with actual masks and sunglasses could test whether estimated region visibility offers a similar benefit.

## Future work

Facial blendshapes describe movements such as brow lowering, jaw opening and movement of the mouth corners. A follow-up study could train and compare three classifiers using CNN features alone, blendshape coefficients alone and both together. The comparison should use the same subject-separated splits and occlusions. Extracting blendshapes from the original face before covering it could leak hidden information, so each method should use only the image being classified.

Report landmark detection failures alongside accuracy, macro F1, NLL and ECE. Test real masks and sunglasses separately, including cases where the tracker failed. The present study used no blendshape features in training or classification.

## Installation

1. Open a terminal in this `final-project` folder with Python 3.14.
2. Install the matched Torch and TorchVision wheels for your system. Then run the following commands.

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

GitHub Pages
[View the project repository](https://github.com/fallerfare/csc173-1s-2026-villanueva.git)
