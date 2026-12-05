# Facial Expression Recognition Under Partial Occlusion

**CSC173 Intelligent Systems Final Project**

*Mindanao State University – Iligan Institute of Technology*

**Student** Villanueva · **Semester** First Semester, AY 2026–2027

## Abstract

This study tests how well three models classify facial expressions when parts of a face are covered. It uses synthetic eye-region and lower-face occlusions on FER2013 images as proxies for sunglasses and face masks. Across three architectures and three seeds, mean accuracy fell from 49.17% on unmodified images to 41.22% with eye-region occlusion and 29.77% with lower-face occlusion. Adding known region visibility to a confidence calibrator lowered negative log-likelihood on held-out occlusion patterns in all nine runs. These results describe controlled image overlays. Validation with people wearing actual masks or sunglasses remains open.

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

The notebook [RegionAwareFER.ipynb](RegionAwareFER.ipynb) contains the necessary code blocks to read and split the model and then apply occlusion settings from [config.json](config.json).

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

### Demo

Open the notebook and run it in smoke mode to reproduce the workflow. See [all condition metrics](outputs/smoke/metrics.csv), [training history](outputs/smoke/runs/31109b167e97a97a57391da3/history.json), and the [implementation audit](IMPLEMENTATION_AUDIT.md).

## Discussion

The experiment calculates visibility from the exact pixels covered by each overlay. The fixed grid approximates anatomy on 48 × 48 images, so pose and alignment can change which features an overlay hides. The test images come from FER2013, with synthetic coverings applied after capture. Held-out shapes and textures test transfer within that setup. FER+ votes describe the original images, so they can support an exploratory analysis of label disagreement but cannot measure how observers would label the covered images.

## Ethical Considerations

Expression labels describe how annotators interpret visible appearance. Their votes may differ across observers and contexts. Results on FER2013 may vary across demographic groups or lighting conditions. Keep the study within controlled evaluation and avoid using its predictions to make decisions about individuals. Obtain the original images through their published source and follow its access terms.

## Conclusion

Facial expression recognition remained possible under synthetic occlusion, with the lowest mean accuracy under lower-face coverage. Known region visibility improved the probabilities assigned to the reference labels on held-out overlay patterns. Testing actual accessories with estimated visibility would show how well these findings transfer.

## Installation

1. Open a terminal in this `final-project` folder with Python 3.14.
2. Install the matched Torch and TorchVision wheels for your system, then run:

   ```powershell
   python -m pip install -r requirements.txt
   python -m jupyter lab
   ```

3. Open `RegionAwareFER.ipynb` and run all cells. The default smoke mode uses CPU.
4. For pilot or full mode, select the intended `mode` in `config.json`. The local `data/fer2013.csv` and `data/fer2013new.csv` are already in place. The image CSV was obtained from a public Kaggle dataset and checked against FER+ for row count, partition alignment, and label agreement. [Public Kaggle dataset](https://www.kaggle.com/datasets/deadskull7/fer2013) · [Original competition](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data)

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
