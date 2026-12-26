# Results

Copies of the small result tables and charts, made by the scripts in `scripts/` (which write to `outputs/`). They contain no dataset photos and no per-photo lists. The explanations are in the [main README](../README.md); the section is given below.

Tables from different datasets are never compared with each other. "Validation" and "tuning" are DeepFashion In-shop *training* items. The official test has not been run.

## stage1: colour baseline (section 8)

| File | Shows |
|---|---|
| `baseline_recall.csv` | Recall@K of the colour histogram and of a random order, validation |
| `first_subset_baseline_recall.csv` | the same on the first, smaller subset (50 validation items). No longer used; it explains the 0.888 in section 7 |

## stage2a: garment type (section 9.1)

| File | Shows |
|---|---|
| `summary.csv` | accuracy and macro F1 of round 1, round 2 (final) and always "Tees", validation |
| `per_class.csv` | precision, recall and F1 of each class |
| `body_parts.csv` | how often the class, and at least the body part, is right |
| `cv_results.csv` | cross-validation: stretch or pad, and the choice of C |
| `confusion_matrix.png` | which classes are confused (final model) |
| `round1_*` | the first version: 600 training items, Denim as its own class |

In `summary.csv` round 1 has accuracy 0.504, in `round1_summary.csv` 0.489: the first counts Denim as Pants, like the final model.

## stage2b: person detection on Penn-Fudan (section 9.2)

| File | Shows |
|---|---|
| `test_results.csv` | precision, recall and time on the 50 test photos |
| `validation_search.csv` | settings tried on the 30 validation photos, before and after hard negatives |

## stage3: segmentation and region (section 10)

| File | Shows |
|---|---|
| `results.csv` | IoU and Dice on 704 CCP test photos; box IoU on In-shop validation |
| `tuning.csv` | 96 segmentation settings and 20 rectangles on the 300 CCP choosing photos |
| `tuning_first_search.csv` | an earlier search with other values; `tuning.csv` replaced it |
| `route_check.csv` | how many photos are called plain, and the route they take |
| `person_choice.csv` | which detected box to return, compared on the 300 choosing photos |

The rows with `find_region` in `results.csv` were measured with the first version of `find_person`.

## stage4: features and visual words (section 11)

| File | Shows |
|---|---|
| `results.csv`, `results_chart.png` | Recall@K of each feature and of the combination, validation |
| `tuning.csv` | keypoints, vocabulary sizes, colour area and all 286 weightings, tuning set |
| `body_groups.csv` | cross-variant Recall@10 for upper, lower and full body |
| `speed.csv` | time of each step of a search |

## stage5: ratio test, RANSAC, end to end (section 12)

| File | Shows |
|---|---|
| `results.csv` | with and without RANSAC: annotated box, printed and plain garments, automatic crop; validation |
| `tuning.csv` | ratio, RANSAC threshold and weight, tuning set |
| `region_tuning.csv` | automatic crops compared, tuning set |
| `robustness.csv`, `robustness.png` | rotated and resized queries |
| `same_view.csv` | with and without another colour in the same view |

## stage5b: query size and demo catalogue (sections 12.4 to 12.6)

| File | Shows |
|---|---|
| `query_size_tuning.csv` | which crops to resize, 200 tuning queries |
| `query_size.csv` | normal and enlarged photos, 200 validation queries |
| `demo_catalogue.csv` | size, memory, time and Recall@K of the demo catalogue |
| `match_strength.csv` | how often each match-strength label is right |

## surf: SURF against SIFT (section 14.1)

| File | Shows |
|---|---|
| `results.csv` | the complete classical system without keypoints, with SIFT and with SURF, validation |
| `keypoints_alone.csv` | how often the right item has the most inliers, validation |
| `rotation.csv`, `rotation.png` | the same with turned queries, 200 validation queries |
| `speed.csv` | time on one processor core |
| `tuning.csv`, `settings.json` | thresholds, ratios and weights on 300 tuning queries, and the choice |

## stage6: ResNet (section 15)

| File | Shows |
|---|---|
| `results.csv`, `results_chart.png` | colour histogram, classical, pretrained and fine-tuned ResNet, validation |
| `robustness.csv`, `robustness.png` | rotated and resized queries, classical and both networks |
| `tuning.csv` | every epoch of the three training runs, tuning set |
