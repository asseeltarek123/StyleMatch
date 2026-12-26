# StyleMatch: clothing visual search

University team project (7 members), course "Representation Learning in Computer Vision & Pattern Recognition".
A web app: the user uploads a photo, the system returns the most similar clothing items from a catalogue.
Two approaches are compared with Recall@K: a classical pipeline (finished, with an API) and a fine-tuned CNN (finished).

**`README.md` tells the full story:** installation, every part, all results, decisions, and the guides for Members 6 and 7. Read it first. This file holds the short working rules. If the two disagree, stop and ask.

**Status:** stages 1 to 5B and 7 (web interface, `web/`) are finished. Stage 6 (ResNet) is trained and measured on validation: README.md section 15, `results/stage6/`. Do not tune it further on validation. To do: the final test, once.

## How to work with me
- Talk to me in English. Code, comments and file names stay in English.
- Work on one stage at a time. After each stage: run it, show me the real result, explain the idea briefly, then stop and wait for me.
- Every member must be able to explain their part to the professor, so prefer clear, simple code over clever code.
- Never report a number that did not come from an actual run, and never describe planned work as done.
- After each finished stage, update both README.md and CLAUDE.md.
- Do not download any dataset without my explicit approval. No COCO, DeepFashion2 or other extra dataset at this stage.

## Rules from the proposal
- No ready-made models from Hugging Face. The only pretrained model is a torchvision ResNet with ImageNet weights.
- Both HOG + SVM models (garment type, person detection) are trained by us. Do not use a ready-made detector such as OpenCV's built-in people detector.
- Segmentation: Gaussian blur and Canny outline the garment; morphology (opening, closing, hole filling) cleans its mask.
- Classical features: SIFT keypoints for prints, logos and textures; HOG and edge features for shape; colour histograms for colour. A bag-of-visual-words (BoVW) index makes search over the whole catalogue fast.
- Matching: Lowe's ratio test, then verification with a RANSAC-estimated 2D transformation (rotation, scaling, translation), so the same item still matches when rotated or resized.
- The web interface shows the results ranked by similarity.
- The search uses SIFT, not SURF: SURF is not in the standard pip build of OpenCV. Our own SURF (`stylematch/surf.py`, Member 7) is a separate comparison and must not change the search.
- No unnecessary frameworks or unrelated libraries.

## Datasets: one role each
Never mix results from different datasets in one table.
`python scripts/prepare_data.py --check --items 1000 --val-items 400` moves all three into `data/raw/` (`inshop/`, `ccp/`, `pennfudan/`). Treat `data/raw/` as read-only. `--check` compares names with annotations and opens every image. The two numbers matter: without them the script builds an older, smaller subset.

| Dataset | Used for | Metric | Status |
|---|---|---|---|
| DeepFashion In-shop | Retrieval (main comparison), garment-type classification | Recall@K; accuracy + per-class F1 | On disk |
| CCP (Clothing Co-Parsing) | Clothing segmentation | IoU, Dice | On disk |
| Penn-Fudan | Limited person detection experiment | Precision, Recall at IoU >= 0.5 | On disk |
| Our own photos | Small in-house end-to-end demo | Reported separately | Optional, nothing collected |

### DeepFashion In-shop
- 52,712 images (256x256 in those checked), 7,982 items. Official split: train 3,997 items / 25,882 images; query 14,218 images and gallery 12,612 images of the same 3,985 test items.
- The script also builds `data/subset/` (seed 42) for development, from 1000 official TRAINING items only:
  - `train/`: 600 items, 4098 images.
  - `val_query/` and `val_gallery/`: the same 400 other items, 1262 + 1406 images.
  - `data/subset_old/`, if present, is the first, smaller subset (300 items). Do not use it: its split differs, so 117 of its train items are now validation items.
- Official query/gallery (test) images stay in `data/raw/inshop/` and are LOCKED, see "Test-set rules".
- `data/subset/metadata.csv` columns: path, split, item_id, gender, category, x1, y1, x2, y2. `path` is relative to `data/subset/`. The box is the garment, in pixels.
- It is clean shop photography. Do not open images in bulk or print long listings.

### CCP
- 2,098 street-fashion photos; 1,004 have pixel-level annotations. Use only those for IoU and Dice.
- Annotations are `.mat` files; the `groundtruth` matrix has the photo's size and holds label numbers. Names are in `label_list.mat` (59 labels, index 0 is `null` = background).
- The labels are not only clothes: they include skin, hair, bags, shoes, glasses and jewellery. The agreed clothing labels are `CLOTHING` in `stylematch/ccp.py`; skin, hair, shoes, hosiery and accessories are not clothing. State this in the report.
- Fixed split in `splits/ccp_split.csv` (seed 42): 300 photos for choosing settings, 704 for the test. Do not change it.
- CCP is NOT a person detection dataset. Do not derive person boxes from its clothing masks.
- It has no item identities, so it cannot give Recall@K.

### Penn-Fudan
- Using Penn-Fudan is a team decision and has not been reviewed by the course staff. Never describe it as approved.
- 170 images, campus and street scenes. 423 annotated pedestrians: the original 345 plus 78 very small or heavily occluded people added later (`added-object-list.txt`).
- Fixed split in `splits/pennfudan_split.csv` (seed 42): 90 train, 30 validation, 50 test images. Do not change it.
- The same places appear in several splits: at least 16 of the 50 test images share a background with a train image. State this in the report.
- Split by original image FIRST, then extract samples. Crops from one image never appear in both training and testing.
- Positives: annotated pedestrian boxes. Negatives: background regions away from every annotated box, because every image contains people. Hard negatives come from training images only.
- Boxes are in `Annotation/*.txt`, PASCAL style, 1-based pixels.
- Some people are still not annotated, so a "background" crop may contain a person. Look at a sample of the negatives by eye.
- Limits: it is very small, and its backgrounds do not represent all real scenes. Present it as an educational experiment, never as proof that the detector works on arbitrary street photos.

### Our own photos
- Optional. Nothing has been collected, and there is no fixed number.
- This would be a demonstration, NEVER a benchmark. Its numbers cannot be compared with In-shop Recall@K.
- Show failures as well as successes.
- Get permission from everyone who appears, and keep the photos in `in_house/`, which is git-ignored. Never publish them.

## Test-set rules (most important)
The official query and gallery images (3,985 items) are the test set.
- Never use any of them for experiments, tuning, choosing features or preprocessing, model selection or debugging by score.
- Validation comes from official TRAINING items only, split by `item_id`, never by image. `data/subset/` already does this: 600 train, 400 validation.
- During development, search `val_query` against `val_gallery` and call the result validation Recall@K, never the final result. The gallery (1406 images) is much smaller than the official one (12,612), so these scores will look higher than the final ones.
- Small differences can still be noise: photos of one item are not independent.
- Fit SVMs, scalers, the k-means vocabulary and the CNN on training items only.
- After the final test, do not change the system and report the same test again as if it were untouched.

Status on 2026-12-25 (after stage 5B): no official query/gallery image has been used in any experiment. Test annotations were read only to count photos and boxes and to assert that no test item is in the training data; test images are opened only by the integrity check. All models in `models/` were trained on In-shop training items, except `person_hog_svm.joblib` (Penn-Fudan train images). If a member has run anything on test items elsewhere, write it here and disclose it in the report.

## Results so far (stages 2 to 5B)
The tables and charts are in `results/`; new runs write to `outputs/` (git-ignored).
- 2A, garment type, 12 classes (Denim merged into Pants, Suiting excluded), HOG + linear SVM trained on 3,544 training items (`load_full_training` in `stylematch/data.py`). Validation, 398 items: accuracy 0.5464, macro F1 0.4923; always "Tees" gives 0.2723 and 0.0357. Tuning is closed: do not tune this model again.
- 2B, person detection, Penn-Fudan test (50 images, IoU >= 0.5): precision 0.5714, recall 0.4828. The test set has been used: do not tune the detector and report the same test again as if it were untouched.
- 2B sanity check on In-shop train photos (not a metric): `find_person` wrongly returned a box on 20 of 20 flat-lay photos, and a box on only 4 of 20 front photos. It is not reliable on shop photos, so `find_region` skips it there.
- Routing check, share called plain: In-shop validation 38/39 flat-lay and 2540/2629 worn; Penn-Fudan validation 0/30; CCP 4/100.
- 3, segmentation (`stylematch/segment.py`), CCP test, 704 photos, mean IoU / Dice. The test has been used: do not tune on it.

| Mask | Clothing | Whole foreground |
|---|---|---|
| Whole image | 0.1572 / 0.2695 | 0.2324 / 0.3761 |
| Fixed centred rectangle | 0.5664 / 0.7161 | 0.6087 / 0.7538 |
| Segmentation, full photo | 0.3899 / 0.5374 | 0.5166 / 0.6579 |
| Segmentation inside `find_region` | 0.1697 / 0.2284 | 0.2020 / 0.2623 |

- The fixed rectangle beats our segmentation, because CCP people always stand in the centre. Report this openly.
- In-shop validation, IoU of the automatic box with the widened annotated box: upper 0.4588, lower 0.3824, full body 0.5137, all 0.4535 (whole image: 0.3357). A worn photo usually shows several garments, so the box can cover the whole outfit.
- The `find_region` row was measured before `find_person` was changed to the largest box. It was not re-run.
- Limits: edges cannot tell clothing from skin, hair, shoes or a textured background, and an outline that is cut off by the image border is not filled.

### Stage 4: features and visual words
- Choices were made on `splits/stage4_tuning.csv` (400 other training items, 1,320 queries, 1,473 gallery images). The vocabulary comes from training items outside tuning and validation. Validation was used only to report.
- Kept: SIFT on the crop enlarged 2x, 2,000 visual words, colour of the whole crop (our segmentation mask made it worse), weights colour 0.3, HOG 0.4, edges 0.1, SIFT words 0.2.
- Validation Recall@K:

| System | Standard @1 | @5 | @10 | @20 | Cross-variant @1 | @5 | @10 | @20 |
|---|---|---|---|---|---|---|---|---|
| Colour | 0.7670 | 0.8748 | 0.9025 | 0.9326 | 0.0707 | 0.1733 | 0.2520 | 0.3667 |
| HOG | 0.3463 | 0.4937 | 0.5650 | 0.6197 | 0.3600 | 0.5213 | 0.5827 | 0.6280 |
| Edges | 0.2100 | 0.3621 | 0.4509 | 0.5277 | 0.1960 | 0.3653 | 0.4640 | 0.5360 |
| SIFT words | 0.2456 | 0.4128 | 0.5048 | 0.6062 | 0.1413 | 0.2560 | 0.3213 | 0.4080 |
| Combination | 0.7393 | 0.8724 | 0.9128 | 0.9437 | 0.3613 | 0.5413 | 0.6227 | 0.6920 |
| Random | 0.0040 | 0.0197 | 0.0388 | 0.0752 | 0.0043 | 0.0212 | 0.0417 | 0.0808 |

- For stage 5: `models/stage4_search.joblib` (words, idf, scaling, weights), `data/features/val_query.joblib` and `val_gallery.joblib` (all features, SIFT keypoints in crop pixels, descriptors), `data/features/val_gallery_index.joblib`. All are git-ignored; rebuild with `scripts/stage4_tune.py`, then `scripts/stage4_evaluate.py`.
- Limits: HOG and edges profit from shop photos that share a pose. Cross-variant Recall@10 of the combination is 0.695 when another colour exists in the same view and 0.439 when it does not. On plain garments most SIFT keypoints lie on hair, other clothes and outlines.

### Stage 5: ratio test, RANSAC and end to end
- Chosen on the tuning set: shortlist 50 from the combination, ratio 0.7, RANSAC threshold 8 px, weight 0.1 on log(1 + inliers). Joining the shortlist with SIFT words did not help and was rejected.
- Validation Recall@K:

| System | Standard @1 | @5 | @10 | @20 | Cross-variant @1 | @5 | @10 | @20 |
|---|---|---|---|---|---|---|---|---|
| Annotated box, no RANSAC | 0.7393 | 0.8724 | 0.9128 | 0.9437 | 0.3613 | 0.5413 | 0.6227 | 0.6920 |
| Annotated box, RANSAC | 0.7512 | 0.8772 | 0.9160 | 0.9422 | 0.3827 | 0.5613 | 0.6360 | 0.7000 |
| Automatic crop, no RANSAC | 0.5380 | 0.7052 | 0.7623 | 0.8209 | 0.1800 | 0.3387 | 0.4293 | 0.5000 |
| Automatic crop, RANSAC | 0.5602 | 0.7250 | 0.7773 | 0.8249 | 0.2053 | 0.3720 | 0.4413 | 0.5133 |

- RANSAC helps a little. A correct photo is in the shortlist for 96.3% of queries (another colour: 79.2%).
- Cross-variant Recall@10 of the final system: 0.7082 when another colour exists in the same view (538 queries), 0.4528 when it does not (212). Script: `scripts/stage5_same_view.py`.
- Rotation test, 200 queries, final system, standard Recall@1: original 0.775, 15 deg 0.405, 45 deg 0.150, 90 deg 0.275, 180 deg 0.670, 0.5x 0.740, 1.5x 0.765. The system handles resizing, but NOT rotation: do not claim that it does.
- Limits: few inliers prove little (4 to 7 inliers: 16% of candidates correct; 15 or more: 90%). A search took about 0.5 s here, mostly matching (0.2 s when measured again in stage 5B). Most of the loss end to end comes from the automatic crop, so the manual crop matters.

### Stage 6: ResNet
- Final model: ResNet-18, run `small_rotation`, epoch 10, chosen on the tuning set (score 0.9061; `small_rotation_colour` 0.8970, `full_rotation_colour` 0.8107).
- Validation, annotated box, standard Recall@1 / @10: pretrained 0.5388 / 0.7956, fine-tuned 0.9469 / 0.9976. Cross-variant: 0.4067 / 0.6853 and 0.5853 / 0.8493. Fine-tuned with the automatic crop: 0.8217 / 0.9358, cross-variant 0.4480 / 0.7360.
- Rotation, 200 queries, standard Recall@1, fine-tuned: original 0.975, 15 deg 0.940, 45 deg 0.785, 90 deg 0.310, 180 deg 0.695. Do not claim that it handles 90 degrees.

### SURF against SIFT (Member 7, comparison only)
- `stylematch/surf.py` from scratch; `scripts/surf_compare.py`; tables in `results/surf/`; README.md section 14.1. Settings chosen on 300 tuning queries by keypoints alone: SURF threshold 0.00003, ratio 0.9; SIFT ratio 0.9.
- Validation, keypoints alone (right item has the most inliers): SIFT 0.454, SURF 0.530. SURF uses about twice as many points. Complete system, standard Recall@1: SIFT 0.751, SURF 0.758: too close to claim an improvement.
- In the app: "Show matching points" (`POST /matches`, `stylematch/surf_lines.py`) draws SURF matches for one clicked result. It must not change the ranking, and green lines are never called a proof.
- Our SURF is slower (658 ms against 50 ms per photo), because it is Python. Do not claim that it is fast.

### Stage 5B: query size, demo catalogue and API
- Query size: a query crop longer than 256 px is resized to 175 px (median training crop); smaller crops stay unchanged. Chosen on 200 tuning queries; always resizing to 175 px hurt normal photos. Only `search()` does this; the stage 5 scripts use small photos and do not need it. For the region, photos above 800 px are shrunk first.
- 200 validation queries, annotated box, standard Recall@1 / @10: normal 0.755 / 0.925 (identical to before), enlarged 4x 0.720 / 0.905, 10x 0.715 / 0.915. Automatic crop: 0.555 / 0.770, 0.510 / 0.790, 0.505 / 0.790. Enlarged small photos are blurred, so this does not prove how real phone photos behave.
- Demo catalogue (`scripts/stage5b_catalogue.py`, `data/features/demo_catalogue.joblib`, git-ignored, 932 MB): official training items only, 3,945 items, 8,484 photos (1,406 validation gallery photos and up to 2 photos of 3,545 other items). No validation query photo is in it. It contains tuning and vocabulary items, so it is for the demo, not for evaluation.
- The same 200 queries on the demo catalogue, standard Recall@1 / @10: annotated box 0.610 / 0.845, automatic crop 0.405 / 0.625. More photos make the search harder: expect the same on the official gallery.
- API: `api/main.py` (endpoints), `api/photo.py` (upload checks, EXIF), `api/methods.py` (search methods and match-strength label; Member 6 adds the ResNet here). Guide for Member 7: `docs/API.md`. Start: `.venv\Scripts\python -m api.main`, then http://127.0.0.1:8000/docs. It runs on 127.0.0.1 only and never saves uploads.
- Packages: `requirements.txt`, installed in `.venv`. All tests: `.venv\Scripts\python -m pytest tests -q`; tests that need `data/` are skipped without it.
- Team decision on rotation: the user turns the photo with a button (`rotate`); the system does not search several angles.
- Match strength: strong (15 or more inliers), medium (8 to 14), weak (4 to 7), none. On the demo catalogue, among the 10 best items of 200 queries, 12 of 19 strong, 25 of 50 medium and 47 of 416 weak results were correct. 6 of the 7 wrong strong ones show the same tattooed model: SIFT matched the person, not the garment. So never present "strong" as "same item".

## Retrieval evaluation
- Final result: train on the official training items, then search the full official query set against the full official gallery. Not the development subset.
- Recall@K = share of queries with at least one image of the same `item_id` in the top K. Report K = 1, 5, 10, 20.
- Always report two metrics side by side. A colour variant is the two-digit filename prefix (`02_1_front.jpg` -> 02).
  - Standard Recall@K: as defined above.
  - Cross-variant Recall@K: for each query, ignore gallery images of the same `item_id` AND the same variant. Use only queries that still have a correct image left, and state how many were used (750 of 1262 on validation).
  - Why: counted from the annotation list only, 13,593 of 14,218 official queries have a same-variant image in the official gallery. Standard Recall@K therefore mostly rewards finding another photo of the same variant.
- Both approaches use identical query and gallery images, the same crops and equivalent preprocessing.
- Compare three systems: classical, pretrained ResNet without fine-tuning, fine-tuned ResNet.
- Rotation/resize test: rotate and rescale some validation queries, and report how often the correct item is still found, with and without RANSAC.
- RANSAC re-ranks a shortlist only. If the full query set is too slow, stop and ask me; do not reduce it silently.
- Report separately: (a) retrieval with ground-truth boxes, (b) end-to-end with automatically detected regions, (c) anything after manual crop correction.

## CNN
- Start with classification: train ResNet to classify the training items, remove the classifier, use the features as embeddings, rank by cosine similarity.
- The query items are never seen in training, so classification accuracy is not the result. Recall@K on unseen items is.
- Use 2D-transformation augmentation. Triplet loss is optional future work.

## End-to-end flow
User photo -> the user's box, or `find_region` (`stylematch/region.py`) and a centred rectangle -> features -> shortlist -> RANSAC -> ranked items.
- `find_region` returns the region to analyse and the route it took:
  1. "plain background": shop and flat-lay photos, recognised by few edges at the left and right border (`has_plain_background`). Use the full image; person detection is skipped.
  2. "person": any other photo where `find_person` finds someone. Use the person box.
  3. "no person": any other photo. Use the full image. The app must never stop here.
- The search crop is a centred rectangle, 50% of the region's width and 70% of its height. On the tuning set it beat the segmentation box (score 0.4736 against 0.3815), so segmentation is measured and shown but not used for the search crop.
- `search(image, box=None, k=10)` in `stylematch/pipeline.py` runs everything; with `box` it uses the manual crop. Default catalogue: the validation gallery, for evaluation. The API passes `demo_catalogue`. The predicted garment type is information only, never a filter.
- Segmentation returns a mask and its box. If the mask is empty or below 5% of the region, it returns the whole region and says so.
- Person detection and clothing segmentation are different tasks, measured separately. Both are experimental and can be wrong.
- `find_person` returns the largest detection, and only if it is at least half the image height; otherwise None, so the full image is used. Chosen on the 300 CCP choosing photos: clothing IoU after segmentation 0.1836 with the most certain box, 0.2576 with the largest, 0.4122 with the largest of at least half the height, 0.4052 with the full image.
- Known weakness: the main person is still missed in many street photos. On those 300 photos a box is returned for 138, and 122 of these contain most of the main person; the others fall back to the full image.
- A manual crop adjustment is an optional recovery tool. It does not replace the automatic pipeline.

## Stages
| # | Stage | Member | Needs |
|---|-------|--------|-------|
| 1 | Data preparation and check, data loader, Recall@K code tried on validation with a colour-histogram baseline | 1 | In-shop |
| 2 | HOG + SVM: garment type (In-shop), then person detection (Penn-Fudan) | 2 | Penn-Fudan for the second part |
| 3 | Clothing segmentation and region: Gaussian blur, Canny, morphology (opening, closing, hole filling); IoU/Dice on CCP | 3 | CCP |
| 4 | SIFT, HOG, edge and colour features + BoVW index | 4 | Stage 1 |
| 5 | Ratio test + RANSAC 2D transformation, rotation/resize test, similarity ranking, backend API | 5 | Stages 1, 4 |
| 6 | ResNet fine-tuning with 2D-transformation augmentation, and the three-way comparison | 6 | Stage 1 |
| 7 | Web front end, integration, optional in-house end-to-end test | shared | Stage 1 for a first version |
| | SURF from scratch, compared with SIFT | 7 | Stages 4, 5 |

- Stages 1 to 5 and 7 are finished, and so is stage 6; the API serves the front end at http://127.0.0.1:8000.
- The final test (`scripts/stage8_final_test.py`, not run yet) runs once, after all decisions are fixed. Never start it with `--set official` without the user's explicit yes. An in-house test, if done, is a separate section of the report.

## Licensing
- The code is meant for a public GitHub repository. Never commit dataset photos, figures that show them, `data/` or `outputs/`. Look at every new image before adding it to `results/`.
- DeepFashion In-shop: its README restricts use to non-commercial research and education.
- CCP: the repository is labelled Apache-2.0, but it is not confirmed that this covers the photos and annotations.
- Penn-Fudan: its `readme.txt` says copyright is retained by the authors or other holders, and that such works may usually not be reposted without explicit permission.
- Check that academic use is permitted, and cite every dataset. Do not redistribute images or publish them with the app. `.gitignore` excludes photos and the data folders; do not weaken it.

## Other known issues
- Some In-shop boxes, mostly in side views, are very thin strips that miss the garment. Use the one shared crop function for both approaches, `crop_garment` in `stylematch/crop.py`: if the width is less than half the height, widen the box equally on both sides to half the height, inside the image. Never edit the original annotations.
- Clothes deform and many are plain, so RANSAC helps mainly with prints and logos.
- Images are small: at the original size a crop has a median of 55 SIFT keypoints, enlarged 2x it has 422 (tuning set). Enlarging adds keypoints, not real detail.
- Ask before installing large packages (PyTorch) or creating large files.
- CNN training may run on Google Colab. Keep the training script standalone, with paths as arguments.
