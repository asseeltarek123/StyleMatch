# StyleMatch: clothing visual search

Upload a photo of a garment and get the most similar items from a catalogue of clothing photos.

StyleMatch is a university team project (7 members) for the course **Representation Learning in Computer Vision & Pattern Recognition**. It answers one question in two ways: *how should a clothing photo be turned into numbers, so that similar garments get similar numbers?*

1. **Classical computer vision**: features designed by hand (colour histograms, HOG, edges, SIFT with a bag of visual words, RANSAC). **Finished, with a working API.**
2. **A CNN**: a torchvision ResNet fine-tuned on our data. **Finished: it clearly beats the classical system on validation.**

Both are compared on the same photos with Recall@K.

> **Continuing this project?** Read sections [1](#1-start-here), [2](#2-status-and-what-remains), [14](#14-member-7-surf-and-the-shared-web-interface), [15](#15-member-6-resnet) and [16](#16-the-final-test) first. Sections 7 to 12 explain every finished part, what was tried, what failed, and why each decision was made.

---

## Contents

1. [Start here](#1-start-here)
2. [Status and what remains](#2-status-and-what-remains)
3. [How the system works](#3-how-the-system-works)
4. [The datasets: links, reasons and limits](#4-the-datasets-links-reasons-and-limits)
5. [Installation from zero](#5-installation-from-zero)
6. [Data splits and the rules that protect the results](#6-data-splits-and-the-rules-that-protect-the-results)
7. [How we measure: Recall@K, standard and cross-variant](#7-how-we-measure-recallk-standard-and-cross-variant)
8. [Member 1: data and evaluation](#8-member-1-data-and-evaluation)
9. [Member 2: garment type and person detection](#9-member-2-garment-type-and-person-detection)
10. [Member 3: segmentation and region selection](#10-member-3-segmentation-and-region-selection)
11. [Member 4: features and visual words](#11-member-4-features-and-visual-words)
12. [Member 5: matching, RANSAC, ranking and API](#12-member-5-matching-ransac-ranking-and-api)
13. [All results in one place](#13-all-results-in-one-place)
14. [Member 7: SURF, and the shared web interface](#14-member-7-surf-and-the-shared-web-interface)
15. [Member 6: ResNet](#15-member-6-resnet)
16. [The final test](#16-the-final-test)
17. [Repository map](#17-repository-map)
18. [Reproducing everything, in order](#18-reproducing-everything-in-order)
19. [Decision log: what we tried, kept and rejected](#19-decision-log-what-we-tried-kept-and-rejected)
20. [Problems we met and what they taught us](#20-problems-we-met-and-what-they-taught-us)
21. [Known limits, stated openly](#21-known-limits-stated-openly)
22. [Troubleshooting](#22-troubleshooting)
23. [Questions to expect in the discussion](#23-questions-to-expect-in-the-discussion)
24. [Licences, sources and references](#24-licences-sources-and-references)
25. [Glossary](#25-glossary)

---

## 1. Start here

### If you are a student taking over

1. Read section 2 to see what is left, and section 3 for the big picture.
2. Install the project (section 5). You need the datasets: they are **not** in this repository.
3. Start the API and try a search (section 5, step 6). If that works, your setup is correct.
4. Go to your part: section 14 for SURF and the web interface, section 15 for the ResNet.
5. Read section 6 before you run any experiment. Breaking those rules would make the results worthless.

### If you work with an AI assistant (Claude, Claude Code or another)

Give it this README and [`CLAUDE.md`](CLAUDE.md), which holds the short working rules. A good first message:

```text
Read README.md and CLAUDE.md completely before doing anything.
I am continuing the StyleMatch project as Member <6 or 7>.
Tell me in your own words: what is finished, what I have to build, and which rules must not be broken.
Then propose the first small step. Work on one stage at a time, run it, show me the real result,
explain it simply, and stop for my approval. Never report a number that did not come from an actual run.
```

What the assistant must know:

- **The official DeepFashion query/gallery images are the locked test set.** They are used once, at the very end (section 16).
- **Choices are made on the tuning set. Validation is only for reporting.**
- **Both approaches must use the same queries, gallery and crops**, otherwise the comparison is unfair.
- **Do not re-tune finished parts** and report their old test again (person detector, segmentation, garment type).
- Results that look bad are part of the project. They are explained, not hidden.
- Every member must be able to explain their own code, so simple code is better than clever code.

### Working rhythm that served us well

One stage at a time: a clear request, an actual run, a report with numbers *and pictures*, a review, then the next stage. Looking at the pictures by eye found several problems that the numbers alone did not show (section 20).

---

## 2. Status and what remains

| # | Member | Task | Status |
|---|---|---|---|
| 1 | *(name)* | Dataset preparation; evaluation (Recall@K) | Done, except the final test |
| 2 | *(name)* | HOG + SVM: garment type and person detection | Done |
| 3 | *(name)* | Segmentation: Gaussian blur, Canny, morphology | Done |
| 4 | *(name)* | SIFT, HOG, edges, colour, bag of visual words | Done |
| 5 | *(name)* | Ratio test, RANSAC, ranking, backend API | Done |
| 6 | *(name)* | Fine-tune a pretrained ResNet, compare | Done (section 15) |
| 7 | *(name)* | SURF from scratch, compared with SIFT | Done (section 14.1) |
| | *(shared)* | Web interface | Done (section 14.2) |

**Recommended order for the remaining work**

1. **Try the web interface** with the real catalogue and a few real phone photos.
2. **Agree as a team that nothing changes any more.**
3. **Final test**, once, after every decision is fixed.
4. **Report and discussion.** A large share of each student's mark is explaining their own part and answering questions.

Optional: photograph a few garments yourselves (one flat-lay photo and two worn photos each) and show the system on them. This is a demonstration, never a benchmark.

---

## 3. How the system works

```mermaid
flowchart TD
    A[User photo] --> B[Fix phone orientation, optional rotate]
    B --> C{Garment box given?}
    C -- yes --> H[Crop the box]
    C -- no --> D{Plain background?}
    D -- yes --> F[Full image]
    D -- no --> E[Person detector: HOG + SVM]
    E -- main person found --> G[Person box]
    E -- nobody found --> F
    F --> I[Centred rectangle, 50% x 70% of the region]
    G --> I
    I --> J[Resize only if the crop is larger than 256 px]
    H --> J
    J --> K[Colour histogram]
    J --> L[HOG]
    J --> M[Edge grid]
    J --> N[SIFT to visual words]
    K & L & M & N --> O[Weighted sum: 0.3 / 0.4 / 0.1 / 0.2]
    O --> P[Top 50 photos]
    P --> Q[SIFT matching, ratio test, RANSAC]
    Q --> R[Ranked items]
```

The whole classical pipeline is one function, `search(image, box=None, k=10)` in [`stylematch/pipeline.py`](stylematch/pipeline.py).

**The idea in plain words.** A computer sees pixels, not "a blue shirt". Each feature describes the garment from one point of view:

| Feature | What it sees | What it misses |
|---|---|---|
| Colour histogram | how much of each colour | shape; the same garment in another colour |
| HOG | outlines and overall shape | rotated photos |
| Edge grid | where the garment has many edges | fine detail |
| SIFT visual words | prints, logos, textures | plain garments |

Each one makes different mistakes, so together they are better than any one alone. RANSAC then checks the best 50 candidates point by point.

---

## 4. The datasets: links, reasons and limits

### Why three datasets?

The proposal asks for three different jobs, and each job needs a different kind of label. No single small dataset has all of them.

| Job | Label it needs | DeepFashion In-shop | Our solution |
|---|---|---|---|
| Find similar garments | several photos of the *same item* | yes | **DeepFashion In-shop** |
| Find the person in a street photo | person boxes in street scenes | no: clean shop photos only | **Penn-Fudan** |
| Separate clothing from background, and measure it | pixel-level clothing masks | not in the files we use | **CCP** |

Each dataset has **one role and its own metric**. Results from different datasets are never mixed in one table.

### 4.1 DeepFashion, In-shop Clothes Retrieval (main dataset)

- Project page: <https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html>
- In-shop page: <https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/InShopRetrieval.html>
- Official Google Drive folder: <https://drive.google.com/drive/folders/0B7EVK8r0v71pVDZFQXRsMDZCX1E?resourcekey=0-4R4v6zl4CWhHTsUGOsTstw>

**Download exactly these files:**

| Drive folder | File | Size | Why |
|---|---|---|---|
| `Img` | `img.zip` | 792 MB | the photos (256 x 256) |
| `Eval` | `list_eval_partition.txt` | 5 MB | item ID of every photo and the official train/query/gallery split |
| `Anno` | `list_bbox_inshop.txt` | 5 MB | garment boxes |
| `Anno` | `list_item_inshop.txt` | 94 KB | item IDs |
| `Anno` | `list_landmarks_inshop.txt` | 7 MB | landmarks; moved into place by the script, not used otherwise |

**Do not download** `img_highres.zip` (7.7 GB), `densepose`, `segmentation`, `attributes` or the descriptions: they are not needed.

> **Download tip.** Google Drive may answer that the download quota of a file is exceeded. Being signed in to a Google account solved it for us; otherwise try again the next day. Do not download the whole folder, because it includes the 7.7 GB file. If a zip asks for a password, follow the download instructions on the project page.

**Contents:** 52,712 photos of 7,982 items. Official split: 3,997 training items (25,882 photos) and 3,985 *other* items for the test (14,218 query and 12,612 gallery photos).

**File names carry information:** `img/WOMEN/Dresses/id_00000002/02_1_front.jpg` means gender / category / item / colour variant `02` / view `front`.

### 4.2 CCP, Clothing Co-Parsing (segmentation)

- Repository: <https://github.com/bearpaw/clothing-co-parsing>
- Direct download: <https://github.com/bearpaw/clothing-co-parsing/archive/refs/heads/master.zip>

2,098 street-fashion photos; **1,004** have a label for every pixel (59 labels, `.mat` files). We use only those 1,004. CCP is *not* a person-detection dataset and has no item IDs, so it cannot give Recall@K.

### 4.3 Penn-Fudan (person detection)

- Page: <https://www.cis.upenn.edu/~jshi/ped_html/>
- Direct download: <https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip> (about 51 MB)

170 street and campus photos with person boxes and masks. The page speaks of 345 pedestrians, but the files contain **423**: 78 very small or strongly hidden people were added later (`added-object-list.txt`).

Using Penn-Fudan is a **team decision** and has not been reviewed by the course staff. The proposal says the SVMs are trained "on the project dataset", but DeepFashion In-shop has no person labels, so this one part needed another source.

### 4.4 Alternatives we examined and rejected

| Dataset | Why not |
|---|---|
| DeepFashion2 | 491,895 images in password-protected archives; far too large, no documented way to fetch only some images |
| ModaNet | its photos come from the PaperDoll collection, a single 43 GB file |
| Fashionpedia | only complete zip archives; sizes are not published |
| Street2Shop | the original servers are offline |
| COCO | possible later: photos can be fetched one by one. Only needed if the person detector must be improved |

### 4.5 Usage limits

The datasets are for non-commercial research and education. **Never commit or publish their photos**, including figures that show them. Details in section 24.

---

## 5. Installation from zero

Tested on Windows with Anaconda (Python 3.13). The demo catalogue needs about 1 GB of free memory. Commands are for the Windows command prompt.

**1. Get the code**

```bat
git clone https://github.com/asseeltarek123/StyleMatch.git
cd StyleMatch
```

To publish your own changes, fork the repository first and clone your fork.

**2. Create the environment**

```bat
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

If you already have Anaconda with NumPy, OpenCV, scikit-learn and scikit-image, add `--system-site-packages` to the first command to reuse them.

**3. Put the data in the project folder**, extracted, with these names:

```text
StyleMatch/
├── img/                          from img.zip (contains MEN/ and WOMEN/)
├── list_eval_partition.txt
├── list_bbox_inshop.txt
├── list_item_inshop.txt
├── list_landmarks_inshop.txt
├── clothing-co-parsing-master/   from the CCP zip
└── PennFudanPed/                 from PennFudanPed.zip
```

**4. Organise and check the data**

```bat
.venv\Scripts\python scripts\prepare_data.py --check --items 1000 --val-items 400
```

> **The two numbers matter.** Without them the script builds a smaller subset, and no result in this README can be compared.

This moves the datasets into `data/raw/` (nothing is deleted), opens every image, and builds `data/subset/`. Expected result:

| Split | Items | Photos |
|---|---|---|
| train | 600 | 4,098 |
| val_query | 400 | 1,262 |
| val_gallery | the same 400 | 1,406 |

If a number differs, stop and find out why. `python scripts\check_subset.py` checks the subset again at any time.

**5. Build the demo catalogue** (about 6 minutes, 932 MB, needed by the API)

```bat
.venv\Scripts\python -u scripts\stage5b_catalogue.py build
```

You can also copy `data/features/demo_catalogue.joblib` from a team member. The small trained models are already in `models/`, so nothing has to be trained first.

**6. Start the API**

```bat
.venv\Scripts\python -m api.main
```

Wait for `Uvicorn running on http://127.0.0.1:8000`, then open <http://127.0.0.1:8000> for the web interface. To try the API directly, open <http://127.0.0.1:8000/docs>. Choose **POST /search**, **Try it out**, and upload

`data\subset\val_query\WOMEN\Pants\id_00001435\02_3_back.jpg` with `x1=85, y1=1, x2=164, y2=236`.

The first result should be `id_00001435`. To see its photo, put `http://127.0.0.1:8000` before the returned `photo_url`. Stop the server with Ctrl+C.

If another program already uses port 8000, choose another one, for example `.venv\Scripts\python -m api.main --port 8001`, and open <http://127.0.0.1:8001>.

**7. Without the dataset: use the demo package**

The Colab notebook (section 15) also makes `demo_data.zip`: both catalogues, the trained ResNet and the photos the app shows. Extract it in the project folder after step 2 and continue with step 6. Steps 3 to 5 are then not needed. For the ResNet search, also install PyTorch:

```bat
.venv\Scripts\python -m pip install -r requirements-resnet.txt
```

**8. Run the tests**

```bat
.venv\Scripts\python -m pytest tests -q
```

All 120 tests pass with the datasets and the trained ResNet. Tests that need the datasets are skipped without them.

---

## 6. Data splits and the rules that protect the results

```mermaid
flowchart LR
    A[7,982 items] --> B[3,997 official TRAINING items]
    A --> C["3,985 official TEST items (LOCKED)"]
    B --> D["400 validation items: report only"]
    B --> E["400 tuning items: every choice of stages 4 and 5"]
    B --> F["remaining items: training and visual words"]
```

| Set | Items | Photos | Used for |
|---|---|---|---|
| `train` in `data/subset/` | 600 | 4,098 | first experiments |
| validation (`val_query`, `val_gallery`) | 400 | 1,262 + 1,406 | reporting results during development |
| tuning ([`splits/stage4_tuning.csv`](splits/stage4_tuning.csv)) | 400 other | 1,320 + 1,473 | choosing settings |
| full development training (`load_full_training()`) | 3,545 | 22,758 | training the garment classifier (without one Suiting item: 3,544 items, 22,753 photos) |
| vocabulary data (`load_vocabulary_data()`) | 3,145 | 19,965 | visual words; contains no tuning item |
| official query / gallery | 3,985 | 14,218 + 12,612 | **the final test, once** |

The full training set has 3,545 items instead of 3,597 (3,997 minus the 400 validation items), because items filed under two categories are left out.

### The rules

1. **Never use an official query or gallery image** for experiments, tuning, choosing features, choosing a model or debugging by score. It is like practising with the real exam paper: the mark would look good and mean nothing.
2. **Split by `item_id`, never by photo.** Photos of one garment must not be on both sides.
3. **Choose on the tuning set, report on validation.**
4. **Fit everything on training items only**: SVMs, scalers, the k-means vocabulary, the CNN.
5. **After the final test, change nothing** and do not report the same test again as if it were untouched.
6. Say clearly which set a number comes from.

**Status of the test set:** no official query or gallery image has been used in any experiment in this repository. Their annotations were read only to count photos and to assert that no test item enters the training data. The integrity check opened the files to see that they are not damaged. If anyone has run something on them elsewhere, it must be written here and in the report.

The splits of [Penn-Fudan](splits/pennfudan_split.csv) (90 train, 30 validation, 50 test) and [CCP](splits/ccp_split.csv) (300 for choosing, 704 for the test) are fixed files. **Both of those tests have been used**, so do not tune these parts and repeat the test.

---

## 7. How we measure: Recall@K, standard and cross-variant

**Recall@K** is the share of queries for which at least one photo of the *same item* is among the first K results. A result is correct when its `item_id` equals the query's; file names and visual similarity do not count.

### Why a second metric was necessary

Our very first system, a colour histogram, reached a Recall@1 of **0.888**. That was suspiciously good for a method that only counts colours. The reason: almost every query has a "sister photo" in the gallery, the same garment **in the same colour from the same photo session**. When those were hidden, the score collapsed from 0.875 to 0.141 on the queries where it could be measured.

This is a property of the dataset. In the official split, 13,593 of 14,218 queries (95.6%) have such a sister photo. So we always report two numbers:

| Metric | Question it answers |
|---|---|
| **Standard Recall@K** | Can the system find the item at all? (the usual DeepFashion metric) |
| **Cross-variant Recall@K** | Can it find the item **in another colour**? Photos of the query's own colour variant are ignored, and only queries that still have a correct photo count (750 of 1,262 on validation) |

The second metric shows whether a system understands the *garment* or only its colour. Code: [`stylematch/retrieval.py`](stylematch/retrieval.py).

---

## 8. Member 1: data and evaluation

**Task:** prepare the datasets, define honest splits, write the evaluation, and build a first baseline.

### Code

| File | Content |
|---|---|
| [`scripts/prepare_data.py`](scripts/prepare_data.py) | moves the datasets into `data/raw/`, checks every file, builds the subset |
| [`scripts/check_subset.py`](scripts/check_subset.py) | verifies the subset: no shared items, no repeated paths, boxes inside the images |
| [`stylematch/data.py`](stylematch/data.py) | `load_metadata`, `load_full_training`, `load_tuning`, `load_vocabulary_data`, `load_image` |
| [`stylematch/crop.py`](stylematch/crop.py) | `widen_box`, `crop_garment`: **the one crop function of the project** |
| [`stylematch/retrieval.py`](stylematch/retrieval.py) | `rank_gallery`, `recall_at_k`, `cross_variant_recall_at_k` |
| [`stylematch/color.py`](stylematch/color.py) | the colour histogram and its comparison |
| [`scripts/stage1_baseline.py`](scripts/stage1_baseline.py), [`scripts/stage1_boxes.py`](scripts/stage1_boxes.py) | baseline and box figures |

### How it works

1. **Preparation.** Items are sampled per category, so every category is represented. Items filed under two categories are left out, because their label is ambiguous. Each validation item's photos are divided into queries and gallery, so Recall@K works exactly as in the official test.
2. **The crop.** In 28% of the subset's boxes (1,919 of 6,766) the width is less than half the height, and in side views some boxes are **strips only 5 pixels wide** that cover an arm instead of the garment. In the whole dataset, 785 boxes are narrower than 20 pixels. `widen_box` widens such a box on both sides to half its height, inside the image. The original annotations are never changed. **Every method must use this function**, otherwise a comparison would measure the crops and not the methods.
3. **The baseline.** An HSV histogram with 16 x 4 x 4 bins, compared by histogram intersection (how much colour two crops share). Its settings were chosen once and never tuned: it is a reference point, not a final method.

### Result (validation)

| Colour baseline | R@1 | R@5 | R@10 | R@20 |
|---|---|---|---|---|
| Standard | 0.767 | 0.875 | 0.903 | 0.933 |
| Cross-variant | 0.071 | 0.173 | 0.252 | 0.367 |
| Random order, standard | 0.004 | 0.020 | 0.039 | 0.075 |

Colour finds other photos of the same variant, but hardly ever the same garment in another colour.

### Limits

The widened box is only a repair: it can include background, or still miss part of a garment. Garments that really are narrow, such as trousers, are widened too.

---

## 9. Member 2: garment type and person detection

**Task:** train two models ourselves with HOG features and a linear SVM. Ready-made detectors, such as the one built into OpenCV, are not allowed.

**HOG in one sentence:** divide the image into cells, note in each cell how strong the edges are in 9 directions, and compare neighbouring cells to cancel lighting. **A linear SVM** learns one weighted sum of these numbers per class, with as much distance between the classes as possible.

### 9.1 Garment type

| File | Content |
|---|---|
| [`stylematch/garment_type.py`](stylematch/garment_type.py) | class names, `prepare_crop`, `hog_vector` |
| [`scripts/stage2a_train.py`](scripts/stage2a_train.py) | cross-validation and training |
| [`scripts/stage2a_evaluate.py`](scripts/stage2a_evaluate.py) | evaluation on validation |

**12 classes.** Gender is ignored and near-duplicates are merged: Tees = Tees_Tanks + Graphic_Tees, Shirts = Blouses_Shirts + Shirts_Polos, Jackets = Jackets_Coats + Jackets_Vests. **Denim is part of Pants**: denim is a material, not a shape, and the Denim items in the training split are all trousers. Suiting is left out (only a handful of items).

**Method.** The grey crop is padded to a square and resized to 128 x 128; HOG with 16-pixel cells gives 1,764 numbers; `StandardScaler`; `LinearSVC` with class weights, C = 0.001. Settings were chosen by cross-validation **grouped by item**, so photos of one garment never sit on both sides.

**What improved it.** The first version was trained on 600 items and did much better on its own training photos than on validation (a gap of about 31 points): it was memorising. Training on 3,544 items that were already on disk narrowed the gap to about 15 points (0.695 against 0.546).

| Validation, 2,659 photos | Accuracy | Macro F1 |
|---|---|---|
| Always "Tees" | 0.272 | 0.036 |
| Round 1 (600 items, Denim counted as Pants) | 0.504 | 0.416 |
| **Round 2 (3,544 items), final** | **0.546** | **0.492** |

| Class | F1 | Class | F1 |
|---|---|---|---|
| Shorts | 0.810 | Rompers | 0.431 |
| Pants | 0.757 | Jackets | 0.404 |
| Dresses | 0.715 | Sweatshirts/Hoodies | 0.334 |
| Skirts | 0.696 | Sweaters | 0.316 |
| Tees | 0.606 | Leggings | 0.198 |
| Shirts | 0.446 | Cardigans | 0.194 |

Grouped into upper body, lower body and full body, it is right in **86.9%** of the photos: most mistakes are between similar garments, such as a shirt and a T-shirt. Leggings and cardigans have few examples. Tuning of this model is closed.

In the app the predicted type is **shown as information only**. It never filters results, because a wrong guess would hide the right item.

### 9.2 Person detection

| File | Content |
|---|---|
| [`stylematch/person.py`](stylematch/person.py) | boxes, HOG windows, sliding window, `find_person` |
| [`scripts/stage2b_split.py`](scripts/stage2b_split.py), [`stage2b_train.py`](scripts/stage2b_train.py), [`stage2b_evaluate.py`](scripts/stage2b_evaluate.py) | split, training, test |
| [`scripts/stage3_person_choice.py`](scripts/stage3_person_choice.py) | which detected box to return |

**How it works**

1. A 64 x 128 window slides over the photo and over smaller and smaller copies of it, so people of every size fit.
2. HOG turns each window into 3,780 numbers, and the SVM scores it.
3. **Hard negatives:** after the first training, the detector's own mistakes on the *training* photos are added as "not a person", and it is trained once more. On validation this raised F1 from 0.544 to 0.644.
4. **Non-maximum suppression** keeps the best of several overlapping boxes.

Settings (chosen on 30 validation photos): C = 0.01, score threshold 0.6, NMS overlap 0.3.

| Penn-Fudan test: 50 photos, 116 people, IoU ≥ 0.5 | |
|---|---|
| Correct / false / missed | 56 / 42 / 60 |
| Precision | 0.571 |
| Recall | 0.483 (0.558 for clearly visible people) |
| Photos where the best box is a person | 35 of 50 |
| Time per photo | 0.3 s |

**`find_person` returns the main person**, not the most certain detection, which was often a passer-by. It takes the largest box, and only if it is at least half as high as the photo. Compared on 300 CCP photos:

| Rule | Boxes returned | Contain most of the main person |
|---|---|---|
| Most certain (first version) | 261 | 71 |
| Largest | 261 | 122 |
| **Largest, at least half the photo height (kept)** | **138** | **122** |

**Limits.** This is an educational experiment with 90 training photos, not a general street detector. At least 16 of the 50 test photos share a background with a training photo, so the result may be slightly optimistic. About 5 of 50 "background" samples contain people that Penn-Fudan did not label, such as cyclists. In our street photos the main person is often missed; the system then uses the full image.

---

## 10. Member 3: segmentation and region selection

**Task:** outline the garment with Gaussian blur, Canny edges and morphology, and measure how well that works.

| File | Content |
|---|---|
| [`stylematch/segment.py`](stylematch/segment.py) | `segmentation_steps`, `segment` |
| [`stylematch/region.py`](stylematch/region.py) | `has_plain_background`, `find_region` |
| [`stylematch/ccp.py`](stylematch/ccp.py) | CCP masks, the list of clothing labels, IoU and Dice |
| [`scripts/stage3_route.py`](scripts/stage3_route.py), [`stage3_split.py`](scripts/stage3_split.py), [`stage3_tune.py`](scripts/stage3_tune.py), [`stage3_evaluate.py`](scripts/stage3_evaluate.py) | experiments |

### 10.1 Segmentation, step by step

| Step | Purpose | Setting |
|---|---|---|
| Resize | one setting fits all photo sizes | longer side 400 px |
| Gaussian blur | removes noise, so fewer false edges | 5 x 5 |
| Canny | draws lines where brightness changes sharply | thresholds 50 / 150 |
| Closing | joins small gaps in the lines | 7 px |
| Hole filling | turns closed outlines into areas | |
| Opening | removes thin leftovers | 33 px |
| Main region | keeps the largest area | |

If the mask is empty or below 5% of the region, the whole region is returned and marked as "not usable".

### 10.2 Result on 704 CCP test photos (mean IoU / Dice)

| Mask | Clothing | Whole person |
|---|---|---|
| Whole image | 0.157 / 0.270 | 0.232 / 0.376 |
| **Fixed centred rectangle** | **0.566 / 0.716** | **0.609 / 0.754** |
| Our segmentation, full photo | 0.390 / 0.537 | 0.517 / 0.658 |
| Our segmentation inside the detected person* | 0.170 / 0.228 | 0.202 / 0.262 |

"Clothing" does not include skin, hair, shoes, hosiery and accessories.
\* Measured with the first version of `find_person` and not repeated, because the test had already been used.

**A simple rectangle beats the segmentation, and we say so.** People in CCP always stand in the centre, so the rectangle is lucky there. But the segmentation has real limits: edges do not know what clothing is. Hair, skin and bags are included, brick walls and steps melt into the person, and an outline cut off by the image border cannot be filled. On In-shop validation the box around the mask has a mean IoU of 0.454 with the annotated box, against 0.336 for the whole image.

### 10.3 Plain or busy background?

The person detector "found" a person in **20 of 20** flat-lay photos: it had only ever seen streets. Instead of repairing the detector, we ask an easier question first: is the background plain?

`has_plain_background` removes grey padding bars and measures how many pixels in the outer 5% on the left and right have a noticeable edge. Up to 27% counts as plain.

| Photos not used for choosing the limit | Called plain |
|---|---|
| In-shop validation, flat-lay | 38 of 39 |
| In-shop validation, worn | 2,540 of 2,629 |
| Penn-Fudan validation | 0 of 30 |
| CCP | 4 of 100 |

`find_region` therefore has three routes: plain background → full image; person found → person box; nobody found → full image. The system never stops because nobody was found.

### 10.4 Is the segmentation used in the final search?

It was tested for two purposes on the tuning set, and lost both times, so the final search does not use it:

- **Colour only inside the mask:** score 0.420, against 0.537 for the whole crop.
- **Automatic search crop from the mask:** score 0.382, against 0.474 for a centred rectangle.

It was required, it is implemented and measured, and the decision not to rely on it follows from the numbers.

---

## 11. Member 4: features and visual words

**Task:** describe a garment with numbers, and make the search over a whole catalogue fast. This is the heart of the classical system.

| File | Content |
|---|---|
| [`stylematch/features.py`](stylematch/features.py) | `sift`, `edge_grid`, `crop_features` |
| [`stylematch/bovw.py`](stylematch/bovw.py) | vocabulary, tf-idf, `InvertedIndex` |
| [`stylematch/search.py`](stylematch/search.py) | `similarities`, `combine`, `objective` |
| [`scripts/stage4_tuning_split.py`](scripts/stage4_tuning_split.py), [`stage4_tune.py`](scripts/stage4_tune.py), [`stage4_evaluate.py`](scripts/stage4_evaluate.py), [`stage4_figures.py`](scripts/stage4_figures.py) | experiments |

### 11.1 The four features

| Feature | How | Comparison | Weight |
|---|---|---|---|
| Colour | HSV histogram of the whole crop, 256 numbers | histogram intersection | 0.3 |
| HOG | grey crop padded to 128 x 128, 16-px cells, 1,764 numbers | cosine | 0.4 |
| Edges | share of Canny edge pixels in an 8 x 8 grid | cosine | 0.1 |
| SIFT words | crop enlarged 2x, SIFT, 2,000 visual words, tf-idf | cosine | 0.2 |

**SIFT, not SURF.** The proposal says "SIFT/SURF". SURF is not in the standard OpenCV packages, because it is classed as non-free and needs a special build. SIFT is included and serves the same purpose. Section 14.1 compares it with our own SURF.

### 11.2 Bag of visual words

1. **SIFT** finds distinctive points (corners, spots, details of a print) and describes the area around each with 128 numbers that change little when the photo is rotated or resized.
2. **k-means** groups 100,000 descriptors from training photos into 2,000 groups. The centre of each group is a "visual word".
3. A photo becomes a list of how often each word occurs, like a text described by its words.
4. **tf-idf** gives rare words more weight than words that occur everywhere.
5. The **inverted index** stores, for each word, the photos that contain it. A search looks only at the query's own words.

### 11.3 Combining the features

The four similarities have different ranges, so each is first shifted and scaled to mean 0 and spread 1 (measured on the tuning set). Then comes a weighted sum. All 286 weightings in steps of 0.1 were tried. The goal was fixed beforehand: the average of standard Recall@1 and cross-variant Recall@10, so that colour alone could not win.

### 11.4 Results (validation, annotated boxes)

| System | Std R@1 | Std R@5 | Std R@10 | Std R@20 | Cross R@1 | Cross R@5 | Cross R@10 | Cross R@20 |
|---|---|---|---|---|---|---|---|---|
| Colour | **0.767** | 0.875 | 0.903 | 0.933 | 0.071 | 0.173 | 0.252 | 0.367 |
| HOG | 0.346 | 0.494 | 0.565 | 0.620 | 0.360 | 0.521 | 0.583 | 0.628 |
| Edges | 0.210 | 0.362 | 0.451 | 0.528 | 0.196 | 0.365 | 0.464 | 0.536 |
| SIFT words | 0.246 | 0.413 | 0.505 | 0.606 | 0.141 | 0.256 | 0.321 | 0.408 |
| **Combination** | 0.739 | 0.872 | **0.913** | **0.944** | **0.361** | **0.541** | **0.623** | **0.692** |
| Random order | 0.004 | 0.020 | 0.039 | 0.075 | 0.004 | 0.021 | 0.042 | 0.081 |

**The main result of the project so far:** the combination finds the same garment *in another colour* in the top 10 for **62.3%** of the queries, against 25.2% for colour alone. The price is a small loss in standard Recall@1 (0.767 to 0.739).

**Why bag of visual words?** One search over 12,612 photos takes about 0.06 s, of which the index needs 3 ms. Matching the SIFT points directly with every photo would take about 27 s (estimated from 500 measured pairs, on our computer).

### 11.5 Choices on the tuning set

| Choice | Result |
|---|---|
| Crop size for SIFT | original size: median 55 keypoints; enlarged 2x: 422. Score 0.203 against 0.281, so 2x |
| Vocabulary (at 2x) | 500 words 0.277, **2,000 words 0.281**, 5,000 words 0.280 |
| Colour area | **whole crop 0.537**, only inside our mask 0.420 |

### 11.6 Limits

- **Shops photograph every colour in the same pose, which helps HOG.** Cross-variant Recall@10 is 0.695 when another colour was photographed from the same view, but **0.439** when it was not. Real user photos are closer to the second case.
- On plain garments most SIFT points lie on hair, jeans and outlines, not on the garment.
- Enlarging a photo adds keypoints, not real detail. Several weightings are almost equally good, so the exact weights mean little.

---

## 12. Member 5: matching, RANSAC, ranking and API

**Task:** check the best candidates point by point, produce the final ranking, and offer the system as an API.

| File | Content |
|---|---|
| [`stylematch/matching.py`](stylematch/matching.py) | `nearest_two` (ratio test), `find_transformation` (RANSAC), `match_crops` |
| [`stylematch/search.py`](stylematch/search.py) | `make_shortlist`, `rerank` |
| [`stylematch/pipeline.py`](stylematch/pipeline.py) | **`search()`: the complete system** |
| [`api/main.py`](api/main.py), [`api/photo.py`](api/photo.py), [`api/methods.py`](api/methods.py) | the API |
| [`docs/API.md`](docs/API.md) | guide for the web interface |
| `scripts/stage5_*.py`, `scripts/stage5b_*.py` | experiments |

### 12.1 How it works

1. **Shortlist:** the 50 best photos of the combination. A correct photo is among them for 96.3% of the queries (79.2% in another colour). RANSAC cannot rescue the others.
2. **Lowe's ratio test:** each SIFT point looks for its two most similar points in the other photo. The match is kept only if the best is clearly better than the second (ratio below 0.7); otherwise it is ambiguous.
3. **RANSAC** repeatedly takes two random matches, computes the rotation, uniform scale and shift they imply (`cv2.estimateAffinePartial2D`), and counts how many other matches agree within 8 pixels. The largest agreeing group are the **inliers**. Fewer than 4, or an extreme scale, count as nothing.
4. **Re-ranking:** score + 0.1 x log(1 + inliers). The logarithm makes the first few agreeing points count more than the hundredth.
5. Each item appears once, with its best photo.

### 12.2 Results (validation)

| System | Std R@1 | Std R@5 | Std R@10 | Std R@20 | Cross R@1 | Cross R@5 | Cross R@10 | Cross R@20 |
|---|---|---|---|---|---|---|---|---|
| Annotated box, without RANSAC | 0.739 | 0.872 | 0.913 | 0.944 | 0.361 | 0.541 | 0.623 | 0.692 |
| **Annotated box, with RANSAC** | **0.751** | **0.877** | **0.916** | 0.942 | **0.383** | **0.561** | **0.636** | **0.700** |
| Automatic crop, without RANSAC | 0.538 | 0.705 | 0.762 | 0.821 | 0.180 | 0.339 | 0.429 | 0.500 |
| Automatic crop, with RANSAC | 0.560 | 0.725 | 0.777 | 0.825 | 0.205 | 0.372 | 0.441 | 0.513 |

- **RANSAC helps a little.** 23 queries gained first place and 8 lost it. At rank 1 it helps printed garments more than plain ones. Most correct pairs (74%) get no inliers at all, because clothes bend and the views differ.
- **The crop matters far more than RANSAC.** From a full photo, Recall@1 is 0.560; with a box around the garment it is 0.751. A worn photo shows several garments, and only the user knows which one is meant.

**Automatic crop** (tuning set, without RANSAC): centred rectangle of 50% x 70% **0.474**, segmentation box 0.382, full region 0.267. The annotated box scores 0.707.

### 12.3 Rotated and resized photos

The proposal says the same item should still match when rotated or resized. We tested it on 200 queries (standard Recall@1):

| Query | Colour | HOG | SIFT words | Final system |
|---|---|---|---|---|
| Original | 0.750 | 0.300 | 0.225 | 0.775 |
| Rotated 15° | 0.180 | 0.040 | 0.160 | 0.405 |
| Rotated 45° | 0.055 | 0.005 | 0.165 | 0.150 |
| Rotated 90° | 0.740 | 0.005 | 0.260 | 0.275 |
| Rotated 180° | 0.740 | 0.030 | 0.230 | 0.670 |
| Half size | 0.720 | 0.295 | 0.080 | 0.740 |
| 1.5 times the size | 0.755 | 0.305 | 0.170 | 0.765 |

**Resizing works. Rotation is only partly handled, and we do not claim otherwise.** SIFT words stay stable, as expected. HOG stores the *direction* of edges, so it fails when they turn, and with the largest weight it pulls the combination down. Colour fails at 15° and 45° because the corners that had to be filled change the histogram. **Decision:** the user turns the photo with a button; trying four angles for every search would be about four times slower and still not fix 15° or 45°.

### 12.4 Large phone photos

Catalogue photos have 256 pixels, a phone photo may have 4,000. A crop longer than 256 px is resized to 175 px, the median training crop; smaller crops stay unchanged. Normal photos keep exactly the same results (0.755), photos enlarged 10 times reach 0.715, and the search does not become slower. **Real phone photos have not been tested yet**, since enlarged shop photos are only blurred copies.

### 12.5 The demo catalogue

3,945 items and 8,484 photos, from official *training* items only: all validation gallery photos and up to 2 photos of every other item. **The validation query photos are not in it, so they can be used for honest demonstrations.**

| The same 200 queries | R@1 | R@10 |
|---|---|---|
| Validation gallery (1,406 photos), box | 0.755 | 0.925 |
| Demo catalogue (8,484 photos), box | 0.610 | 0.845 |
| Demo catalogue, automatic crop | 0.405 | 0.625 |

**More photos make the search harder. Expect lower numbers in the final test too**, whose gallery has 12,612 photos. The demo catalogue is not for evaluation, because it contains items used for tuning and for the visual words.

### 12.6 The API

FastAPI, local only (`127.0.0.1`), no database, uploads are never saved. A search takes about 0.2 s.

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, catalogue size, available methods |
| `POST /search` | photo, optional box, `rotate`, `k`, `method` → ranked items |
| `GET /photos/{path}` | catalogue photos only; no other file can be reached |

Phone orientation (EXIF) is corrected. JPEG, PNG and WebP up to 10 MB are accepted. Every error is one readable sentence with the right status code. Details in [`docs/API.md`](docs/API.md).

**`match_strength` is a hint, not a proof.** Strong = 15 or more inliers, medium = 8 to 14, weak = 4 to 7. On the small validation gallery 90% of the strong candidates were correct, but on the demo catalogue only 12 of 19. In 6 of the 7 wrong cases, SIFT had matched **the tattoos of the same model**, not the clothes. Never show "strong" as "same item", and never show `score` as a percentage.

---

## 13. All results in one place

| Part | Data | Result |
|---|---|---|
| Garment type, 12 classes | In-shop validation, 2,659 photos | accuracy 0.546, macro F1 0.492 (always "Tees": 0.272 / 0.036) |
| Upper / lower / full body | same | 0.869 |
| Person detection | Penn-Fudan test, 50 photos | precision 0.571, recall 0.483 |
| Segmentation, clothing | CCP test, 704 photos | IoU 0.390, Dice 0.537 (centred rectangle: 0.566 / 0.716) |
| Colour baseline | In-shop validation | R@1 0.767; cross-variant R@10 0.252 |
| **Final classical system, box** | In-shop validation | **R@1 0.751, R@10 0.916; cross-variant R@10 0.636** |
| Final classical system, automatic crop | In-shop validation | R@1 0.560, R@10 0.777; cross-variant R@10 0.441 |
| Cross-variant R@10, other colour in the same view / not | In-shop validation | 0.708 / 0.453 |
| Search time | 8,484 photos | about 0.2 s |
| ResNet, pretrained, box | In-shop validation | R@1 0.539, R@10 0.796; cross-variant R@10 0.685 |
| **ResNet, fine-tuned, box** | In-shop validation | **R@1 0.947, R@10 0.998; cross-variant R@10 0.849** |
| ResNet, fine-tuned, automatic crop | In-shop validation | R@1 0.822, R@10 0.936; cross-variant R@10 0.736 |
| SURF instead of SIFT, box (comparison only) | In-shop validation | R@1 0.758, R@10 0.919; cross-variant R@10 0.628 |
| Official test | | **not done** |

Validation numbers are *development* numbers. The final numbers come from section 16.

---

## 14. Member 7: SURF, and the shared web interface

### 14.1 SURF: another way to find and match points

SURF (Speeded-Up Robust Features) does the same job as SIFT: it finds distinctive points and describes them, so the same point can be found again in another photo. The standard OpenCV package does not contain it, so [`stylematch/surf.py`](stylematch/surf.py) builds it from scratch with NumPy.

**It does not change the search.** The app still ranks with SIFT, and no result of another section changes. SURF is a separate comparison, and the app can draw its matching points: click a result, then *Show matching points*.

| Step | What happens | Why |
|---|---|---|
| 1. Integral image | every value is the sum of all pixels above and to the left | the sum of any rectangle then costs four look-ups, however large it is |
| 2. Box filters | rectangles approximate the second derivatives Dxx, Dyy and Dxy | fast, thanks to step 1 |
| 3. Hessian determinant | Dxx · Dyy − (0.9 · Dxy)² is large at blobs; the best of 26 neighbours is a keypoint | finds points that can be recognised again |
| 4. Filter sizes | 9, 15, 21, 27 pixels, then 15 to 51, then 27 to 99 | finds small and large blobs: the filter grows, not the image |
| 5. Main direction | Haar wavelets around the point, sliding window of 60° | a turned photo gives the same description |
| 6. Descriptor | 4 x 4 squares with 4 sums each: 64 numbers (SIFT has 128) | describes the surroundings of the point |

Matching is the unchanged code of section 12: ratio test, then RANSAC. Simplification: keypoints are not refined between pixels and between filter sizes, as the original paper does.

**A fair comparison** (`scripts/surf_compare.py`). SURF and SIFT get the same photos, boxes and 50 candidates. The settings of both were chosen on 300 tuning queries by the same rule, *keypoints alone*: how often the right item has the most inliers. The score of the complete system hardly reacts to the keypoints (0.733 to 0.755, with the best weight for each setting), so choosing by it would mean choosing by chance. We noticed this in a first tuning run and changed the rule before looking at validation. Chosen: SURF threshold 0.00003, ratio 0.9; SIFT ratio 0.9.

**Results on validation** (1,262 queries, 750 cross-variant)

| Keypoints alone | Right item has the most inliers |
|---|---|
| SIFT, settings of section 12 | 0.391 |
| SIFT, ratio chosen for this comparison | 0.454 |
| **SURF** | **0.530** |

| Complete classical system | Std @1 | Std @10 | Cross @1 | Cross @10 |
|---|---|---|---|---|
| no keypoint check | 0.739 | 0.913 | 0.361 | 0.623 |
| SIFT + RANSAC (the finished system) | 0.751 | 0.916 | 0.383 | 0.636 |
| SIFT + RANSAC, ratio chosen for this comparison | 0.739 | 0.915 | 0.369 | 0.628 |
| SURF + RANSAC | 0.758 | 0.919 | 0.392 | 0.628 |

| Query turned by (200 queries, keypoints alone) | 0° | 15° | 45° | 90° | 180° |
|---|---|---|---|---|---|
| SIFT | 0.485 | 0.360 | 0.390 | 0.420 | 0.465 |
| SURF | 0.520 | 0.400 | 0.390 | 0.495 | 0.540 |

For turned queries the candidates stay those of the upright photo, so this table tests only the keypoints. It cannot be compared with section 12.3, where the whole search sees the turned photo.

| One processor core | Time per photo | 50 candidates | Points per photo (median of 51) |
|---|---|---|---|
| SIFT (OpenCV, compiled) | 50 ms | 718 ms | 491 |
| SURF (ours, Python) | 658 ms | 680 ms | 1,040 |

What this shows, and what it does not:

- **Alone, SURF finds the right item more often than SIFT here.** Part of the reason is that it uses about twice as many points. With a similar number (threshold 0.0003), it was 0.503 against 0.473 for SIFT on the 300 tuning queries, which could be chance.
- **In the complete system the difference is too small to claim an improvement**: 0.758 against 0.751, and cross-variant Recall@10 is slightly lower. Colour and HOG do most of the work.
- **Our SURF is slower**, although SURF is known for its speed: OpenCV's SIFT is compiled, ours is Python. This compares two programs, not two methods.
- The chosen threshold is the lowest one we tried, so a still lower one might be better.
- Like SIFT, it does not know what a garment is: in the example of `surf_figures.py`, many of the strongest points lie on arms, hands and outlines.

```bat
python -u scripts\surf_compare.py tune        :: about 18 min
python -u scripts\surf_compare.py validate    :: about 23 min
python scripts\surf_figures.py                :: pictures with matching lines, in outputs\surf (never publish them)
```

`validate` needs the files of `stage4_evaluate.py`. Tables: [`results/surf/`](results/surf/). Reference: Bay, Ess, Tuytelaars, Van Gool. *Speeded-Up Robust Features (SURF).* Computer Vision and Image Understanding, 2008.

**In the app.** *Show matching points* sends the photo, the box and the clicked result to `POST /matches`. [`stylematch/surf_lines.py`](stylematch/surf_lines.py) runs SURF, the ratio test and RANSAC on this one pair, which takes about two seconds. Green lines agree on one rotation, size and position; grey ones do not. At most 80 lines are drawn, chosen at random. Another garment can also have green lines, so the page says so and never calls them a proof.

### 14.2 Web interface (shared by the team)

Start the server (`.venv\Scripts\python -m api.main`) and open <http://127.0.0.1:8000>. The API serves the page itself, so no second server is needed. The interface is plain HTML, CSS and JavaScript in [`web/`](web/), without libraries.

**How it is used**

1. Choose a photo or drop one on the page.
2. Drag a box around the garment. The box can be moved, resized at its corners, and also controlled with the keyboard (arrow keys, Shift and arrow keys, Delete). This step matters most: Recall@1 rises from 0.560 to 0.751 on validation.
3. *Rotate 90°* turns the photo and removes the box, because it belonged to the old orientation.
4. *Search* shows 12 items in ranked order. A click on a card shows it next to the searched garment, and *Show matching points* draws the SURF matches between both (section 14.1).
5. Without a box the system chooses one, draws it and asks whether it is the right garment.
6. *Classical* / *ResNet* switches between the two approaches for the same photo and the same box. ResNet is grey until its model exists.

**How [`web/app.js`](web/app.js) works**

- **Coordinates.** The box is always stored in pixels of the photo *after rotation*, as the API expects. Only `photoPoint` (screen to photo) and `drawBox` (photo to screen) convert.
- **One pointer handler** draws, moves and resizes. When a corner is pulled, the opposite corner stays fixed.
- **Late answers.** Every search has a number. If the photo or box changes while the server is working, the old answer is ignored.
- **Switching methods.** Answers are kept until the photo or box changes, so switching back needs no new search. An automatic box is not sent back as a manual one, so both methods start from the same automatic crop.
- **Honest labels.** The score is not shown as a percentage. Only "strong" and "medium" matches are labelled, and never as "same item". The garment type is called a guess.
- Text from the server is inserted with `textContent`, never as HTML.

**For the demonstration:** use photos from `data/subset/val_query/`, with a box. A convincing moment: search with a photo turned by 90° (it fails), press *Rotate* until it is upright, search again.

---

## 15. Member 6: ResNet

> **Status: finished.** Trained on Google Colab with a GPU on 2026-12-26 with the settings below. The tables and charts are in [`results/stage6/`](results/stage6/).

### The task

Fine-tune a **torchvision** ResNet with ImageNet weights and compare **three systems** on the same photos: the classical system, the pretrained ResNet *without* fine-tuning, and the fine-tuned ResNet. Models from Hugging Face are not allowed.

### Run it

To repeat the training, open [`notebooks/train_resnet_colab.ipynb`](notebooks/train_resnet_colab.ipynb) in Google Colab with a GPU and follow its first cell. It prepares the data, trains, compares, and packs `demo_data.zip` for the web app. The three runs took 58 minutes together. The trained model is not on GitHub; it is inside `demo_data.zip`.

On a computer with the dataset and an NVIDIA card the same scripts work without Colab: section 18.

### How it works

1. **Crops** (`stage6_prepare.py`): the same annotated boxes and the same `crop_garment` as in the classical system, stored in one zip file as JPEG (quality 95).
2. **Network** ([`stylematch/cnn.py`](stylematch/cnn.py)): ResNet-18 without its last layer. A crop is padded with white to a square, resized to 224 x 224 and becomes 512 numbers, the *embedding*. Its length is set to 1, so a dot product of two embeddings is their cosine similarity.
3. **Training** (`stage6_train.py`): classification, one class per training item (`load_vocabulary_data()`: no tuning and no validation item). The score of a class is the cosine similarity with that class, divided by a temperature of 0.05. Zhai and Wu (2018) found this approach competitive on several retrieval datasets, including In-shop, and it is easier to explain than triplet loss.
4. **Augmentation**: random flip, rotation, shift and scale. Three runs are compared:

   | Run | Rotation | Colour changes |
   |---|---|---|
   | `small_rotation` | up to 15° | no |
   | `small_rotation_colour` | up to 15° | yes |
   | `full_rotation_colour` | up to 180° | yes |

5. **Choice**: after every epoch the tuning set is searched. The best epoch of the best run becomes the model, with the same score as in stages 4 and 5: the mean of standard Recall@1 and cross-variant Recall@10.
6. **Report** (`stage6_evaluate.py`): both networks on validation, with annotated and automatic crops, next to the stored classical results, and the rotation test on the same 200 queries. If the data is not the real validation set, the script says so and leaves the classical numbers out.
7. **Web app** (`stage6_catalogue.py`): the embeddings of the demo catalogue. The model and its catalogue carry the same identity number; a wrong pair is refused.

### Results on validation

Recall@K, with 1,262 standard and 750 cross-variant queries:

| System | Crop | Std @1 | Std @5 | Std @10 | Std @20 | Cross @1 | Cross @5 | Cross @10 | Cross @20 |
|---|---|---|---|---|---|---|---|---|---|
| Colour histogram | annotated box | 0.767 | 0.875 | 0.903 | 0.933 | 0.071 | 0.173 | 0.252 | 0.367 |
| Classical | annotated box | 0.751 | 0.877 | 0.916 | 0.942 | 0.383 | 0.561 | 0.636 | 0.700 |
| ResNet, pretrained | annotated box | 0.539 | 0.735 | 0.796 | 0.866 | 0.407 | 0.616 | 0.685 | 0.764 |
| **ResNet, fine-tuned** | annotated box | **0.947** | **0.989** | **0.998** | **0.998** | **0.585** | **0.777** | **0.849** | **0.909** |
| Classical | automatic | 0.560 | 0.725 | 0.777 | 0.825 | 0.205 | 0.372 | 0.441 | 0.513 |
| ResNet, pretrained | automatic | 0.343 | 0.538 | 0.624 | 0.703 | 0.249 | 0.429 | 0.495 | 0.581 |
| **ResNet, fine-tuned** | automatic | **0.822** | **0.914** | **0.936** | **0.952** | **0.448** | **0.648** | **0.736** | **0.816** |

![Results](results/stage6/results_chart.png)

What this shows:

- **Fine-tuning makes the difference, not the network alone.** Without it, ResNet finds the same item less often than the classical system (standard Recall@1 0.539 against 0.751), because it was trained to name objects, not to tell two shirts apart.
- **On cross-variant search even the pretrained ResNet is slightly better than the classical system** (Recall@10 0.685 against 0.636): it looks less at colour.
- **The fine-tuned ResNet with the automatic crop beats the classical system with a perfect box** (standard Recall@1 0.822 against 0.751). A good box still helps: 0.947.

### Which augmentation won (tuning set)

| Run | Best epoch | Std R@1 | Cross R@10 | Score |
|---|---|---|---|---|
| **`small_rotation`** | 10 | 0.940 | 0.872 | **0.906** |
| `small_rotation_colour` | 8 | 0.905 | 0.889 | 0.897 |
| `full_rotation_colour` | 11 | 0.837 | 0.784 | 0.811 |
| before training | | 0.536 | 0.716 | 0.626 |

Colour changes helped with other colour variants, as hoped, but cost more on the same variant. The first two runs are close, so this could partly be chance. Training with every angle was clearly worse within 12 epochs. We did not test whether a longer training would change that.

### Rotated and resized queries (200 validation photos, standard Recall@1)

| System | original | 15° | 45° | 90° | 180° | 0.5x | 1.5x |
|---|---|---|---|---|---|---|---|
| Classical | 0.775 | 0.405 | 0.150 | 0.275 | 0.670 | 0.740 | 0.765 |
| ResNet, pretrained | 0.560 | 0.385 | 0.120 | 0.110 | 0.210 | 0.460 | 0.565 |
| **ResNet, fine-tuned** | **0.975** | **0.940** | **0.785** | **0.310** | **0.695** | **0.880** | **0.975** |

The fine-tuned ResNet handles small rotations well, and even 45° much better than the classical system, although it was trained with at most 15°. **At 90° it fails too** (0.310), so the rotate button stays important.

### Say this openly

- These are **validation** numbers with a gallery of 1,406 photos. The official gallery has 12,612, so the final numbers will be lower.
- The best run was chosen on the tuning set and the numbers above come from other items.
- The demo catalogue contains items the network was trained on. It is for the demonstration; the measured results come from validation, whose items it has never seen.
- Classification accuracy on training items is *not* the result.

### Hardware

A 4 GB card is enough for ResNet-18 with small batches (start with 32), mixed precision and crops prepared in advance.

> **Older NVIDIA cards (Pascal, for example Quadro P2000 or GTX 10xx):** current PyTorch packages no longer support them. Use the CUDA 12.6 packages; PyTorch 2.14 is the last version that has them:
> ```bat
> pip install torch==2.14.* torchvision --index-url https://download.pytorch.org/whl/cu126
> ```
> Test with a real calculation, not only `torch.cuda.is_available()`:
> ```bat
> python -c "import torch; x=torch.randn(1000,1000,device='cuda'); print((x@x).shape)"
> ```

Use a separate environment. Without a suitable card, use Google Colab: the prepared crops are small, so there is no need to upload the whole dataset. Keep the training script standalone, with paths as arguments.

### Connection to the API

`resnet` in [`api/methods.py`](api/methods.py) has the same input and output as `classical`. At server start `start_resnet` switches it on if the model, its catalogue and PyTorch are there; otherwise the app offers the classical search only. `inliers` is always `None`, because RANSAC is not used.

---

## 16. The final test

**Once, after every decision about both systems is fixed.** Write the settings down first.

1. Queries: all 14,218 official query photos. Gallery: all 12,612 official gallery photos. Not a sample.
2. Annotated boxes with `crop_garment`, the same for all systems.
3. Systems: colour baseline, classical without and with RANSAC, pretrained ResNet, fine-tuned ResNet.
4. Metrics: standard and cross-variant Recall@1, 5, 10, 20, and the number of cross-variant queries.
5. Optionally, the same with the automatic crop in a separate table.

**Before you start**

- The script is `scripts/stage8_final_test.py`. **It has not been run on the official photos.** First run it with `--set validation`: it must repeat the numbers in sections 12 and 15. The classical numbers repeat exactly. The ResNet numbers differ a little, because section 15 reads the crops from JPEG copies: in a practice run with a retrained model, by up to 0.008 for the fine-tuned ResNet and up to 0.023 for the pretrained one.
- Then run `--set official --everything-is-fixed`. The script writes the settings down first, saves every finished part, and refuses to run a finished test again.
- **Memory:** the features of 8,484 photos take about 1 GB, so all 26,830 photos would need roughly 3 GB. Work in parts.
- **Time:** checking 50 candidates for each of the 14,218 queries with RANSAC may take an hour or more. Time 100 queries first. Do not quietly reduce the number of queries.
- Expect lower numbers than on validation, because the gallery is about nine times larger (section 12.5).
- After the test, change nothing. If a real error is found, correct it and say so in the report.

---

## 17. Repository map

```text
StyleMatch/
├── README.md               this file
├── CLAUDE.md               short working rules for AI assistants and team members
├── requirements.txt        package versions
├── stylematch/             the library: everything the system uses
│   ├── data.py             loading photos, boxes and splits
│   ├── crop.py             the one crop function
│   ├── retrieval.py        ranking, Recall@K, cross-variant Recall@K
│   ├── color.py            colour histogram
│   ├── garment_type.py     garment classes and HOG
│   ├── person.py           person detector
│   ├── region.py           plain background? which region?
│   ├── segment.py          blur, Canny, morphology
│   ├── ccp.py              CCP masks, IoU, Dice
│   ├── features.py         SIFT, HOG, edges, colour of one crop
│   ├── bovw.py             visual words, tf-idf, inverted index
│   ├── search.py           combining, shortlist, re-ranking
│   ├── matching.py         ratio test and RANSAC
│   ├── surf.py             SURF from scratch (comparison with SIFT)
│   ├── surf_lines.py       SURF matches of one pair, for "Show matching points"
│   ├── cnn.py              ResNet: embeddings and search
│   ├── crops.py            one zip file with all garment crops for the training
│   └── pipeline.py         search(): the complete classical system
├── api/                    FastAPI application
│   ├── main.py             endpoints
│   ├── photo.py            upload checks, orientation
│   └── methods.py          search methods: classical and ResNet
├── web/                    web interface: index.html, style.css, app.js
├── notebooks/              the ResNet training on Google Colab
├── scripts/                experiments, named after their stage
├── tests/                  automatic tests
├── splits/                 fixed lists of photos for tuning, CCP and Penn-Fudan
├── models/                 small trained models and settings
├── results/                result tables and charts
├── docs/API.md             API guide for the web interface
├── data/                   NOT in the repository: datasets, subset, features
└── outputs/                NOT in the repository: figures with dataset photos, logs
```

Stages and members: stage 1 = Member 1; 2a and 2b = Member 2; 3 = Member 3; 4 = Member 4; 5 and 5b = Member 5; 6 = Member 6; 7 = the shared web interface. The `surf_` files = Member 7.

| Model file | Content | Made by |
|---|---|---|
| `garment_type_hog_svm.joblib` | garment classifier | `stage2a_train.py` |
| `person_hog_svm.joblib` | person detector | `stage2b_train.py` |
| `stage4_search.joblib` | visual words, idf, scaling, weights | `stage4_tune.py` |
| `stage5_settings.json` | shortlist, ratio, RANSAC, crop and size settings | `stage5_tune.py`, `stage5_region.py`, `stage5b_query_size.py` |

---

## 18. Reproducing everything, in order

**You do not need this to use or continue the system.** It rebuilds every model and result from the raw data. Running it again overwrites the files in `models/`, so keep a copy. Times are from our computer and only a rough guide.

```bat
:: Member 1
python scripts\prepare_data.py --check --items 1000 --val-items 400
python scripts\check_subset.py
python scripts\stage1_boxes.py
python scripts\stage1_baseline.py

:: Member 2
python -u scripts\stage2a_train.py          :: about 12 min
python scripts\stage2a_evaluate.py         :: also needs the round-1 predictions, which are not in the repository
python scripts\stage2b_split.py             :: only if splits\pennfudan_split.csv is missing
python -u scripts\stage2b_train.py          :: about 1 min
python scripts\stage2b_evaluate.py

:: Member 3
python scripts\stage3_route.py
python scripts\stage3_split.py              :: only if splits\ccp_split.csv is missing
python scripts\stage3_tune.py               :: about 2 min
python scripts\stage3_evaluate.py           :: about 3 min
python scripts\stage3_person_choice.py

:: Member 4
python scripts\stage4_tuning_split.py       :: only if splits\stage4_tuning.csv is missing
python -u scripts\stage4_tune.py            :: about 9 min
python -u scripts\stage4_evaluate.py        :: about 6 min
python scripts\stage4_figures.py

:: Member 5
python -u scripts\stage5_tune.py            :: about 16 min
python -u scripts\stage5_region.py          :: about 9 min
python -u scripts\stage5_evaluate.py        :: about 12 min
python -u scripts\stage5_robustness.py      :: about 5 min
python scripts\stage5_same_view.py
python scripts\stage5_figures.py
python -u scripts\stage5b_query_size.py tune
python -u scripts\stage5b_query_size.py validate
python -u scripts\stage5b_catalogue.py build
python -u scripts\stage5b_catalogue.py report
python scripts\stage5b_match_strength.py
python scripts\stage5b_live_test.py

:: Member 6 (needs PyTorch; training needs a GPU)
python -u scripts\stage6_prepare.py
python -u scripts\stage6_train.py
python -u scripts\stage6_evaluate.py
python -u scripts\stage6_catalogue.py

:: The final test (section 16): validation first, official ONCE at the very end
python -u scripts\stage8_final_test.py --set validation
python -u scripts\stage8_final_test.py --set official --everything-is-fixed

:: Member 7
python -u scripts\surf_compare.py tune        :: about 18 min
python -u scripts\surf_compare.py validate    :: about 23 min
python scripts\surf_figures.py

:: Web interface
python scripts\stage7_bundle.py             :: optional: the package for a computer without the dataset
```

`python` stands for the Python of your environment (`.venv\Scripts\python`). Small differences in the last digits are normal: k-means and rounding differ between computers. **Never regenerate the files in `splits/`**, or old and new results can no longer be compared.

---

## 19. Decision log: what we tried, kept and rejected

| Question | Tried | Decision and reason |
|---|---|---|
| Which main dataset? | DeepFashion2, ModaNet, Fashionpedia, others | DeepFashion In-shop: named in the proposal, manageable size, several photos per item |
| Street photos and masks? | one big dataset or several small ones | CCP + Penn-Fudan: small downloads, one clear role each |
| Development set | first version: 500 items including 200 official **test** items | replaced before any experiment: development uses training items only |
| Validation size | 50 items | 400 items: with 50, only 15 queries failed and differences were chance |
| Metric | standard Recall@K only | plus cross-variant Recall@K: colour alone looked far too good |
| Very narrow boxes | use as they are | widen to half the height, for every method |
| Denim as a class | separate | part of Pants: a material, not a shape |
| Garment classifier | 600 items; 8-, 16- and 32-px cells; stretch or pad | 3,544 items, 16 px, pad (stretching was equally good) |
| Person: which box? | most certain; largest; minimum height | largest, at least half the photo height |
| Flat-lay photos seen as people | ignore small boxes | ask first whether the background is plain |
| Segmentation | 96 settings | kept as measured; a rectangle is better on CCP |
| SURF or SIFT | our own SURF against OpenCV's SIFT (section 14.1) | SIFT stays: SURF is not in the standard OpenCV packages, and in the complete system the difference is too small to matter |
| SIFT on small photos | original size | enlarge 2x: 422 instead of 55 keypoints |
| Vocabulary size | 500, 2,000, 5,000 words | 2,000: nearly equal, slightly best |
| Colour inside the mask | yes | no: clearly worse |
| Shortlist | half from the combination, half from SIFT words | top 50 of the combination: the mix did not help, not even for rotated photos |
| Weight of RANSAC | 0 to 1.0 | 0.1: more made results worse, 0 was slightly worse |
| Automatic crop | mask, full region, 4 rectangles | centred 50% x 70% |
| Rotation | search several angles | a rotate button |
| Large photos | always resize to 175 px | only crops longer than 256 px; always resizing hurt normal photos |
| Garment type as a filter | | information only: a wrong guess would hide the right item |
| ResNet augmentation | 15° rotation; plus colour changes; 180° plus colour changes | 15° without colour changes: best score on the tuning set |
| Demo catalogue | 1,406 validation photos | 8,484 photos, without the query photos |

---

## 20. Problems we met and what they taught us

These are useful in the discussion: they show how the results were checked.

1. **A result that was too good.** 0.888 for a colour histogram. Looking for the reason led to the cross-variant metric.
2. **Test items in the development set.** Our first plan would have tuned the system on official test items. It was corrected before any experiment.
3. **Boxes that were valid but wrong.** Every box was inside its image, so all automatic checks passed. Only looking at photos showed boxes that cover just an arm.
4. **A person in every T-shirt.** The detector returned a box on 20 of 20 flat-lay photos. A model only knows what it has seen.
5. **A step that made things worse.** Searching inside the detected person lowered the segmentation result from 0.390 to 0.170. Each step of a pipeline needs its own measurement.
6. **People in the "background".** Some negative samples contain people the dataset did not label.
7. **Tattoos.** SIFT matched a model's tattoos and called it a strong match. A high number of inliers proves that two photos show the same *pattern*, not the same *garment*.
8. **A limit that did not transfer.** "Strong" was right in 90% of the cases on the small gallery and in 63% on the large one. A threshold must be checked again when the data changes.
9. **Slow steps.** k-means and SIFT matching were the bottlenecks. Measuring first, then replacing one calculation, made them several times faster with the same results.

---

## 21. Known limits, stated openly

- **Street photos are hard.** Person detection and segmentation often fail with busy backgrounds. A box drawn by the user solves most of this.
- **Photos in the same pose make the task easier** than real life: 0.708 against 0.453 (cross-variant Recall@10).
- **Rotation** is only partly handled: at 90° both systems fail (Recall@1 0.275 classical, 0.310 ResNet).
- **Real phone photos and real street photos have not been tested** with the complete system.
- **Plain garments** give SIFT and RANSAC little to work with.
- Penn-Fudan is very small, and its test shares scenes with the training photos.
- If the user's garment is not in the catalogue, the system returns *similar* items. That is its purpose, but it cannot say "not found".
- Photos of one item are not independent, so small differences between systems can be chance.

---

## 22. Troubleshooting

| Problem | Solution |
|---|---|
| `prepare_data.py`: "Windows is using ..." | close Explorer windows and programs that have the folder open, run it again |
| "Not found: ..." | check the names and places in section 5, step 3 |
| Subset numbers differ | use `--items 1000 --val-items 400`; rename an old `data/subset` first |
| API does not start, catalogue missing | build it: section 5, step 5 |
| `/docs` page is empty | it loads its design from the internet; the API works without it |
| Port 8000 is already in use | start the server with `--port 8001` and open <http://127.0.0.1:8001> |
| Page cannot reach the API | start the server and open <http://127.0.0.1:8000>; do not open `index.html` as a file |
| "ResNet" is grey in the page | the model, its catalogue or PyTorch is missing: the server window says which |
| Upload refused (415) | iPhone HEIC photos are not supported: use JPEG, PNG or WebP |
| Warnings about the scikit-learn version | install the versions in `requirements.txt`, or retrain (section 18) |
| "no kernel image" or "not compatible" in PyTorch | older card: section 15 |
| A long run prints nothing | use `python -u` and write to a log file |

---

## 23. Questions to expect in the discussion

**What does the project do?** It is a search engine for clothing photos. We represent garments in two ways, hand-made features and a CNN, and compare which one finds the same item more often.

**Why three datasets?** Each task needs another kind of label, and no small dataset has all of them. Each has one role and one metric.

**Why two Recall numbers?** 95.6% of the official queries have a photo of the same colour variant in the gallery, so colour alone looks very good. The cross-variant number shows whether the shape was understood.

**Why not use the segmentation in the search?** We tested it twice and a simpler solution was better both times. We followed the measurements.

**Why does a rectangle beat the segmentation?** In CCP people stand in the centre. The rectangle fits this dataset; it does not understand clothing.

**Why bag of visual words, if RANSAC is more exact?** Speed. About 0.06 s for 12,612 photos against roughly 27 s for direct matching. So the words find candidates, and RANSAC checks only 50.

**Why does RANSAC help so little?** It assumes a rigid object. Clothes bend, many are plain, and the views differ.

**Why does HOG fail on rotated photos and SIFT not?** HOG stores edge directions in fixed positions. SIFT measures every point relative to its own main direction.

**Why a linear SVM?** It works well with long feature vectors, trains quickly, and its decision can be explained as a weighted sum.

**What are hard negatives?** The detector's own mistakes on training photos, shown to it again as "not a person".

**How do you know you did not overfit?** Settings were chosen on tuning items and reported on other items. For the combination the results stay close: cross-variant Recall@10 is 0.637 on tuning and 0.623 on validation, standard Recall@1 0.776 and 0.739. The official test has not been touched.

**Which approach is better, and why?** The fine-tuned ResNet: Recall@1 0.947 against 0.751, and 0.849 against 0.636 for other colours (Recall@10). It learned from our garments what makes two photos the same item, while the classical features are fixed by hand. The pretrained ResNet without fine-tuning reaches only 0.539, so the training matters, not just the network.

**Then why keep the classical system?** It needs no GPU, every step can be explained, and it shows how much the learning really adds.

**How is the ResNet trained?** Every training item is a class, and the network learns to recognise the item. Then we remove the classifier and keep the 512 numbers before it. Photos of the same garment get similar numbers, also for garments the network has never seen.

**Why not show the classification accuracy?** The items in the search are not among the training classes. Only Recall@K on unseen items answers our question.

**Why cosine similarity?** It compares the direction of two embeddings and ignores their length. In training we use the same comparison, so training and search fit together.

**Why augmentation?** Most items have only a few photos. Turning, moving and resizing them gives the network more variety and teaches it that a turned shirt is the same shirt. Colour changes stop it from relying on colour alone.

**How does the box get from the screen to the model?** The page stores it in pixels of the original photo after rotation and only converts it for drawing. The server cuts it out with the same crop function that was used for the catalogue.

**What would you improve first?** Garment localisation: the step from the automatic crop to a good box is worth more than anything else (0.560 to 0.751).

---

## 24. Licences, sources and references

### Datasets

| Dataset | What its files say |
|---|---|
| DeepFashion In-shop | restricted to non-commercial research and education; the authors do not own the copyright of the photos |
| CCP | the repository is labelled Apache-2.0; whether this covers the photos is not confirmed |
| Penn-Fudan | copyright stays with the authors or other holders; usually not to be reposted without permission |

**Do not publish dataset photos**, in this repository, a public website or a hosted version of the app. `.gitignore` excludes them; do not weaken it. This is a summary, not legal advice.

### References

- Liu, Luo, Qiu, Wang, Tang. *DeepFashion: Powering Robust Clothes Recognition and Retrieval with Rich Annotations.* CVPR 2016.
- Yang, Luo, Lin. *Clothing Co-Parsing by Joint Image Segmentation and Labeling.* CVPR 2014.
- Wang, Shi, Song, Shen. *Object Detection Combining Recognition and Segmentation.* ACCV 2007 (Penn-Fudan).
- Canny. *A Computational Approach to Edge Detection.* IEEE TPAMI 1986.
- Dalal, Triggs. *Histograms of Oriented Gradients for Human Detection.* CVPR 2005.
- Lowe. *Distinctive Image Features from Scale-Invariant Keypoints.* IJCV 2004.
- Sivic, Zisserman. *Video Google: A Text Retrieval Approach to Object Matching in Videos.* ICCV 2003.
- Fischler, Bolles. *Random Sample Consensus.* Communications of the ACM 1981.
- He, Zhang, Ren, Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- Zhai, Wu. *Classification is a Strong Baseline for Deep Metric Learning.* 2018. <https://arxiv.org/abs/1811.12649>

---

## 25. Glossary

| Term | Meaning |
|---|---|
| Item | one garment model, identified by `item_id`, possibly in several colours |
| Variant | one colour of an item: the two digits at the start of the file name |
| Query / gallery | the photo we search with / the photos we search in |
| Descriptor, embedding | the list of numbers that describes a photo or a point |
| IoU | overlap of two areas divided by their union: 1 is perfect |
| Dice | similar to IoU, but gives higher values for the same overlap |
| Precision / recall | how many detections are right / how many of the real ones were found |
| Macro F1 | F1 averaged over the classes, so rare classes count as much as common ones |
| Inliers | matches that agree on the same rotation, scale and shift |
| Tuning / validation / test | for choosing / for reporting during development / for the final result, once |
| Overfitting | learning the training examples by heart instead of the general rule |
