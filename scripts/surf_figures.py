"""Pictures of SURF for the discussion (Member 7).

keypoints.png and matches.png show dataset photos: they stay in outputs/ and must never be published.
rotation.png is a chart without photos.

Run from the project root (after surf_compare.py tune and validate):
    python scripts/surf_figures.py
"""
import csv
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage5_robustness import change
from stylematch.crop import crop_garment
from stylematch.data import load_image, load_metadata
from stylematch.matching import match_crops
from stylematch.pipeline import STORE, load_model, load_settings
from stylematch.surf import surf

OUT = ROOT / "outputs" / "surf"
GREEN, GREY = "#1d9a4b", "#b5b5b5"
LINES = 80  # more lines would hide the garments


def show_keypoints(crop, points, path):
    """Circles show the size of a keypoint, the line inside its main direction. The 60 strongest."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 6))
    for ax in axes:
        ax.imshow(crop)
        ax.axis("off")
    axes[0].set_title("garment")
    axes[1].set_title(f"SURF: 60 strongest of {len(points)} keypoints", fontsize=10)
    for x, y, size, angle, _ in points[np.argsort(-points[:, 4])[:60]]:
        axes[1].add_patch(plt.Circle((x, y), size, fill=False, color=GREEN, linewidth=1))
        axes[1].plot([x, x + size * np.cos(np.radians(angle))], [y, y + size * np.sin(np.radians(angle))], color=GREEN, linewidth=1)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def draw_matches(ax, crop_a, crop_b, found, points_a, points_b, title):
    """Both crops side by side, with a random part of the matches.

    Green lines agree with one transformation (inliers), grey ones do not.
    """
    gap, height = 15, max(crop_a.shape[0], crop_b.shape[0])
    canvas = np.full((height, crop_a.shape[1] + gap + crop_b.shape[1], 3), 255, np.uint8)
    canvas[:crop_a.shape[0], :crop_a.shape[1]] = crop_a
    canvas[:crop_b.shape[0], crop_a.shape[1] + gap:] = crop_b
    ax.imshow(canvas)
    shown = np.random.default_rng(0).permutation(len(found["matches"]))[:LINES]
    for (a, b), good in sorted(zip(found["matches"][shown].tolist(), found["agree"][shown]), key=lambda m: m[1]):
        ax.plot([points_a[a, 0], points_b[b, 0] + crop_a.shape[1] + gap], [points_a[a, 1], points_b[b, 1]],
                color=GREEN if good else GREY, linewidth=1 if good else 0.6)
    ax.set_title(f"{title}\n{found['inliers']} inliers of {len(found['matches'])} matches", fontsize=10)
    ax.axis("off")


def rotation_chart(path):
    with open(OUT / "rotation.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, colour, marker in (("SIFT", "#1d4fa3", "o"), ("SURF", GREEN, "s")):
        mine = [r for r in rows if r["keypoints"] == name]
        ax.plot([r["degrees"] for r in mine], [float(r["right_item_has_most_inliers"]) for r in mine], color=colour, marker=marker, label=name)
    ax.set_ylim(0, 1)
    ax.set_xlabel("query turned by (degrees)")
    ax.set_title("Keypoints alone: the right item has the most inliers (200 queries)", loc="left", fontsize=10)
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    saved, queries, gallery = joblib.load(STORE / "surf_validation.joblib"), load_metadata("val_query"), load_metadata("val_gallery")
    ratio, threshold, limit = saved["settings"]["ratio"], saved["settings"]["threshold"], load_settings()["threshold"]
    crop = lambda r: crop_garment(load_image(r), r["box"])
    match = lambda a, b: match_crops(a[0], a[1], b[0], b[1], ratio, limit)

    # The query with the most inliers on another photo of its item, and that photo.
    best = (0,)
    for i, q in enumerate(queries[::4]):
        for j, g in enumerate(gallery):
            if g["item_id"] == q["item_id"]:
                n = match(saved["query"][4 * i], saved["gallery"][j])["inliers"]
                best = max(best, (n, 4 * i, j))
    _, i, j = best
    query, right = crop(queries[i]), crop(gallery[j])
    a, b = saved["query"][i], saved["gallery"][j]
    show_keypoints(query, a[0], OUT / "keypoints.png")

    turned = change(query, 45, 1)
    t = surf(turned, load_model()["enlarge"], threshold)
    # The other item that fools SURF most.
    others = [(match(a, saved["gallery"][k])["inliers"], k) for k, g in enumerate(gallery) if g["item_id"] != queries[i]["item_id"]]
    w = max(others)[1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    draw_matches(axes[0], query, right, match(a, b), a[0], b[0], "same item")
    draw_matches(axes[1], turned, right, match(t, b), t[0], b[0], "same item, query turned by 45 degrees")
    draw_matches(axes[2], query, crop(gallery[w]), match(a, saved["gallery"][w]), a[0], saved["gallery"][w][0], "most similar other item")
    fig.tight_layout()
    fig.savefig(OUT / "matches.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    rotation_chart(OUT / "rotation.png")
    print("query", queries[i]["path"], "| photo", gallery[j]["path"], "| other", gallery[w]["path"])


if __name__ == "__main__":
    main()
