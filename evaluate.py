"""Score the pretrained model against LIVECell ground truth."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as coco_mask

from analyze import load_model, segment, stats


def ground_truth(anns, height, width):
    masks = np.zeros((height, width), dtype=np.int32)
    for i, ann in enumerate(anns, 1):
        rle = coco_mask.merge(coco_mask.frPyObjects(ann["segmentation"], height, width))
        masks[coco_mask.decode(rle).astype(bool)] = i
    # make labels consecutive (a cell can be fully hidden by a later one)
    _, relabelled = np.unique(np.concatenate([[0], masks.ravel()]), return_inverse=True)
    return relabelled[1:].reshape(height, width)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="folder with LIVECell test images")
    parser.add_argument("--annotations", required=True, help="livecell_coco_test.json")
    parser.add_argument("--per-type", type=int, default=5)
    args = parser.parse_args()

    from cellpose.metrics import average_precision
    import torch

    data = json.loads(Path(args.annotations).read_text())
    anns = data["annotations"]
    anns = anns.values() if isinstance(anns, dict) else anns
    by_image = defaultdict(list)
    for ann in anns:
        by_image[ann["image_id"]].append(ann)

    by_type = defaultdict(list)
    for info in data["images"]:
        by_type[info["file_name"].split("_")[0]].append(info)

    paths = {p.name: p for p in Path(args.images).rglob("*.tif")}
    model = load_model(gpu=torch.cuda.is_available())
    random.seed(42)
    rows = []

    for cell_type, infos in sorted(by_type.items()):
        for info in random.sample(infos, min(args.per_type, len(infos))):
            image = np.array(Image.open(paths[info["file_name"]]))
            truth = ground_truth(by_image[info["id"]], info["height"], info["width"])
            pred = segment(model, image)
            t, p = stats(truth), stats(pred)
            ap = average_precision(truth, pred, threshold=[0.5])[0]
            rows.append({
                "cell_type": cell_type,
                "image": info["file_name"],
                "true_cells": t["cells"],
                "pred_cells": p["cells"],
                "count_error_pct": abs(p["cells"] - t["cells"]) / max(t["cells"], 1) * 100,
                "confluency_error_points": abs(p["confluency"] - t["confluency"]),
                "ap50": float(ap[0]),
            })
            print(rows[-1])

    with open("results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'type':10}{'count err %':>12}{'conf err':>10}{'AP50':>8}")
    for name in sorted(by_type) + ["ALL"]:
        group = [r for r in rows if name in ("ALL", r["cell_type"])]
        mean = lambda key: np.mean([r[key] for r in group])
        print(f"{name:10}{mean('count_error_pct'):12.1f}"
              f"{mean('confluency_error_points'):10.1f}{mean('ap50'):8.2f}")


if __name__ == "__main__":
    main()
