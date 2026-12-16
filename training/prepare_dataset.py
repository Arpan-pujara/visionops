"""Merge raw sources (base dataset + CVAT exports) into one YOLO dataset with stable splits.

Splits are assigned by hashing the image's *content*, not by random shuffle, so:
  * an image never moves between train/val/test as the dataset grows (no leakage between
    retrains, and val metrics stay comparable across model versions);
  * duplicate frames uploaded twice land in the same split.

Output: data/processed/{images,labels}/{train,val,test}/ + data/processed/dataset.yaml
"""

from __future__ import annotations

import hashlib
import shutil
from collections import Counter
from pathlib import Path

import yaml

from common import DATA, ROOT, load_params, write_json

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_for(digest: str, val: float, test: float) -> str:
    u = int(digest[:8], 16) / 0xFFFFFFFF
    return "test" if u < test else "val" if u < test + val else "train"


def find_sources(raw: Path) -> list[Path]:
    """A source is any directory containing a data.yaml (Ultralytics export layout)."""
    return sorted(p.parent for p in raw.rglob("data.yaml"))


def read_names(data_yaml: Path) -> dict[int, str]:
    names = yaml.safe_load(data_yaml.read_text())["names"]
    return (
        dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    )


def main() -> None:
    params = load_params()["data"]
    classes: list[str] = params["classes"]
    cls_idx = {c: i for i, c in enumerate(classes)}
    class_map: dict[str, str] = params["class_map"]

    out = DATA / "processed"
    if out.exists():
        shutil.rmtree(out)
    for s in ("train", "val", "test"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)

    stats: Counter = Counter()
    seen: set[str] = set()
    for src in find_sources(DATA / "raw"):
        names = read_names(src / "data.yaml")
        for img in src.rglob("*"):
            if img.suffix.lower() not in IMG_EXT or "images" not in img.parts:
                continue
            digest = hashlib.sha1(img.read_bytes()).hexdigest()
            if digest in seen:
                stats["duplicates"] += 1
                continue
            seen.add(digest)
            # labels/<same relative path>.txt
            rel = Path(*img.parts[img.parts.index("images") + 1 :]).with_suffix(".txt")
            lbl = Path(*img.parts[: img.parts.index("images")], "labels", rel)
            lines = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        stats["malformed"] += 1
                        continue
                    target = class_map.get(names.get(int(parts[0]), ""))
                    if target is None:
                        stats["unmapped_label"] += 1
                        continue
                    lines.append(" ".join([str(cls_idx[target]), *parts[1:]]))
                    stats[f"class_{target}"] += 1
            split = split_for(digest, params["val_fraction"], params["test_fraction"])
            stats[f"images_{split}"] += 1
            shutil.copy2(img, out / "images" / split / f"{digest}{img.suffix.lower()}")
            (out / "labels" / split / f"{digest}.txt").write_text("\n".join(lines))

    (out / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(out.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": dict(enumerate(classes)),
            },
            sort_keys=False,
        )
    )
    write_json(ROOT / "metrics" / "data_stats.json", dict(stats))
    print(dict(stats))


if __name__ == "__main__":
    main()
