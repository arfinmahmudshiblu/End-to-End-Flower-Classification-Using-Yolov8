import argparse
import random
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yaml


def load_config(config_path: str | Path = "config.yaml") -> Dict:
    """Load YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_images(folder: Path, extensions: set[str] | None = None) -> List[Path]:
    """Return sorted list of image files inside a directory."""
    exts = extensions or {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )


def get_class_names(yolo_data_dir: Path) -> List[str]:
    """Read sorted class names from the train directory."""
    train_dir = yolo_data_dir / "train"
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir.resolve()}")
    return sorted(p.name for p in train_dir.iterdir() if p.is_dir())


def _resolve_data_root(extract_dir: Path) -> Path:
    """Unwrap a single top-level directory inside the extracted archive if present."""
    top_items = [p for p in extract_dir.iterdir() if p.name != "__MACOSX"]
    if len(top_items) == 1 and top_items[0].is_dir():
        return top_items[0]
    return extract_dir


def prepare_dataset(cfg: Dict, force: bool = False) -> Tuple[Path, List[str]]:
    """
    Extract Flowers_Classification_dataset.zip and structure it for YOLOv8 classification:
      dataset_yolo_cls/{train,val,test}/<class_name>/<image>
    Automatically handles both pre-split archives and unsplit class-folder archives.
    """
    data_cfg = cfg["data"]
    zip_path = Path(data_cfg["zip_path"])
    extract_dir = Path(data_cfg["extract_dir"])
    yolo_data_dir = Path(data_cfg["yolo_data_dir"])
    exts = {e.lower() for e in data_cfg.get("image_extensions", [".jpg", ".jpeg", ".png"])}
    seed = int(data_cfg.get("seed", 42))

    if yolo_data_dir.exists() and (yolo_data_dir / "train").exists() and not force:
        class_names = get_class_names(yolo_data_dir)
        print(f"[dataset] Using existing prepared dataset at {yolo_data_dir} ({len(class_names)} classes).")
        return yolo_data_dir, class_names

    if not zip_path.exists():
        raise FileNotFoundError(f"Dataset zip not found: {zip_path.resolve()}")

    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    print(f"[dataset] Extracting {zip_path} -> {extract_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    data_root = _resolve_data_root(extract_dir)
    subdirs = {p.name.lower(): p for p in data_root.iterdir() if p.is_dir() and p.name != "__MACOSX"}

    if yolo_data_dir.exists():
        shutil.rmtree(yolo_data_dir)
    yolo_data_dir.mkdir(parents=True, exist_ok=True)

    # Case A: Archive already contains train and val/valid (and optionally test)
    if "train" in subdirs and ("val" in subdirs or "valid" in subdirs):
        print("[dataset] Pre-split dataset detected. Normalizing to train/val/test...")
        split_map = {
            "train": subdirs["train"],
            "val": subdirs.get("val") or subdirs.get("valid"),
        }
        if "test" in subdirs:
            split_map["test"] = subdirs["test"]

        for split_name, src_split_dir in split_map.items():
            for class_dir in sorted(src_split_dir.iterdir()):
                if not class_dir.is_dir():
                    continue
                dst_dir = yolo_data_dir / split_name / class_dir.name
                dst_dir.mkdir(parents=True, exist_ok=True)
                for img_path in list_images(class_dir, exts):
                    shutil.copy2(img_path, dst_dir / img_path.name)

    # Case B: Archive contains unsplit class folders directly under data_root
    else:
        train_ratio = float(data_cfg.get("train_ratio", 0.70))
        val_ratio = float(data_cfg.get("val_ratio", 0.15))
        rng = random.Random(seed)

        class_dirs = sorted(p for p in data_root.iterdir() if p.is_dir() and p.name != "__MACOSX")
        if not class_dirs:
            raise ValueError(f"No class subdirectories found in {data_root}")

        print(f"[dataset] Unsplit folders detected ({len(class_dirs)} classes). "
              f"Splitting {train_ratio:.0%}/{val_ratio:.0%}/{1 - train_ratio - val_ratio:.0%}...")

        for class_dir in class_dirs:
            images = list_images(class_dir, exts)
            rng.shuffle(images)
            n_total = len(images)
            n_train = int(n_total * train_ratio)
            n_val = int(n_total * val_ratio)

            splits = {
                "train": images[:n_train],
                "val": images[n_train:n_train + n_val],
                "test": images[n_train + n_val:],
            }
            for split_name, split_imgs in splits.items():
                dst_dir = yolo_data_dir / split_name / class_dir.name
                dst_dir.mkdir(parents=True, exist_ok=True)
                for img_path in split_imgs:
                    shutil.copy2(img_path, dst_dir / img_path.name)

    class_names = get_class_names(yolo_data_dir)
    _print_summary(yolo_data_dir, class_names, exts)
    return yolo_data_dir, class_names


def _print_summary(yolo_data_dir: Path, class_names: List[str], exts: set[str]) -> None:
    """Print class-wise image counts across available splits."""
    splits = [s for s in ("train", "val", "test") if (yolo_data_dir / s).exists()]
    rows = []
    for cls in class_names:
        row = {"Class": cls}
        total = 0
        for s in splits:
            cls_dir = yolo_data_dir / s / cls
            cnt = len(list_images(cls_dir, exts)) if cls_dir.exists() else 0
            row[s] = cnt
            total += cnt
        row["Total"] = total
        rows.append(row)

    df = pd.DataFrame(rows)
    print("\n[dataset] Summary:")
    print(df.to_string(index=False))
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare flower dataset for YOLOv8 classification.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--force", action="store_true", help="Re-extract and rebuild dataset")
    args = parser.parse_args()

    config = load_config(args.config)
    prepare_dataset(config, force=args.force)
