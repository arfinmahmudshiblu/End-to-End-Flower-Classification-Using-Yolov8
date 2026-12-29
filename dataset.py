"""Dataset extraction and YOLOv8 folder structuring."""

import random
import shutil
import zipfile
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(folder):
    """List image files directly inside a folder."""
    folder = Path(folder)
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]


def extract_dataset(config):
    # Kaggle: dataset may be attached as extracted folders under /kaggle/input
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for candidate in sorted(kaggle_input.rglob("Flowers_Classification_dataset")):
            if candidate.is_dir() and (candidate / "train").exists():
                print(f"Using attached Kaggle dataset: {candidate}")
                return candidate
    zip_path = Path(config["dataset"]["zip_path"])
    if not zip_path.exists():
        zip_path = Path("/content") / config["dataset"]["zip_path"]
    assert zip_path.exists(), f"Dataset zip not found at {zip_path.resolve()}"

    extract_dir = Path(config["dataset"]["extract_dir"])
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    top_items = [p for p in extract_dir.iterdir() if p.name != "__MACOSX"]
    data_root = top_items[0] if len(top_items) == 1 and top_items[0].is_dir() else extract_dir
    print(f"Extracted {zip_path.name}, dataset root: {data_root}")
    return data_root


def build_yolo_structure(config, data_root):
    """Build dataset_yolo_cls/train|val|test/<class>/ from split or unsplit data."""
    random.seed(config["training"]["seed"])
    yolo_dir = Path(config["dataset"]["yolo_data_dir"])
    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)
    yolo_dir.mkdir(parents=True, exist_ok=True)

    subdirs = {p.name.lower(): p for p in Path(data_root).iterdir()
               if p.is_dir() and p.name != "__MACOSX"}

    if "train" in subdirs and ("val" in subdirs or "valid" in subdirs):
        print("Pre-split dataset detected. Normalizing structure for YOLOv8...")
        split_map = {"train": subdirs["train"],
                     "val": subdirs.get("val") or subdirs.get("valid")}
        if "test" in subdirs:
            split_map["test"] = subdirs["test"]
        for split_name, src_dir in split_map.items():
            for class_dir in sorted(src_dir.iterdir()):
                if not class_dir.is_dir():
                    continue
                dst = yolo_dir / split_name / class_dir.name
                dst.mkdir(parents=True, exist_ok=True)
                for img in list_images(class_dir):
                    shutil.copy2(img, dst / img.name)
    else:
        print("Unsplit class folders detected. Creating 70/15/15 split...")
        train_ratio = config["dataset"]["train_ratio"]
        val_ratio = config["dataset"]["val_ratio"]
        for class_dir in sorted(p for p in Path(data_root).iterdir()
                                if p.is_dir() and p.name != "__MACOSX"):
            images = list_images(class_dir)
            random.shuffle(images)
            n_train = int(len(images) * train_ratio)
            n_val = int(len(images) * val_ratio)
            splits = {"train": images[:n_train],
                      "val": images[n_train:n_train + n_val],
                      "test": images[n_train + n_val:]}
            for split_name, imgs in splits.items():
                dst = yolo_dir / split_name / class_dir.name
                dst.mkdir(parents=True, exist_ok=True)
                for img in imgs:
                    shutil.copy2(img, dst / img.name)

    class_names = sorted(p.name for p in (yolo_dir / "train").iterdir() if p.is_dir())
    print(f"Classes ({len(class_names)}): {class_names}")
    for split in ["train", "val", "test"]:
        if (yolo_dir / split).exists():
            counts = {c: len(list_images(yolo_dir / split / c)) for c in class_names}
            print(split, counts)
    return yolo_dir, class_names


def prepare_dataset(config):
    data_root = extract_dataset(config)
    return build_yolo_structure(config, data_root)

if __name__ == "__main__":
    import yaml
    with open("config.yaml", encoding="utf-8") as f:
        prepare_dataset(yaml.safe_load(f))
