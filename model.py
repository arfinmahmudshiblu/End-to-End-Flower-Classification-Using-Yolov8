from pathlib import Path
from typing import Dict, List, Tuple

import torch
from ultralytics import YOLO


def resolve_device(device_cfg: str | int = "auto") -> str | int:
    """Resolve 'auto' to GPU index 0 if CUDA is available, else 'cpu'."""
    if str(device_cfg).lower() == "auto":
        return 0 if torch.cuda.is_available() else "cpu"
    return device_cfg


def load_yolo_model(weights: str | Path) -> YOLO:
    """Load a YOLOv8 classification model from pretrained or fine-tuned weights."""
    return YOLO(str(weights))


def get_best_weights_path(cfg: Dict) -> Path:
    """Return the expected path to best.pt from training config, with fallback search."""
    train_cfg = cfg["train"]
    run_name = train_cfg["name"]
    expected = Path(train_cfg["project"]) / run_name / "weights" / "best.pt"
    if expected.exists():
        return expected

    # Fallback: Ultralytics may nest runs_dir when relative paths are used
    matches = sorted(
        Path(".").rglob(f"{run_name}*/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if matches:
        return matches[0]
    return expected


def predict_image(
    image_path: str | Path,
    weights: str | Path,
    imgsz: int = 224,
    device: str | int = "auto",
    top_k: int = 3,
) -> List[Tuple[str, float]]:
    """Run top-k flower classification on a single image."""
    model = load_yolo_model(weights)
    resolved_device = resolve_device(device)
    results = model.predict(source=str(image_path), imgsz=imgsz, device=resolved_device, verbose=False)
    r = results[0]

    k = min(top_k, len(r.names))
    top_indices = r.probs.top5[:k]
    top_confs = r.probs.top5conf[:k].tolist()
    return [(r.names[idx], round(conf * 100, 2)) for idx, conf in zip(top_indices, top_confs)]


def export_model(weights: str | Path, fmt: str = "onnx", imgsz: int = 224) -> Path:
    """Export trained YOLOv8 classification weights to the target format (e.g., onnx)."""
    model = load_yolo_model(weights)
    exported = model.export(format=fmt, imgsz=imgsz)
    return Path(exported)
