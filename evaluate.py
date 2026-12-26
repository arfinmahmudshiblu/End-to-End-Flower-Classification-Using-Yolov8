import argparse
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from dataset import get_class_names, list_images, load_config
from model import export_model, get_best_weights_path, load_yolo_model, predict_image, resolve_device


def _plot_training_curves(results_csv: Path, output_dir: Path) -> None:
    """Plot loss and accuracy curves from YOLOv8 results.csv if available."""
    if not results_csv.exists():
        return

    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if "train/loss" in df.columns:
        axes[0].plot(df["epoch"], df["train/loss"], label="Train Loss", marker="o")
    if "val/loss" in df.columns:
        axes[0].plot(df["epoch"], df["val/loss"], label="Val Loss", marker="s")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if "metrics/accuracy_top1" in df.columns:
        axes[1].plot(df["epoch"], df["metrics/accuracy_top1"], label="Top-1 Accuracy", marker="o")
    if "metrics/accuracy_top5" in df.columns:
        axes[1].plot(df["epoch"], df["metrics/accuracy_top5"], label="Top-5 Accuracy", marker="s")
    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = output_dir / "training_curves.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[evaluate] Saved training curves to {out_path}")


def run_evaluation(
    config_path: str = "config.yaml",
    weights_path: Optional[str] = None,
    do_export: Optional[bool] = None,
) -> None:
    cfg = load_config(config_path)
    yolo_data_dir = Path(cfg["data"]["yolo_data_dir"])
    exts = {e.lower() for e in cfg["data"].get("image_extensions", [".jpg", ".jpeg", ".png"])}
    imgsz = int(cfg["model"]["imgsz"])
    device = resolve_device(cfg["model"].get("device", "auto"))

    eval_cfg = cfg["evaluate"]
    output_dir = Path(eval_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    weights = Path(weights_path) if weights_path else get_best_weights_path(cfg)
    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found at {weights.resolve()}. Run train.py first.")

    split_cfg = str(eval_cfg.get("split", "auto")).lower()
    if split_cfg == "auto":
        eval_split = "test" if (yolo_data_dir / "test").exists() else "val"
    else:
        eval_split = split_cfg

    model = load_yolo_model(weights)
    print(f"[evaluate] Validating {weights} on '{eval_split}' split...")
    val_metrics = model.val(data=str(yolo_data_dir), split=eval_split, imgsz=imgsz, device=device)
    print(f"[evaluate] Top-1 Accuracy: {val_metrics.top1:.4f} | Top-5 Accuracy: {val_metrics.top5:.4f}")

    # Per-class classification report and confusion matrix
    class_names = get_class_names(yolo_data_dir)
    eval_dir = yolo_data_dir / eval_split
    y_true, y_pred = [], []

    for cls_name in class_names:
        cls_folder = eval_dir / cls_name
        if not cls_folder.exists():
            continue
        imgs = list_images(cls_folder, exts)
        if not imgs:
            continue
        preds = model.predict(source=[str(p) for p in imgs], imgsz=imgsz, device=device, verbose=False)
        for r in preds:
            y_true.append(cls_name)
            y_pred.append(r.names[r.probs.top1])

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("\n[evaluate] Classification Report:\n", report)
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix ({eval_split} split)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[evaluate] Saved confusion matrix to {cm_path}")

    results_csv = Path(cfg["train"]["project"]) / cfg["train"]["name"] / "results.csv"
    _plot_training_curves(results_csv, output_dir)

    should_export = do_export if do_export is not None else bool(eval_cfg.get("export_onnx", False))
    if should_export:
        onnx_path = export_model(weights, fmt="onnx", imgsz=imgsz)
        print(f"[evaluate] Exported ONNX model to {onnx_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate or run inference with YOLOv8 Flower Classifier.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--weights", default=None, help="Optional path to .pt weights")
    parser.add_argument("--export", action="store_true", help="Export model to ONNX")
    parser.add_argument("--image", default=None, help="Run single-image prediction instead of full evaluation")
    args = parser.parse_args()

    if args.image:
        cfg = load_config(args.config)
        weights = Path(args.weights) if args.weights else get_best_weights_path(cfg)
        preds = predict_image(
            image_path=args.image,
            weights=weights,
            imgsz=int(cfg["model"]["imgsz"]),
            device=cfg["model"].get("device", "auto"),
        )
        print("Predictions (class, confidence %):", preds)
    else:
        run_evaluation(config_path=args.config, weights_path=args.weights, do_export=True if args.export else None)
