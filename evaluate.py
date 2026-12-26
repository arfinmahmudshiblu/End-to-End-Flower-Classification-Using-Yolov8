"""Evaluation: test metrics, classification report, confusion matrix, ONNX export."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from sklearn.metrics import classification_report, confusion_matrix

from dataset import list_images
from model import get_device, load_best_model
from train import find_best_weights, load_config


def main():
    config = load_config()
    device = get_device()
    yolo_dir = Path(config["dataset"]["yolo_data_dir"])
    class_names = sorted(p.name for p in (yolo_dir / "train").iterdir() if p.is_dir())
    img_size = config["training"]["image_size"]

    best_weights = find_best_weights(config)
    model = load_best_model(best_weights)

    eval_split = "test" if (yolo_dir / "test").exists() else "val"
    print(f"Evaluating {best_weights} on '{eval_split}' split...")
    metrics = model.val(data=str(yolo_dir), split=eval_split,
                        imgsz=img_size, device=device)
    print(f"Top-1 Accuracy: {metrics.top1:.4f} | Top-5 Accuracy: {metrics.top5:.4f}")

    y_true, y_pred = [], []
    for cls_name in class_names:
        imgs = list_images(yolo_dir / eval_split / cls_name)
        preds = model.predict(source=[str(p) for p in imgs], imgsz=img_size,
                              device=device, verbose=False)
        for result in preds:
            y_true.append(cls_name)
            y_pred.append(result.names[result.probs.top1])

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix ({eval_split} split)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("Saved confusion_matrix.png")

    if config["output"]["onnx_export"]:
        onnx_path = model.export(format="onnx", imgsz=img_size)
        print("Exported ONNX model to:", onnx_path)


def predict_single_image(image_path):
    """Predict the flower class for one image and print top predictions."""
    config = load_config()
    device = get_device()
    model = load_best_model(find_best_weights(config))
    results = model.predict(source=str(image_path),
                            imgsz=config["training"]["image_size"],
                            device=device, verbose=False)
    result = results[0]
    predictions = [(result.names[i], round(float(c) * 100, 2))
                   for i, c in zip(result.probs.top5, result.probs.top5conf)]
    print("Top predictions:", predictions)
    return predictions


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 flower classifier")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a single flower image to predict")
    args = parser.parse_args()
    if args.image:
        predict_single_image(args.image)
    else:
        main()
