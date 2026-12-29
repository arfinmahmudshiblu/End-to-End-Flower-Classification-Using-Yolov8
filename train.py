"""Training entry point: connects config, dataset, and YOLO model."""

from pathlib import Path

import yaml

from dataset import prepare_dataset
from model import get_device, load_model


def load_config(path="config.yaml"):
    """Load project settings from the YAML config file."""
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def find_best_weights(config):
    base = Path(config["training"]["project_dir"])
    run = config["training"]["run_name"]
    for candidate in [base / run / "weights" / "best.pt",
                      base / "runs/classify" / run / "weights" / "best.pt"]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("best.pt not found under " + str(base))


def main(run_eval=False):
    config = load_config()
    device = get_device()
    yolo_dir, class_names = prepare_dataset(config)

    model = load_model(config)
    model.train(
        data=str(yolo_dir),
        epochs=config["training"]["epochs"],
        imgsz=config["training"]["image_size"],
        batch=config["training"]["batch_size"],
        device=device,
        project=config["training"]["project_dir"],
        name=config["training"]["run_name"],
        exist_ok=True,
        seed=config["training"]["seed"],
        patience=config["training"]["patience"],
        verbose=True,
    )
    print("Best weights:", find_best_weights(config))
    if run_eval:
        import evaluate
        evaluate.main()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train YOLOv8 flower classifier")
    parser.add_argument("--eval", action="store_true", help="Run evaluation after training")
    main(run_eval=parser.parse_args().eval)
