# End-to-End-Flower-Classification

pip install -r requirements.txt

# Option 1: Train + Evaluate together
python train.py --eval

# Option 2: Step by step
python dataset.py
python train.py
python evaluate.py

# Single image prediction
python evaluate.py --image path/to/flower.jpg