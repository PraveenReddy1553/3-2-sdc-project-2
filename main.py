import sys
import os

# Ensure project root is in Python path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

print("✅ main.py started")

from src.train import train_model
from src.evaluate import evaluate_model

def main():
    print("✅ Training started")
    model, X_test, y_test = train_model()
    print("✅ Training completed")

    print("✅ Evaluation started")
    evaluate_model(model, X_test, y_test)
    print("✅ Evaluation completed")

if __name__ == "__main__":
    main()
