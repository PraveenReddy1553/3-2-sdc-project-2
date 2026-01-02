from src.train import train_model
from src.evaluate import evaluate_model  # type: ignore

def test_pipeline():
    train_model()
    evaluate_model()
    print("✅ Pipeline tested successfully")

if __name__ == "__main__":
    test_pipeline()