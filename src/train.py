from sklearn.linear_model import LogisticRegression
from src.dataloader import load_data
from src.preprocess import preprocess_data

def train_model():
    print("📥 Loading data")
    data = load_data()

    print("🧹 Preprocessing data")
    X_train, X_test, y_train, y_test = preprocess_data(data)

    print("🤖 Training model")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    print("✅ Model trained")
    return model, X_test, y_test
