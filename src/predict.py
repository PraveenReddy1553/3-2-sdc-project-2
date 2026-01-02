import joblib
import numpy as np
from src.config import MODEL_PATH

def predict_diabetes(input_data):
    model, scaler = joblib.load(MODEL_PATH)
    input_data = np.array(input_data).reshape(1, -1)
    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)
    return "Diabetes" if prediction[0] == 1 else "No Diabetes"

if __name__ == "__main__":
    # Example input (change as per dataset columns)
    sample = [6, 148, 72, 35, 0, 33.6, 0.627, 50]
    print("Prediction:", predict_diabetes(sample))