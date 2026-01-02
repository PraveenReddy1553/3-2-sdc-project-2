import pandas as pd
from src.config import DATA_PATH

def load_data():
    print("📂 Reading CSV file")
    data = pd.read_csv(DATA_PATH)
    print("📊 Dataset shape:", data.shape)
    return data
