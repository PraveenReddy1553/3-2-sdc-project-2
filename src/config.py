import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "patients.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

TARGET_COLUMN = "Outcome"   # 0 = No Diabetes, 1 = Diabetes
TEST_SIZE = 0.2
RANDOM_STATE = 42