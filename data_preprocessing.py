import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data():
    data = {
        "age": [22, 35, 58, 45, 30, 52, 41, 23, 60, 48],
        "monthly_charges": [20, 70, 100, 80, 60, 90, 75, 25, 110, 85],
        "tenure": [1, 24, 60, 36, 12, 48, 30, 2, 72, 40],
        "churn": [1, 0, 0, 0, 1, 0, 0, 1, 0, 0]
    }

    df = pd.DataFrame(data)

    X = df.drop("churn", axis=1)
    y = df["churn"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)
