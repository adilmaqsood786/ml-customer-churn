from data_preprocessing import load_and_preprocess_data
from model import create_model
from sklearn.metrics import accuracy_score

def train():
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    model = create_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Model Accuracy: {accuracy:.2f}")

if __name__ == "__main__":
    train()
