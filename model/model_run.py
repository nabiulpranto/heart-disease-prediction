import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

def train_and_save_model():
    # 1. Load Data
    try:
        # Assumes heart.csv is in the root directory
        df = pd.read_csv('heart.csv') 
    except FileNotFoundError:
        print("Error: 'heart.csv' not found. Ensure it's in the project root.")
        return

    # 2. Prepare Data
    # The 'target' column is the prediction goal
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Ensure feature list matches the Pydantic schema
    FEATURE_LIST = list(X.columns)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Train Classifier (Logistic Regression)
    model = LogisticRegression(solver='liblinear', random_state=42)
    model.fit(X_train, y_train)

    # Optional: Evaluation check
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model trained. Accuracy on test set: {accuracy:.4f}")

    # 4. Save Model
    model_dir = 'model'
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    model_path = os.path.join(model_dir, 'heart_model.joblib')
    joblib.dump(model, model_path)
    print(f"Model saved successfully to: {model_path}")

if __name__ == "__main__":
    train_and_save_model()