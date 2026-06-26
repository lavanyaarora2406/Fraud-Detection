import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_and_save():
    # 1. Locate the dataset
    dataset_name = "AIML Dataset.csv"
    possible_paths = [
        dataset_name,
        os.path.join("..", dataset_name)
    ]
    
    dataset_path = None
    for path in possible_paths:
        if os.path.exists(path):
            dataset_path = path
            break
            
    if dataset_path is None:
        raise FileNotFoundError(
            f"Could not locate '{dataset_name}' in current directory or parent directory."
        )
        
    print(f"Dataset found at: {dataset_path}")
    print("Loading dataset (this may take a moment)...")
    df = pd.read_csv(dataset_path)
    print(f"Dataset loaded. Shape: {df.shape}")
    
    # 2. Preprocess data
    cols_to_drop = ['nameOrig', 'nameDest', 'isFlaggedFraud']
    df_model = df.drop(columns=[col for col in cols_to_drop if col in df.columns])
    
    # Encode categorical feature 'type'
    print("Encoding categorical feature 'type'...")
    encoder = LabelEncoder()
    if 'type' in df_model.columns:
        df_model['type'] = encoder.fit_transform(df_model['type'])
        print(f"Classes mapping: {dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))}")
        
    # Separate features and target
    X = df_model.drop('isFraud', axis=1)
    y = df_model['isFraud']
    
    # 3. Train-Test Split
    print("Splitting dataset into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # 4. Model Training
    print("Training DecisionTreeClassifier (max_depth=10)...")
    model = DecisionTreeClassifier(random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    print("Model training complete.")
    
    # 5. Model Evaluation
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc * 100:.4f}%")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y_test, y_pred))
    
    # 6. Save model to file
    model_filename = "model.pkl"
    print(f"Saving model to {model_filename}...")
    with open(model_filename, "wb") as f:
        pickle.dump(model, f)
    print("Model saved successfully!")

if __name__ == "__main__":
    train_and_save()
