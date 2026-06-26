# Fraud Detection using Machine Learning

## Project Overview

This project analyzes a financial transactions dataset to detect fraudulent activities using machine learning. It features a Decision Tree Classifier trained on over 6.3 million transactions, achieving an accuracy of **99.97%**. Additionally, an interactive **Streamlit web portal (FinSafe AI)** is provided to let users evaluate transactions in real-time, inspect performance metrics, and view dataset insights.

---

## The Dataset (AIML Dataset.csv)

This project uses the **AIML Dataset**, which is based on the **PaySim synthetic financial dataset** representing mobile money transactions. 

### Why the Dataset is Not on GitHub
The raw file `AIML Dataset.csv` contains **6,362,620 transactions** and is approximately **493 MB** in size. Because GitHub has a strict file size upload limit of **100 MB**, the dataset cannot be committed or pushed to a standard GitHub repository. 

To prevent accidental uploads:
- `*.csv` has been added to `.gitignore` to exclude the dataset.
- `*.pkl` (the trained model binary) is also ignored since it is a generated artifact.
- **You must manually obtain the `AIML Dataset.csv` and place it in the project root directory before running the model training script.**

### Dataset Schema & Features
The dataset contains 11 columns representing transactional attributes:
- **`step`**: Represents a unit of time in the real world. 1 step is 1 hour of simulation time. The simulation spans 744 steps (30 days).
- **`type`**: Type of transaction (`CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`).
- **`amount`**: The amount of the transaction in local currency.
- **`nameOrig`**: Customer ID who initiated the transaction.
- **`oldbalanceOrg`**: Customer's balance before the transaction.
- **`newbalanceOrig`**: Customer's balance after the transaction.
- **`nameDest`**: Recipient ID of the transaction.
- **`oldbalanceDest`**: Recipient's initial balance before the transaction.
- **`newbalanceDest`**: Recipient's balance after the transaction.
- **`isFraud`**: The target label. Identifies fraudulent transactions (`1` = Fraud, `0` = Legitimate). Fraud in this dataset is defined as agent behavior attempting to drain originator accounts.
- **`isFlaggedFraud`**: Flagged illegal transfer attempts (e.g., transfers exceeding $200,000 in a single transaction).

### Class Imbalance
The dataset contains **8,213** fraudulent transactions out of 6,362,620, representing an extreme class imbalance where only **0.13%** of transactions are fraudulent. In this dataset, fraud occurs **exclusively** within `TRANSFER` and `CASH_OUT` transaction types.

---

## Files in This Repository

- `app.py`: Streamlit-based web application (**FinSafe AI**) for interactive fraud detection.
- `train_model.py`: Script to load the dataset, train the Decision Tree Classifier, and save the model as `model.pkl`.
- `requirements.txt`: Python package dependencies.
- `analysis_model.ipynb`: Jupyter notebook containing exploratory data analysis (EDA) and model experimentation.
- `tmp.py`: Standalone Python script reproducing the EDA and modeling steps.
- `build_notebook.py`: Script to programmatically build/fix the Jupyter notebook.
- `fraud_fix.py`: Helper script to fix specific cell formatting issues in the notebook.
- `.gitignore`: Configured to ignore large CSV datasets and pickle files.
- `PROJECT_SUMMARY.md`: Summary of evaluation metrics and confusion matrix.
- `README.md`: This file.

---

## Process: Running the Project Step-by-Step

Follow these steps in order to install dependencies, train the classifier, and launch the web application:

### Step 1: Install Dependencies
First, ensure you have Python 3.x installed. Then, install the required packages using the `requirements.txt` file:
```bash
pip install -r requirements.txt
```
*Dependencies include: `pandas`, `numpy`, `scikit-learn`, `streamlit`, `matplotlib`, and `seaborn`.*

### Step 2: Set Up the Dataset
Ensure that `AIML Dataset.csv` is placed directly in the root directory of the project. If you are cloning this repository from GitHub, you will need to download the CSV separately (e.g., from Kaggle's PaySim dataset) and copy it into the directory since it is ignored by git.

### Step 3: Train the Model
Run the model training script to process the data, train the decision tree, and serialize the trained model:
```bash
python train_model.py
```
This script will:
1. Load the dataset (takes ~10–15 seconds).
2. Clean the data (drops identifiers like `nameOrig` and `nameDest`).
3. Encode categorical fields (e.g., encodes `type` using a Label Encoder).
4. Split the data (70% train, 30% test).
5. Train a `DecisionTreeClassifier` with `max_depth=10`.
6. Print model evaluation metrics (precision, recall, confusion matrix).
7. Save the model as **`model.pkl`** in the root directory.

### Step 4: Run the Streamlit Web Application
Once `model.pkl` has been successfully created, launch the interactive dashboard:
```bash
streamlit run app.py
```
This command starts a local web server. A browser window should open automatically at `http://localhost:8501`. 
Within the app, you can:
- Input custom transaction parameters (or select pre-configured scenario templates from the sidebar).
- View classification confidence (legitimate vs. fraud).
- Explore model evaluation confusion matrices and transaction distributions.

### Step 5: (Optional) Run the Notebook or Standalone Scripts
- **Run the Standalone EDA Script:**
  ```bash
  python tmp.py
  ```
- **Run the Jupyter Notebook:**
  ```bash
  jupyter notebook analysis_model.ipynb
  ```
- **Rebuild the Notebook:**
  ```bash
  python build_notebook.py
  ```

---

## Model Performance

The Decision Tree Classifier achieves high-quality results:
- **Accuracy**: 99.97%
- **Precision (Fraud)**: 96.3% (When the model predicts fraud, it is correct 96.3% of the time, leading to minimal false alarms for customers).
- **Recall (Fraud)**: 75.5% (The model successfully catches 75.5% of all fraudulent transactions).
- **F1-Score (Fraud)**: 84.6% (Harmonic mean of precision and recall).

### Confusion Matrix Breakdown
```
[[1906281,    70],   -> True Negatives: Correctly identified legitimate transactions (1,906,281)
 [   597,   1838]]   -> False Negatives: Fraud transactions missed by model (597)
                        -> False Positives: Legitimate transactions flagged as fraud (70)
                        -> True Positives: Correctly identified fraud transactions (1,838)
```