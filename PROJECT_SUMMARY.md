# Project Summary: Fraud Detection Using Machine Learning

## Overview
This project involves analyzing a financial transactions dataset to detect fraudulent activities using machine learning techniques. The dataset contains 6,362,620 transactions with a fraud rate of approximately 0.13%.

## Steps Completed

1. **Data Exploration**
   - Loaded the dataset and examined basic statistics.
   - Visualized transaction type distribution and fraud rates by transaction type.
   - Examined transaction amount distribution (log scale).

2. **Data Preprocessing**
   - Removed identifier columns: `nameOrig`, `nameDest`, `isFlaggedFraud`.
   - Encoded the categorical feature `type` using Label Encoding.

3. **Model Training**
   - Split data into training (70%) and testing (30%) sets with random state 42.
   - Trained a Decision Tree Classifier with `max_depth=10` and `random_state=42`.

4. **Model Evaluation**
   - Achieved **99.97% accuracy** on the test set.
   - Classification Report:
     - Precision (fraud): 0.96
     - Recall (fraud): 0.75
     - F1-score (fraud): 0.85
   - Confusion Matrix:
     ```
     [[1906281,    70],
     [   597,   1838]]
     ```

## Issues Fixed
- Corrected a syntax error in the seaborn boxplot visualization (cell 15) where an extra space before a comma caused an `IndexError`. The fixed code now runs without errors.

## Files
- `AIML Dataset.csv`: Original dataset (6.3M rows, 11 columns).
- `analysis_model.ipynb`: Jupyter notebook with exploratory analysis and modeling (now fixed).
- `tmp.py`: Standalone Python script reproducing the modeling steps.
- `PROJECT_SUMMARY.md`: This summary.

## Next Steps (Optional)
- Experiment with other algorithms (Random Forest, XGBoost, Neural Networks).
- Address class imbalance using techniques like SMOTE, undersampling, or class weighting.
- Optimize hyperparameters via grid search or random search.
- Evaluate additional metrics such as precision-recall curve, AUC-ROC.
- Save the trained model for deployment.

## Conclusion
The baseline decision tree model already achieves very high accuracy (>99.9%) due to the extreme class imbalance. The model captures 75% of fraudulent transactions with a low false alarm rate (precision 96%). Further improvements could focus on increasing recall to catch more fraudulent cases while maintaining high precision.