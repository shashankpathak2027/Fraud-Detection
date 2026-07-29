# Fraud Detection System Assessment

## 1. Approach Overview
This project implements an end-to-end fraud detection system using synthetic data. The solution is designed to mimic a real-world payment processing environment where fraud is rare (imbalanced) and follows specific patterns.

### Key Components
1.  **Data Generation**: A Python script (`generate_dataset.py`) creates distinct User and Merchant profiles and injects fraud patterns.
2.  **Analysis & Modeling**: Two Jupyter notebooks:
    *   `1_Data_Analysis.ipynb`: Exploratory Data Analysis (EDA) and visualizations.
    *   `2_Model_Training.ipynb`: Feature engineering, XGBoost model training, and evaluation.
3.  **Application**: A `streamlit` dashboard (`app.py`) for real-time scoring and explainability.

---

## 2. Fraud Patterns Implemented
The synthetic engine injects the following detectable fraud patterns:

| Pattern | Description | Logic Implemented |
| :--- | :--- | :--- |
| **High Risk Merchant** | Transactions at 'high risk' merchants. | Higher fraud probability at specific categories. |
| **Late Night Activity** | Transactions between 1 AM - 4 AM. | Probabilistic boost to fraud during these hours. |
| **Location Mismatch** | User transacting in a different city. | Flagged if combined with high amounts. |
| **New Device** | User transacting from a new device ID. | Flagged if combined with high amounts. |
| **Fraud Ring** | Multiple users sharing the same device ID. | Explicit "bad" device IDs used across users. |
| **Velocity Bursts** | Rapid transactions in short window. | Bursts of 2-5 transactions inserted < 2 mins. |
| **Sudden High Value** | Amount significantly higher than user average. | Outlier spikes (3x normal amount). |

---

## 3. Feature Engineering
Key behavioral features are engineered on-the-fly (`app.py`) and within the training pipeline (`2_Model_Training.ipynb`) to provide the model with relative context:

-   **Velocity Metrics**: `velocity_1h` (Transactions in the last hour).
-   **Amount Ratios**: `amount_vs_avg` (Transaction vs user's historical average) and `amount_vs_merchant_avg` (Transaction vs merchant's average).
-   **Device & Location Flags**: `device_change`, `location_change`.
-   **Network Connections**: `device_user_count` (Detects if multiple unique users share the same device ID, indicating a fraud ring).
-   **Temporal Dynamics**: `is_late_night` (1 AM - 4 AM flag), `time_diff_log` (Seconds since last transaction), and cyclic time features (`hour_sin`, `hour_cos`, `day_of_week`).

---

## 4. Model Selection & Evaluation

### Rationale
**XGBoost** was selected because gradient-boosted trees excel at tabular datasets, effortlessly handle non-linear relationships, and natively support class imbalance via the `scale_pos_weight` parameter.

### Hyperparameter Tuning
We utilized Randomized Cross-Validation to optimize the model to prevent overfitting to the synthetic data:
-   Restricted `max_depth` (3) to enforce generalized learning.
-   Applied strict L1 (`reg_alpha=10`) and L2 (`reg_lambda=20`) regularization penalties. 

### Evaluation Metrics & Thresholds
Instead of relying on Accuracy, the model is evaluated on the **Precision-Recall Trade-off**:
-   **Default Threshold (0.5):** High Recall, but low Precision (~12% False Positive rate).
-   **Strict Threshold (0.9):** Optimized for production. Limits false user blocks by increasing Precision to **~70%**. 

For a complete breakdown of the mathematical intuition and business logic behind this system, please review **[`PROJECT_CONCEPTS.md`](PROJECT_CONCEPTS.md)**.

---

## 5. How to Run

### 1. Install Dependencies
```bash
pip install -r requirment.txt
```

### 2. Generate Data
Create the synthetic dataset (`synthetic_transactions.csv`):
```bash
python generate_dataset.py
```

### 3. Run Analysis & Training
Open the notebooks in Jupyter or VS Code and run cells sequentially:
1.  **`1_Data_Analysis.ipynb`**: View fraud distributions and patterns.
2.  **`2_Model_Training.ipynb`**: Train the model and save artifacts (`fraud_model.pkl`).

### 4. Run Dashboard
Launch the interactive web app:
```bash
streamlit run app.py
```
