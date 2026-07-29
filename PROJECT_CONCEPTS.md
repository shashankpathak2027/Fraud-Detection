# Fraud Detection System - Technical Concepts

## 1. Synthetic Data Generation
**Challenge:** Real financial transaction data is highly sensitive and restricted.
**Solution:** We developed a synthetic data generator that simulates realistic transactional behavior for an environment of 1,000 users and 100 merchants. The dataset introduces a controlled, imbalanced fraud rate (~1-5%) to mimic real-world scenarios.

## 2. Fraud Pattern Injection
We deliberately injected specific anomalies to simulate coordinated fraud and account takeovers. These patterns are not random, but follow logical rules:
- **Velocity Spikes:** Rapid, successive transactions within a short time window.
- **Location Inconsistencies:** Transactions originating from a geographical location far from the user's primary or recent location.
- **Device Anomalies:** Transactions from entirely new, unseen devices, especially those involving unusually high amounts.
- **Shared Device Rings:** Multiple distinct user accounts transacting from the exact same device ID, indicating a potential coordinated fraud effort.

## 3. Advanced Feature Engineering
To enable the machine learning model to effectively separate legitimate transactions from fraud, we engineered several behavioral features:
- **Velocity Metrics:** `velocity_1h` (Count of transactions in the last hour).
- **Amount Ratios:** `amount_vs_avg` (Transaction amount ratio compared to user's historical average) and `amount_vs_merchant_avg` (Transaction amount ratio compared to the merchant's historical average).
- **Identity & Location Flags:** `device_change`, `location_change`, and `device_user_count` (to flag shared devices).
- **Temporal Features:** Cyclic encoding for hours (`hour_sin`, `hour_cos`), Day of Week, and explicit flagging of high-risk hours (`is_late_night`). 
- **Time Elapsed:** Log-transformed seconds since the user's last transaction (`time_diff_log`).

These features explicitly translate absolute data points into relative behavioral deviations, allowing the model to distinguish between normal spending and anomalous activity for specific users.

## 4. Model Development
We chose **XGBoost (Extreme Gradient Boosting)** as the classification model.

**Why XGBoost for this problem?**
For structured, tabular data (with clearly defined numerical and categorical columns), tree-based models like XGBoost vastly outperform Deep Learning approaches. Deep Learning is generally better suited for unstructured data (images, text, or long sequence embeddings). XGBoost is faster, highly resilient to outliers, naturally handles imbalanced datasets via the `scale_pos_weight` parameter, and provides robust explainability.

**Hyperparameter Tuning & Regularization:**
We utilized `RandomizedSearchCV` cross-validation to search for hyperparameters that prevent model overfitting:
- **Tree Complexity:** Restricted `max_depth` to 3 to prevent the model from memorizing synthetic noise.
- **Regularization:** Applied strict L1 (`reg_alpha=10`) and L2 (`reg_lambda=20`) penalties to enforce simpler, more generalized decision trees.

## 5. Evaluation & Trade-offs
Because fraud detection involves massive class imbalances, accuracy is a misleading metric. Instead, evaluation relies on interpreting the Precision-Recall trade-off.

**Threshold Selection & Metric Trade-offs:**
- **At the Default Threshold (0.5):** The model captures a high percentage of fraud (high Recall), but flags too many normal transactions as fraud (low Precision down to ~12%). In a real-world system, this high False Positive rate would anger customers by freezing legitimate transactions.
- **At an Optimized Strict Threshold (0.9):** We intentionally raised the decision threshold to only flag transactions the model is highly confident about. This strict threshold pushed our **Precision to ~70%**. While this sacrifices Recall (some fraud slips through), it minimizes customer friction, demonstrating a pragmatic real-world trade-off.

## 6. Explainability
Interpretability is provided naturally through decision tree feature importance. Instead of acting as a "black box" like many deep learning models, XGBoost allows us to explain exactly *why* a transaction was blocked. In production, this allows analysts to see exactly which derived features triggered the alarm (e.g., pointing out that an alert triggered because a new device appeared alongside an unusual velocity spike).
