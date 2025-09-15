- Name :Mohd Fuzail
- Roll no : CH22B080
- Date :15-09-2025

  # Fraud Detection using GMM-based Synthetic Sampling  

## 📌 Introduction  
This project builds a fraud detection model for a financial institution using the **creditcard.csv** dataset. The dataset is highly imbalanced, with fraudulent transactions making up a very small fraction. A standard classifier trained on such data tends to achieve high accuracy by predicting all transactions as legitimate, but fails to capture fraud cases.  

To address this, we implemented:  
- **Clustering-Based Undersampling (CBU)** to reduce the size of the majority (legitimate) class while maintaining diversity.  
- **Gaussian Mixture Model (GMM)-based Synthetic Sampling** to generate realistic synthetic fraud cases and balance the dataset.  

---

## ⚙️ Workflow  

1. **Data Loading & Exploration**  
   - Load `creditcard.csv`  
   - Analyze class distribution and highlight imbalance  

2. **Baseline Model**  
   - Split into training/testing (test set kept imbalanced for realism)  
   - Train Logistic Regression on imbalanced training data  
   - Evaluate using **Precision, Recall, F1-score** (focus on minority class)  

3. **Clustering-Based Undersampling (CBU)**  
   - Apply KMeans/K-Medoids/Clusteroid undersampling on the majority class  
   - Reduce data size while preserving representative diversity  

4. **GMM-based Synthetic Oversampling**  
   - Fit a GMM on minority class (fraud)  
   - Choose optimal number of components via **AIC/BIC**  
   - Generate synthetic fraud samples to balance dataset  

5. **Balanced Model Training**  
   - Train Logistic Regression on GMM-balanced data (CBU + GMM versions)  
   - Evaluate on **original imbalanced test set**  

---

## 📊 Results  

- **Baseline Model**  
  - High accuracy (~99.9%) but poor recall for fraud (~0.63).  

- **GMM Oversampling**  
  - Significant recall improvement (~0.90+), more fraud detected.  
  - Precision decreases (more false positives).  

- **CBU + GMM**  
  - Balanced recall and diversity in data.  
  - Precision still low, but recall improvement makes it valuable for fraud detection.  

---

## ✅ Recommendation  
GMM-based synthetic sampling **improves fraud detection recall** by enabling the model to identify more fraudulent cases. Although precision drops (more false alarms), this trade-off is acceptable in fraud detection where missing fraud is costlier than investigating extra flagged transactions.  

**Final recommendation:** Use **CBU + GMM-based sampling** for training, and apply threshold tuning or ensemble methods to further balance precision and recall.  

---

## 📂 Project Structure  

              ├── creditcard.csv              # Dataset  
              ├── notebooks/  
              │   ├── baseline_model.ipynb     # Baseline Logistic Regression  
              │   ├── cbu_gmm_sampling.ipynb   # GMM + CBU balanced models  
              │   └── evaluation.ipynb         # Final evaluation & results  
              ├── results/  
              │   ├── class_distribution.png  
              │   ├── bic_aic_curve.png  
              │   ├── confusion_matrix.png  
              │   └── reports.txt  
              └── README.md  

