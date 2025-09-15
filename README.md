# DA5401 Assignment 4 — GMM-Based Sampling for Imbalanced Data


**Name:** Jaydeep Makwana

**Roll no:** DA25M013

## Overview
This project addresses the challenge of **class imbalance** in credit card fraud detection using the **Gaussian Mixture Model (GMM)** approach. The dataset is the same as Assignment 3, sourced from Kaggle ("Credit Card Fraud Detection").

Fraudulent transactions are extremely rare compared to legitimate ones (~0.17% of all records). This imbalance leads to poor fraud detection if trained directly. In this assignment, we apply GMM-based synthetic oversampling combined with clustering-based undersampling to improve minority class representation and compare it with a baseline.

## Objectives
- Explore and analyze the dataset with a focus on imbalance.  
- Train a **baseline Logistic Regression** on the imbalanced data.  
- Fit GMM models to minority data and select the number of components using **AIC/BIC**.  
- Generate synthetic minority samples by sampling from the GMM.  
- Apply **Clustering-Based Undersampling (CBU)** to the majority class to avoid over-representation.  
- Train classifiers (Logistic Regression, Random Forest) on the balanced dataset.  
- Evaluate on the **original imbalanced test set** using precision, recall, F1, ROC AUC, and Precision-Recall curves.  
- Provide detailed answers to assignment questions and a professional summary of findings.

## Methods
1. **Baseline Logistic Regression (imbalanced data)**  
   - Serves as a reference. High accuracy, but poor fraud recall.

2. **Gaussian Mixture Model (GMM)**  
   - Fits a probabilistic mixture of Gaussians to minority data.  
   - Number of components chosen using **BIC/AIC**.  
   - Synthetic samples drawn from the fitted distribution.

3. **Clustering-Based Undersampling (CBU)**  
   - Majority transactions clustered (KMeans).  
   - A proportional number of majority samples retained from each cluster to match minority count.

4. **GMM + CBU Balanced Training Data**  
   - Final dataset combines original minority, GMM-generated synthetic minority, and representative majority samples.  
   - Trained Logistic Regression and Random Forest for evaluation.

## Results (summary)
- **Baseline Logistic Regression**: High accuracy, but recall on fraud cases very low.  
- **GMM-balanced Logistic Regression**: Significant recall improvement, better detection of fraud cases, but precision dropped somewhat.  
- **GMM-balanced + CBU Logistic Regression**: low precision but high recall means we are predicting more false positive

## Conceptual Answers
- **SMOTE vs. GMM**: SMOTE interpolates between neighbors; GMM samples from a learned probability density. GMM better captures complex, multi-modal minority distributions.  
- **Clustering-based vs. GMM**: Clustering preserves structure but does not model density explicitly; GMM adds a probabilistic foundation with covariance modeling.  
- **Strengths of GMM**: Handles covariance and multiple clusters; generates realistic synthetic points.  
- **Weaknesses of GMM**: Assumes Gaussian shapes; needs enough minority data; can overfit with too many components.

## Recommendations
- Use **GMM-based oversampling + CBU** for training, paired with ensemble classifiers such as Random Forest.  
- Tune decision thresholds carefully to balance fraud detection vs. false alarms.  
- Apply cost-sensitive evaluation, since fraud detection cost asymmetry is critical.  
- Use **time-aware validation** because fraud patterns drift over time.  
- Continuously monitor deployed models and retrain with new data.

## Repository Structure
- `creditcard_gmm_a4_notebook.ipynb` — Main Jupyter Notebook with analysis, implementation, and results.  
- `README`.md` — This file.  

## How to Run
1. Download dataset from Kaggle: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).  
2. Place `creditcard.csv` in the project folder.  
3. Open `creditcard_gmm_a4_notebook.ipynb` in Jupyter Notebook or JupyterLab.  
4. Run all cells sequentially.  
   - Required packages: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn`.  
   - Python 3.8+ recommended.  

## Author
Prepared By Jaydeep Makwana as part of DA5401 Assignment 4.  
