================================================================================
FITNESS CLASS ATTENDANCE PREDICTION
================================================================================
A machine learning classification project predicting fitness class attendance
using member behavioral data, featuring comprehensive model comparison and 
handling of severe class imbalance with SMOTE.
--------------------------------------------------------------------------------
PROJECT OVERVIEW
--------------------------------------------------------------------------------
This project implements end-to-end binary classification workflow including 
data cleaning, exploratory analysis, SMOTE balancing, model training across 
multiple algorithms, hyperparameter tuning, and production-ready model selection.

Dataset: 1,480 booking records, 6 features (member tenure, weight, booking
         timing, class details), binary target (attended vs. cancelled)

--------------------------------------------------------------------------------
KEY HIGHLIGHTS
--------------------------------------------------------------------------------
DATA CHARACTERISTICS
  • Severe class imbalance: 770 cancellations vs 710 attendances (52:48 ratio)
  • 6 predictive features: months_as_member, weight, days_before, day_of_week,
    time, category
  • Data quality issues: Inconsistent categorical values, mixed data types
  • Split: 70-30 stratified (1,036 train / 444 test)

BALANCING STRATEGY
  • SMOTE applied to training set only (1,036 → 1,444 samples)
  • Achieved perfect 50-50 balance for model training
  • Test set kept imbalanced to evaluate real-world performance

MODELS IMPLEMENTED
  • Logistic Regression (Default & Tuned)
  • Random Forest (Default & Tuned with GridSearchCV)
  • Gradient Boosting (Default & Tuned with GridSearchCV)

RESULTS
  • Best Model: Logistic Regression (Default) - 78.15% accuracy
  • Key Finding: Simpler linear model outperformed complex ensemble methods
  • Recall: 68.15% (catches 92 of 135 actual attendees)
  • Precision: 63.01% (146 predicted attendees, 92 correct)
  • AUC-ROC: 0.8107 (strong class separation)
--------------------------------------------------------------------------------
TECHNICAL APPROACH
--------------------------------------------------------------------------------
DATA PREPROCESSING
  • Missing value handling and data type conversion
  • Label encoding for categorical features (day_of_week, time, category)
  • StandardScaler normalization (mean=0, std=1)
  • SMOTE oversampling for training set only

MODEL EVALUATION
  • Stratified train-test split (70-30)
  • Confusion matrices for error analysis
  • Precision, Recall, F1-Score, AUC-ROC metrics
  • Learning curves to diagnose overfitting
  • GridSearchCV for hyperparameter optimization

HYPERPARAMETER TUNING
  Logistic Regression:
    • 54 combinations tested
    • Best: C=10, solver='lbfgs', max_iter=100
    • Result: 77.93% accuracy (DECREASED 0.23% - default was better)
  
  Random Forest:
    • 27 combinations tested
    • Best: n_estimators=200, max_depth=20, min_samples_split=2
    • Result: 71.17% accuracy (NO CHANGE)
    • Severe overfitting: CV=81.93%, Test=71.17% (10.76% gap)
  
  Gradient Boosting:
    • 162 combinations tested
    • Best: n_estimators=200, max_depth=7, learning_rate=0.1, subsample=0.8
    • Result: 73.42% accuracy (DECREASED 1.58% from default 75.00%)
    • Overfitting: CV=81.72%, Test=73.42% (8.30% gap)
--------------------------------------------------------------------------------
KEY FINDINGS
--------------------------------------------------------------------------------
MODEL PERFORMANCE COMPARISON
  1. Logistic Regression (Default): 78.15% accuracy, 68.15% recall - WINNER
  2. Gradient Boosting (Default): 75.00% accuracy, 65.93% recall
  3. Random Forest (Default): 71.17% accuracy, 54.07% recall

CRITICAL INSIGHTS
  • Default parameters were optimal - tuning decreased performance for all models
  • Ensemble methods severely overfit to SMOTE synthetic data
  • Random Forest achieved perfect 100% training accuracy (red flag)
  • Linear relationships dominate - months_as_member is primary predictor
  • Simpler models generalize better than complex ensembles

FEATURE IMPORTANCE
  Random Forest (Tuned):
    1. months_as_member: 46.01%
    2. weight: 28.71%
    3. category: 8.63%
    4. days_before: 8.19%
  
  Gradient Boosting (Default):
    1. months_as_member: 81.50% (extreme dominance - warning sign)
    2. weight: 8.08%
    3. category: 3.62%
    4. days_before: 3.55%

LEARNING CURVE DIAGNOSIS
  • Random Forest: Perfect 1.0 training score at all dataset sizes = memorization
  • Gradient Boosting: Training score 87.17%, CV 79.02% = better but still inferior
  • Logistic Regression: Best generalization to unseen data
--------------------------------------------------------------------------------
BUSINESS RECOMMENDATIONS
--------------------------------------------------------------------------------
PRODUCTION MODEL: Logistic Regression (Default Parameters)

Performance Metrics:
  • 78.15% overall accuracy (347/444 correct predictions)
  • 68.15% recall (identifies 92 of 135 actual attendees)
  • 63.01% precision (92 correct out of 146 predicted attendees)
  • Misses: 43 attendees (31.85% false negatives)
  • False alarms: 54 predictions (17.46% false positive rate)

Deployment Strategy:
  • Use SMOTE-balanced training pipeline
  • Apply StandardScaler for feature normalization
  • Monitor real-world performance (expect ~78% accuracy)
  • Adjust decision threshold based on cost-benefit analysis
  • Consider business impact: Missing an attendee vs. false alarm costs

Model Selection Justification:
  ✓ Highest accuracy (78.15%)
  ✓ Best recall (68.15% - catches most attendees)
  ✓ Best precision (63.01% - most reliable predictions)
  ✓ Best F1-score (65.48% - best balance)
  ✓ Best AUC-ROC (0.8107 - best class separation)
  ✓ Simplest model (interpretable, fast, production-ready)
  ✓ No overfitting concerns
  ✓ No hyperparameter tuning required
--------------------------------------------------------------------------------
KEY LEARNINGS
--------------------------------------------------------------------------------
  1. Data Quality First: Cleaned categorical inconsistencies before analysis
  2. SMOTE Double-Edged Sword: Balances classes but can cause ensemble overfitting
  3. Default Parameters Matter: Hyperparameter tuning doesn't guarantee improvement
  4. Complexity ≠ Performance: Linear model beat sophisticated ensembles
  5. Perfect Training Score = Warning: Random Forest's 100% training accuracy
     indicated memorization, not learning
  6. Learning Curves Diagnose Health: Large train-test gaps revealed overfitting
  7. Feature Engineering > Model Complexity: Better features beat complex models
  8. Cross-Validation vs Test: CV scores on SMOTE data don't predict real performance
  9. Evaluation Metric Hierarchy: For imbalanced data, recall and F1 more 
     informative than accuracy alone
 10. Production Readiness: Multiple evaluation perspectives (CV, test, learning
     curves, feature importance) inform final model selection
--------------------------------------------------------------------------------
TECHNOLOGIES USED
--------------------------------------------------------------------------------
Python • Scikit-learn • Pandas • NumPy • Matplotlib • Seaborn • imbalanced-learn
================================================================================
This project demonstrates practical ML engineering: proper train-test splitting,
SMOTE for class imbalance, comprehensive model comparison, learning curve 
analysis, and data-driven model selection prioritizing generalization over 
training performance.
================================================================================