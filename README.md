# AI-Powered Customer Intelligence & Churn Retention System

An enterprise-grade, end-to-end Machine Learning, Prescriptive Analytics, and Customer Intelligence platform built from scratch on the **Telco Customer Churn** dataset (7,043 customer accounts).

This platform bridges classical machine learning, statistical hypothesis testing, deep exploratory data analysis, unsupervised clustering, linear algebra theory, genetic optimization, and reinforcement learning into an interactive executive decision-support system.

---

## 🌟 Real-World Business Problem

An online service provider / telecom operator seeks to:
1. **Predict which customers are at risk of leaving (churn)** before they cancel.
2. **Understand distinct customer archetypes (behavioral personas)** without relying on labels.
3. **Quantify customer lifetime value (CLV)** and future lifetime spend using regularized regression.
4. **Prescribe optimal retention interventions** (discounts, contract lock-ins, tech support) that maximize net saved revenue.
5. **Evaluate algorithmic confidence and trade-offs** using business cost-benefit matrices rather than arbitrary thresholds.

---

## 🏗️ Architecture & Module Breakdown

```
customer-intelligence-system/
├── app.py                      # Interactive Streamlit Decision Support Dashboard
├── run_pipeline.py             # Unified Pipeline Orchestrator (Data -> Models -> Artifacts)
├── requirements.txt            # Production dependencies
├── data/
│   ├── raw/                    # Raw Telco Customer Churn dataset (7,043 rows)
│   └── processed/              # Stratified train/test splits & metadata
├── models/                     # Serialized preprocessors, trained models & artifacts
├── src/
│   ├── __init__.py
│   ├── config.py               # Paths, constants, feature definitions
│   ├── data_loader.py          # Auto-downloader with authentic synthetic fallback
│   ├── preprocessing.py        # Imputation, feature engineering, encoding, scaling
│   ├── eda.py                  # Univariate, bivariate, Chi-Square & T-Test stats
│   ├── classification.py       # Model zoo (10 algorithms + Soft Voting Ensemble)
│   ├── regression.py           # Numeric spend prediction (Linear, Poly, Ridge, Lasso)
│   ├── clustering_pca.py       # K-Means, Agglomerative, DBSCAN, 3D PCA & Personas
│   ├── evaluation.py           # ROC, PR, Confusion Matrix, Cost-Benefit Optimizer
│   ├── explainability.py       # Local feature attribution & AI Prescriptive Playbook
│   ├── math_explainers.py      # Entropy/IG calculator, PCA eigen-proof, Curse of Dim
│   ├── reinforcement_learning.py # Q-Learning MDP customer retention simulator
│   └── genetic_algorithm.py    # Evolutionary hyperparameter optimizer
└── tests/
    └── test_all_modules.py     # Comprehensive automated test suite
```

---

## 🔬 Core Modules Covered

### 1. Data Ingestion & Preprocessing (`src/data_loader.py`, `src/preprocessing.py`)
- Automatic mirror downloads with authentic synthetic benchmark generator fallback.
- Handling whitespace/missing values in `TotalCharges` (imputed via $tenure \times MonthlyCharges$).
- Feature Engineering:
  - `TotalServices`: Active subscription count across 8 service categories.
  - `StreamingBundle`: Entertainment engagement score.
  - `SecurityTechSupport`: Protective friction index.
  - `MonthlyToTotalRatio`: Rate of spend accumulation.
  - `HighRiskPersonaFlag`: Interaction between Month-to-Month contract, Fiber Optic, and zero Tech Support.
- Scaling & Encoding: `StandardScaler`, `MinMaxScaler`, `RobustScaler`, and drop-first One-Hot dummy encoding.

### 2. Exploratory Data Analysis & Hypothesis Testing (`src/eda.py`)
- **Univariate**: Kurtosis, skewness, median, IQR outlier detection.
- **Bivariate**: Contract type, tenure cohorts, payment method churn breakdown.
- **Hypothesis Testing**:
  - **Chi-Square Test of Independence ($\chi^2$)** + **Cramér's V** for all 13 categorical features against Churn.
  - **Two-Sample Welch's T-Test** for numerical features against Churn.
- **Multivariate**: Pearson correlation matrix and heatmaps.

### 3. Classification Model Zoo (`src/classification.py`, `src/evaluation.py`)
Trains, benchmarks, and saves **10 distinct algorithms** evaluated via 5-fold Stratified Cross-Validation:
1. Logistic Regression ($L_2$ regularized)
2. Decision Tree Classifier (pruned depth)
3. Random Forest Classifier (150 trees, sub-feature sampling)
4. K-Nearest Neighbors (distance-weighted)
5. Support Vector Machine (RBF kernel)
6. Naive Bayes (GaussianNB)
7. AdaBoost Classifier (stump boosting)
8. Gradient Boosting Classifier (shrinkage rate 0.08)
9. Multi-Layer Perceptron Neural Network (MLP: 64 $\times$ 32 hidden layers, Adam, early stopping)
10. Soft Voting Ensemble (blending top 3 champion models)

### 4. Unsupervised Learning & PCA (`src/clustering_pca.py`)
- **K-Means Clustering**: Inertia Elbow Curve and Silhouette score analysis ($k=2 \dots 7$).
- **Agglomerative Hierarchical Clustering**: Ward linkage dendrogram segmentation.
- **DBSCAN**: Density-based outlier detection.
- **Principal Component Analysis (PCA)**:
  - 2D & 3D coordinate projections.
  - Scree plot of individual and cumulative explained variance.
  - Component loadings (identifying dominant driving variables for PC1 and PC2).
- **Customer Personas**:
  - *Budget Minimalists*: Low spend, phone-only, minimal churn.
  - *High-Risk Digital Streamers*: High spend, fiber optic, month-to-month, 42%+ churn.
  - *Long-Term Loyal Anchors*: 4+ year tenure, 2-year contract, near-zero churn.
  - *Premium Enterprise Bundle*: High spend, multi-line, complete security add-ons.

### 5. Numeric Spend Regression Lab (`src/regression.py`)
- Predicts numeric lifetime spend (`TotalCharges` / CLV).
- Evaluates:
  - Simple Linear Regression ($tenure \to TotalCharges$)
  - Multiple Linear Regression
  - Polynomial Regression (Degree 2)
  - Ridge Regression ($L_2$ penalty $\alpha$)
  - Lasso Regression ($L_1$ penalty $\alpha$ with automatic feature selection)
- Regularization path visualizer demonstrating coefficient shrinkage.

### 6. Mathematical Foundations & Theoretical Explorations (`src/math_explainers.py`)
- **Shannon Entropy & Information Gain**:
  $$H(S) = -\sum_{i=1}^{c} p_i \log_2(p_i)$$
  $$IG(S, A) = H(S) - \sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|} H(S_v)$$
  Calculates live Information Gain across all candidate root attributes.
- **PCA Algebraic Proof from Scratch**:
  $$\Sigma = \frac{1}{n-1} X^T X \quad\text{and}\quad \Sigma \mathbf{v}_i = \lambda_i \mathbf{v}_i$$
  Calculates sample covariance matrix, eigenvalues, eigenvectors, and programmatically verifies identity $|\Sigma v_1 - \lambda_1 v_1| < 10^{-10}$.
- **Curse of Dimensionality Experiment**:
  Appends up to 80 noisy dimensions to show the distance contrast collapse:
  $$\lim_{d \to \infty} \frac{d_{max} - d_{min}}{d_{min}} \to 0$$
  and plots the corresponding KNN accuracy degradation.

### 7. Reinforcement Learning Retention Simulator (`src/reinforcement_learning.py`)
- Markov Decision Process (MDP) with 12 discrete states $(ChurnRisk \times ValueTier \times ContractType)$.
- 5 Actions: No Offer, 15% Monthly Discount, Free Streaming, Annual Contract Incentive, VIP Tech Support.
- Q-Learning update rule:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
- Trains over 3,500 episodes and generates a learned policy matrix.

### 8. Genetic Algorithm Hyperparameter Optimizer (`src/genetic_algorithm.py`)
- Evolutionary search optimizing Random Forest chromosomes (`n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`).
- Uses tournament selection, uniform crossover, random mutation, and elitism across successive generations.

### 9. Interactive Streamlit Dashboard (`app.py`)
A modern, tabbed web application with Plotly visualizations:
- **Tab 1**: Executive KPIs & ARR Revenue Exposure.
- **Tab 2**: Exploratory Data Analysis & Statistical Lab.
- **Tab 3**: Model Zoo Arena & Cost-Benefit Threshold Tuning.
- **Tab 4**: Live Customer Churn Predictor & Prescriptive AI Playbook.
- **Tab 5**: Customer Segmentation & 3D PCA Visualizer.
- **Tab 6**: Numeric Regression Lab & Regularization Paths.
- **Tab 7**: Advanced Math, RL & Genetic Algorithm Lab.

---

## 🚀 Quickstart Guide

### 1. Requirements
Ensure Python 3.10+ is installed:
```powershell
pip install -r requirements.txt
```

### 2. Run the Full ML Pipeline
To train all models, precompute metrics, PCA, and artifacts:
```powershell
python run_pipeline.py
```

### 3. Run Automated Tests
Verify all components, mathematics, and agents:
```powershell
python -m unittest tests/test_all_modules.py
```

### 4. Launch the Interactive Dashboard
Launch the Streamlit web platform:
```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`.
