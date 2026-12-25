# 🧠 Machine Learning Playground

A complete, interactive ML laboratory built with **Streamlit** for learning machine
learning through real visualizations and working models — no fake or static diagrams.
Every chart represents actual math and real model predictions.

## Features

* **16 interactive pages** covering the ML lifecycle end-to-end
* **Real visualizations**: decision boundaries, cost surfaces, confusion matrices,
  ROC/PR curves, residual plots, feature importance, training history, tree diagrams
* **From-scratch implementations**: manual linear regression (normal equations) and
  gradient descent (batch / stochastic / mini-batch) with step-by-step inspection
* **Scikit-learn pipelines** to prevent data leakage
* **PyTorch MLP** with configurable architecture, activations, optimizers, dropout,
  batch norm, and forward/backprop training
* **XGBoost** gradient boosting with regularization and train/val loss tracking
* **Ensembles**: Random Forest, Extra Trees, XGBoost with feature importance
* **Data preprocessing**: imputation, encoding, scaling, outlier handling, train/test
  split, SMOTE
* **Model comparison**: side-by-side metrics and decision-boundary grid on the same split
* **Model evaluation**: confusion matrix, ROC/PR, per-class report, residuals, actual vs
  predicted
* **Session state**: datasets, models, and configs persist across pages

## Tech stack

Python, Streamlit, NumPy, Pandas, Matplotlib, Seaborn, Plotly, Scikit-learn,
PyTorch, XGBoost, Graphviz, imbalanced-learn.

## Pages

1. **Dashboard** — algorithm category cards + learning progress grid
2. **Dataset Explorer** — built-in & CSV upload, overview, correlations, train/test split
3. **Linear Regression** — manual slope/intercept, train vs sklearn, residuals, 3D plane
4. **Gradient Descent Playground** — batch/SGD/mini-batch, cost surface, step inspector
5. **Logistic Regression** — penalty/solver/C/threshold, decision boundary, ROC/PR
6. **K-Nearest Neighbors** — K/metric/weights, K-neighbors highlight, K comparison
7. **Naive Bayes** — Gaussian/Multinomial/Bernoulli, priors, posterior explanation
8. **Support Vector Machine** — linear/RBF/poly/sigmoid, support vectors, C vs Gamma grid
9. **Decision Tree** — Gini/entropy, full Graphviz tree, depth experiment
10. **Random Forest** — bagging, feature importance, OOB, single-tree inspector
11. **Extra Trees** — randomized thresholds, RF vs Extra Trees comparison
12. **XGBoost** — boosting rounds, train/val loss, feature importance, regularization
13. **Multilayer Perceptron** — PyTorch architecture builder, training history, boundary
14. **Model Comparison** — same-split comparison, metrics table, boundary grid
15. **Data Preprocessing** — impute, encode, scale, outliers, split, SMOTE, before/after
16. **Model Evaluation** — metrics, confusion matrix, ROC/PR, residuals, actual vs predicted

## Installation

```bash
# Clone or open this folder
cd "D:/programming/ai visualization"

# Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate   # Windows
# or: source .venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

`requirements.txt` includes:

```
streamlit>=1.58.0
numpy
pandas
matplotlib
seaborn
plotly
scikit-learn
torch
xgboost
imbalanced-learn
graphviz
```

Graphviz (the system binary) is required for the interactive decision-tree diagrams.
On Windows it's installed at `C:\Program Files\Graphviz`; make sure its `bin`
directory is on your `PATH`.

## Running

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser. Use the sidebar to navigate between
pages. Dataset, trained models, and configs persist via Streamlit session state as you
move between pages.

## Educational approach

Each page follows a consistent structure:

1. **Choose dataset** (built-in or from Dataset Explorer)
2. **Select features** for 2D visualization
3. **Set hyperparameters** with sliders
4. **Train** the model
5. **View results** — metrics, decision boundary, confusion matrix, ROC/PR, etc.
6. **Run experiments** (depth, K, n_estimators, learning rate, etc.)
7. **Mathematical reference** — formulas and explanations of the underlying math

Every visualization is computed from real data and real model predictions so you can
see exactly how each algorithm behaves.

## Project structure

```
app.py                     # entry point, page registry, session state
requirements.txt           # Python dependencies
README.md                  # this file
pages/
  dashboard.py
  dataset_explorer.py
  linear_regression.py
  gradient_descent.py
  logistic_regression.py
  knn.py
  naive_bayes.py
  svm.py
  decision_tree.py
  random_forest.py
  extra_trees.py
  xgboost_page.py
  mlp.py
  model_comparison.py
  preprocessing.py
  evaluation.py
utils/
  datasets.py              # dataset loaders, splitting, scaling, encoding
  visualization.py         # shared Plotly helpers + PALETTE/TEMPLATE
  metrics.py               # classification/regression metrics helpers
```

## Notes

* Graphviz must be installed as a system binary for the interactive tree diagrams
  (Decision Tree, Random Forest, Extra Trees pages fall back to Matplotlib otherwise).
* PyTorch runs on CPU by default; CUDA is used automatically if available.
* All models train locally — no data is sent to any external service.
