# Machine Learning Playground

An interactive ML playground built with **Streamlit** for learning machine
learning through real visualizations and working models. Every chart is computed
from actual data, math and model predictions.

## Features

* **23 interactive pages** covering the ML lifecycle end-to-end, including a 6-page
  Ensemble Learning module
* **Real visualizations**: decision boundaries, cost surfaces, confusion matrices,
  ROC/PR curves, residual plots, feature importance, training history, tree diagrams
* **From-scratch implementations**: manual linear regression (normal equations) and
  gradient descent (batch / stochastic / mini-batch) with step-by-step inspection
* **Scikit-learn pipelines** to prevent data leakage
* **PyTorch MLP** with configurable architecture, activations, optimizers, dropout,
  batch norm, and forward/backprop training
* **XGBoost** gradient boosting with regularization and train/val loss tracking
* **Ensemble Learning module** (classification and regression):
  * **Voting & Averaging** - hard voting / majority vote, max voting, soft voting,
    weighted voting, averaging (voting regressor), weighted averaging, with per-row
    vote/probability breakdowns
  * **Bagging & Forests** - Bagging, Pasting, Random Subspaces, Random Patches,
    Random Forest, Extra Trees with OOB diagnostics, bootstrap membership heatmaps,
    member comparison and diversity analysis
  * **Boosting** - AdaBoost, Gradient Boosting, Stochastic Gradient Boosting,
    Histogram-Based Gradient Boosting, XGBoost, LightGBM, CatBoost with staged
    train/test progression, pseudo-residuals, AdaBoost reweighting and staged regions
  * **Stacking & Blending Lab** - Stacking, Blending, Multi-level Stacking and Super
    Learner with base/meta learner choice, CV folds, passthrough, a step-by-step
    visualization (original data → folds/holdout → base models → OOF/holdout
    predictions → meta-features → meta-model → final predictions) and an automated
    leakage audit
  * **Advanced Ensembles** - Random Forest with feature subsampling, Rotation Forest,
    Balanced Random Forest, EasyEnsemble, RUSBoost, Snapshot Ensemble and Deep
    Ensemble with mechanism-specific uncertainty/rotation/imbalance views
  * **Ensemble Comparison** - train any selection of ensembles and standalone single
    model baselines on one shared split; sortable leaderboard, ensemble-gain analysis,
    timing/complexity, confusion matrices/reports, ROC/PR curves, residuals/actual-vs-
    predicted and button-gated learning curves
* **Optional libraries handled explicitly**: LightGBM and CatBoost show an install
  command when absent and are never silently substituted; imbalanced-learn powers
  Balanced RF / EasyEnsemble / RUSBoost when present, otherwise clearly labelled
  educational fallbacks are used. Custom educational implementations (Rotation
  Forest, Snapshot Ensemble, Deep Ensemble, stacking/blending, fallbacks) are labelled
  in the UI.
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

1. **Dashboard** - algorithm category cards + learning progress grid
2. **Dataset Explorer** - built-in & CSV upload, overview, correlations, train/test split
3. **Data Space Explorer** - explore dataset structure and feature/target spaces
4. **Linear Regression** - manual slope/intercept, train vs sklearn, residuals, 3D plane
5. **Gradient Descent Playground** - batch/SGD/mini-batch, cost surface, step inspector
6. **Logistic Regression** - penalty/solver/C/threshold, decision boundary, ROC/PR
7. **K-Nearest Neighbors** - K/metric/weights, K-neighbors highlight, K comparison
8. **Naive Bayes** - Gaussian/Multinomial/Bernoulli, priors, posterior explanation
9. **Support Vector Machine** - linear/RBF/poly/sigmoid, support vectors, C vs Gamma grid
10. **Decision Tree** - Gini/entropy, full Graphviz tree, depth experiment
11. **Random Forest** - bagging, feature importance, OOB, single-tree inspector
12. **Extra Trees** - randomized thresholds, RF vs Extra Trees comparison
13. **XGBoost** - boosting rounds, train/val loss, feature importance, regularization
14. **Multilayer Perceptron** - PyTorch architecture builder, training history, boundary
15. **Model Comparison** - same-split comparison, metrics table, boundary grid
16. **Data Preprocessing** - impute, encode, scale, outliers, split, SMOTE, before/after
17. **Model Evaluation** - metrics, confusion matrix, ROC/PR, residuals, actual vs predicted
18. **Voting & Averaging** - hard/max/soft/weighted voting, averaging, weighted averaging
19. **Bagging & Forests** - Bagging, Pasting, Random Subspaces, Random Patches, Random Forest, Extra Trees
20. **Boosting Ensembles** - AdaBoost, Gradient Boosting, Stochastic GB, Histogram GB, XGBoost, LightGBM, CatBoost
21. **Stacking & Blending Lab** - step-by-step stacking, blending, multi-level stacking, Super Learner, leakage audit
22. **Advanced Ensembles** - feature-subsampled RF, Rotation Forest, Balanced RF, EasyEnsemble, RUSBoost, Snapshot/Deep Ensembles
23. **Ensemble Comparison** - shared-split leaderboard, gain over base/single models, timing, diagnostics, learning curves

> Exact sidebar registration is defined in `app.py` (`NAV_GROUPS`), where the six
> Ensemble Learning pages (18-23) appear together under the **Ensemble Learning**
> group and the 17 pre-existing pages remain registered unchanged.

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
5. **View results** - metrics, decision boundary, confusion matrix, ROC/PR, etc.
6. **Run experiments** (depth, K, n_estimators, learning rate, etc.)
7. **Mathematical reference** - formulas and explanations of the underlying math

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
  ensemble_basics.py       # Voting & Averaging
  ensemble_bagging.py      # Bagging & Forests
  ensemble_boosting.py     # Boosting Ensembles
  stacking_blending.py     # Stacking & Blending Lab
  ensemble_advanced.py     # Advanced Ensembles
  ensemble_comparison.py   # Ensemble Comparison
utils/
  datasets.py              # dataset loaders, splitting, scaling, encoding
  visualization.py         # shared Plotly helpers + PALETTE/TEMPLATE
  metrics.py               # classification/regression metrics helpers
  ensemble/
    algorithms.py          # technique registry (30 variants), defaults, estimator factory
    custom.py              # stacking/blending, Rotation Forest, fallbacks, neural ensembles
    analysis.py            # training, member/mechanism analysis, learning curves, baselines
    explanations.py        # per-technique mathematical references, glossary, comparisons
    plots.py               # pure data -> Plotly figure builders
    views.py               # shared tabs/panels and training feedback
    lab_views.py           # step-by-step stacking/blending lab, leakage audit, advanced panels
```

### Optional ensemble libraries

`xgboost` and `imbalanced-learn` are in `requirements.txt`. Two boosting libraries
are optional and are detected at runtime:

```bash
pip install lightgbm     # enables the LightGBM technique
pip install catboost     # enables the CatBoost technique
```

If LightGBM or CatBoost is not installed, selecting it shows an explicit message
with the install command and no substitute model is trained. If
`imbalanced-learn` is unavailable, Balanced Random Forest, EasyEnsemble and
RUSBoost fall back to clearly labelled educational implementations (never silently
presented as the library versions). Rotation Forest, Snapshot Ensemble and Deep
Ensemble are always educational implementations built from scikit-learn
components and are labelled as such in the UI.

### Ensemble Learning usage

1. Pick a dataset in any ensemble page's dataset bar (or use the shared dataset
   from Dataset Explorer / upload / synthetic data); the shared train/test split,
   stratification and scaling are reused everywhere.
2. On **Voting & Averaging**, **Bagging & Forests**, **Boosting Ensembles**,
   **Stacking & Blending Lab** or **Advanced Ensembles**, choose a technique,
   adjust its relevant hyperparameters and click **Train**.
3. Explore the results tabs: shared metrics and 2D/3D Studio plus mechanism tabs
   (vote breakdown, bootstrap membership, staged boosting rounds, step-by-step
   stacking lab and leakage audit, PCA rotations, imbalance views, snapshot
   schedule, deep-ensemble uncertainty) and standard diagnostics.
4. Use **Ensemble Comparison** to train any selection of ensembles and standalone
   single-model baselines on one shared split and compare metrics, timing,
   complexity, gain over individual base learners and single baselines, confusion
   matrices/reports, ROC/PR curves, residuals and learning curves.

All metrics and charts in the module are computed from the fitted models on the
active shared split; nothing is hardcoded or mocked.

## Notes

* Graphviz must be installed as a system binary for the interactive tree diagrams
  (Decision Tree, Random Forest, Extra Trees pages fall back to Matplotlib otherwise).
* PyTorch runs on CPU by default; CUDA is used automatically if available.
* All models train locally - no data is sent to any external service.
