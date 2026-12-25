# ML Playground

An interactive machine learning platform built with Python and Streamlit to explore, visualize, and understand machine learning algorithms through hands-on experimentation.

ML Playground provides an environment where users can experiment with datasets, explore feature spaces, understand how algorithms work internally, and observe the learning process through interactive visualizations.

## Features

### Dataset Explorer
- Explore built-in datasets and custom CSV datasets.
- Switch between classification and regression tasks.
- Select features and target variables dynamically.
- Inspect dataset structure and feature distributions.
- Understand relationships between different features.

### Data Preprocessing
- Handle missing values.
- Remove duplicate records.
- Encode categorical features using One-Hot and Ordinal Encoding.
- Apply Robust Scaling.
- Handle class imbalance using SMOTE.
- View preprocessing steps and pipeline summaries.

### Algorithm Visualization
- Explore machine learning algorithms through interactive visualizations.
- Understand how algorithms process data and make predictions.
- Visualize decision boundaries and feature spaces.
- Explore data in both 2D and 3D representations.
- Explore algorithm-specific visualizations.

### Gradient Descent
- Understand the optimization process through interactive demonstrations.
- Explore how model parameters are updated during training.
- Visualize the relationship between learning rate, cost, and convergence.
- Experiment with different gradient descent configurations.
- Observe the training process through visual representations.

### Interactive Learning
- Experiment with different datasets and feature selections.
- Adjust algorithm parameters and observe their effects.
- Follow model training through visual representations.
- Explore the mathematical concepts behind machine learning algorithms.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| NumPy | Numerical computations |
| Pandas | Data manipulation and analysis |
| Plotly | Interactive visualizations |
| Scikit-learn | Machine learning and preprocessing |

## Project Structure

```text
## Project Structure

```text
ai-visualization/
│
├── .streamlit/
│   └── config.toml
│
├── models/
│   ├── gradient_descent.py
│   ├── linear_regression.py
│   └── torch_mlp.py
│
├── pages/
│   ├── dashboard.py
│   ├── dataset_explorer.py
│   ├── data_space_explorer.py
│   ├── decision_tree.py
│   ├── evaluation.py
│   ├── extra_trees.py
│   ├── gradient_descent.py
│   ├── knn.py
│   ├── linear_regression.py
│   ├── logistic_regression.py
│   ├── mlp.py
│   ├── model_comparison.py
│   ├── naive_bayes.py
│   ├── preprocessing.py
│   ├── random_forest.py
│   ├── svm.py
│   └── xgboost_page.py
│
├── utils/
│   ├── constants.py
│   ├── datasets.py
│   ├── metrics.py
│   ├── models.py
│   ├── state_manager.py
│   ├── studio.py
│   ├── tree_viz.py
│   ├── ui.py
│   ├── visualization.py
│   ├── visualization_2d.py
│   └── visualization_3d.py
│
├── app.py
├── README.md
└── requirements.txt
```

### Directory Overview

| Directory / File | Description |
|---|---|
| `.streamlit/` | Streamlit application configuration |
| `models/` | Model implementations and training logic |
| `pages/` | Individual application pages and algorithm demonstrations |
| `utils/` | Shared utilities, datasets, metrics, state management, and visualization functions |
| `app.py` | Main application entry point |
| `requirements.txt` | Project dependencies |
| `README.md` | Project documentation |
```

*The structure above is illustrative. Refer to the repository for the complete project structure.*

## Getting Started

### Prerequisites

- Python 3.10 or later
- pip

### Installation

1. Clone the repository:

```bash
git clone https://github.com/acharyadikshanta/ml-playground.git
```

2. Navigate to the project directory:

```bash
cd ml-playground
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the virtual environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

Open the following URL in your browser:

```text
http://localhost:8501
```

## Project Goals

The main goal of ML Playground is to make machine learning concepts easier to understand through practical experimentation and visualization.

Rather than treating machine learning algorithms as black boxes, the platform focuses on exploring their internal working processes, mathematical foundations, and behavior on different datasets.

It aims to provide an interactive learning environment where users can connect theoretical concepts with practical implementations.

## Future Improvements

### User Interface and Experience
- Improve the overall UI/UX with a cleaner and more consistent design.
- Improve navigation between pages and sections.
- Make the application more responsive across different screen sizes.
- Improve the layout and presentation of visualizations.
- Make interactions smoother and easier to understand.

### Machine Learning Algorithms
- Fix currently non-working algorithms and resolve implementation errors.
- Improve prediction accuracy and ensure algorithms behave as expected.
- Add more classification, regression, and clustering algorithms.
- Introduce additional dimensionality reduction techniques.
- Improve existing algorithm demonstrations and visualizations.

### Vectorization and Numerical Computing
- Add interactive demonstrations of vectorization techniques.
- Explain the difference between traditional loops and vectorized operations.
- Demonstrate NumPy broadcasting and array operations.
- Explore matrix multiplication and linear algebra operations.
- Compare computational performance between different implementations.

### Data Processing and Feature Engineering
- Add more feature selection and feature extraction techniques.
- Introduce additional encoding and scaling methods.
- Improve missing-value handling and outlier detection.
- Add feature transformation and dimensionality reduction demonstrations.
- Provide more control over preprocessing pipelines.

### Model Evaluation and Comparison
- Add more evaluation metrics for classification and regression.
- Introduce confusion matrices, ROC curves, and precision-recall curves.
- Add learning curves and validation curves.
- Improve side-by-side model comparison.
- Provide more detailed model performance reports.

### Deep Learning
- Introduce interactive neural network demonstrations.
- Visualize forward propagation and backpropagation.
- Explore activation functions and loss functions.
- Demonstrate different optimization algorithms.
- Visualize how neural network parameters change during training.

### Optimization and Hyperparameter Tuning
- Add interactive hyperparameter tuning.
- Demonstrate Grid Search and Randomized Search.
- Compare different optimization techniques.
- Explore the effects of learning rates and regularization.
- Improve gradient descent demonstrations.

### Visualization and Learning Resources
- Expand interactive 2D and 3D visualizations.
- Add more decision boundary and feature-space demonstrations.
- Include step-by-step mathematical explanations.
- Add practical examples for different algorithms.
- Improve the presentation of algorithm internals and training processes.

## Author

**Dikshanta Acharya**

GitHub: [@acharyadikshanta](https://github.com/acharyadikshanta)

---

If you find this project useful, consider giving it a star!
