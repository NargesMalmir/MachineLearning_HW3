```markdown
# Machine Learning — Assignment 3

This repository contains the analytical report and Python implementations for **Machine Learning Homework 3**, focusing on **Support Vector Machines (SVMs)**, **Kernel Methods**, and **ID3 Decision Trees**.

## Topics Covered

### 1. Theoretical & Analytical Foundations (Questions 1–7)
* **SVM Dual & Kernel Trick (Questions 1–4):**
  * Dual formulation advantages, KKT complementarity conditions, and the role of support vectors.
  * Capacity and overfitting trade-offs across Linear, Polynomial, and RBF kernels.
  * Infinite-dimensional RBF feature space intuition via Taylor series expansion.
  * Analytical dual solution for a symmetric 4-point dataset and explicit $\mathbb{R}^{10}$ feature map derivation for $K(x, z) = (1 + x^T z)^3$.
* **Decision Trees & ID3 Mechanics (Questions 5–7):**
  * Entropy and Information Gain calculations, top-down vs. bottom-up tree construction.
  * Strict concavity of binary entropy and proof of non-negative Information Gain via Jensen's Inequality.
  * Limitations of greedy search (AND/XOR datasets) and Preference Bias vs. Restriction Bias.

### 2. Practical Implementations (Questions 8–10)
* **Diabetes Classification Using SVM (Question 8):**
  * Preprocessed the diabetes dataset (median imputation for zero values, `StandardScaler`, stratified 70/30 split).
  * Compared **Linear** (72.73% acc), **Polynomial** (72.73% acc), and **RBF** (74.03% acc, F1: 0.5775) kernels.
  * Performed 5-fold `GridSearchCV` ($C=100, \gamma=0.001$, CV acc: 78.57%), 2D **PCA** dimensionality reduction, and **class-balanced SVM**, which improved test accuracy to **77.49%**, recall to **71.60%**, and F1-score to **0.6905**.
* **The QP-SVM Primal Challenge (Question 9):**
  * Formulated and solved the soft-margin SVM primal optimization problem directly using **CVXPY** (`SCS` solver) on `Age` and `EstimatedSalary` features.
  * Achieved **84.69%** training accuracy and **82.50%** test accuracy (119 support vectors) with decision boundary visualizations.
* **Decision Tree Classifier from Scratch — ID3 (Question 10):**
  * Analyzed the **high-cardinality trap** (`Day_ID`) and implemented continuous feature splitting (optimal `Temperature` split at 30.05°C).
  * Evaluated the enhanced ID3 classifier (**92.00%** test accuracy, Precision: 0.9630, Recall: 0.8966).
  * Investigated overfitting via unrestricted trees, **10% label noise injection** (tree leaves grew from 46 to 135), and **post-pruning / depth tuning** (peaking at **97.00%** test accuracy at max depth 5 with 13 leaves).

## Repository Structure
* `Report_810101502.pdf` — Complete analytical solutions, mathematical proofs, confusion matrices, decision boundaries, and pruning plots.
* `HW3_ML.ipynb` — Python implementations for Questions 8, 9, and 10 *(نام فایل نوت‌بوک‌های خود را اینجا جایگزین کنید)*.

## Tools & Libraries
* **Language & Environment:** Python 3, Jupyter Notebook
* **Libraries:** `NumPy`, `Pandas`, `scikit-learn`, `CVXPY`, `Matplotlib`, `Seaborn`
