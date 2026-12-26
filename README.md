# Logistic Regression From Scratch vs scikit-learn

This project predicts whether a tumor is malignant or benign. It compares a logistic regression I wrote from scratch in NumPy against scikit-learn's version and a small Keras neural network.

## Data
Breast cancer dataset from scikit-learn: 569 examples, 30 features, 
binary labels (212 malignant, 357 benign). 80/20 stratified split. 
Features scaled using training-set mean and std only.

## Methods
- **Mine:** NumPy logistic regression with gradient descent (alpha = 0.1, 1000 iterations)
- **sklearn:** LogisticRegression (lbfgs solver), with and without L2 penalty
- **Neural net:** Keras, 30-16-8-1, Adam, 50 epochs
- **Regularisation:** adds a penalty on the size of the weights, (λ/2m)·Σw² in the cost and (λ/m)·w in the gradient. This shrinks the weights and helps prevent overfitting.

## Results

| Model | Train acc | Test acc |
|---|---|---|
| Baseline (always predict majority) | n/a | 62.7% |
| Mine (lambda = 0) | 98.68% | 98.25% |
| Mine (lambda = 1) | 98.68% | 98.25% |
| sklearn (no penalty) | 100% | 93.86% |
| sklearn (L2, C = 1) | 98.68% | 97.37% |
| Neural net (one run) | 98.68% | 99.12% |

Largest weight: mine (lambda = 0) 1.03, mine (lambda = 1) 0.94, sklearn without penalty 274.9, sklearn with L2 1.35.

Notes:
- With m = 455 training examples, lambda = 1 adds only a tiny penalty (lambda/m ≈ 0.002), and my weights were already small, so the results are the same.
- The test set has 114 examples, so one mistake moves accuracy by about 0.9 points. Differences of one or two examples are within noise.
- The neural net's training accuracy (98.68%) is lower than its test accuracy (99.12%). On a small test set this can happen by chance, and it does not mean the model is better on unseen data.

## What I learned
- sklearn without regularization scored 100% on the training data but only 93.86% on the test data, and one of its weights grew to about 275. The model had memorized the training set. With the L2 penalty, the largest weight stayed near 1.35 and test accuracy rose to 97.37%. My own model avoided this mainly because 1000 steps of gradient descent stop long before the weights get large.
- I first scaled the test set using its own mean and standard deviation. That was wrong, because the test set must be treated as unseen data and scaled with the training set's statistics, the same transformation the model was trained on. After fixing it, sklearn's no-penalty test accuracy went from 90.35% to 93.86%.
- With only 114 test examples, I cannot say that one model is better than another when their accuracies differ by one or two examples. A fairer comparison would repeat the experiment over several random splits.

## How to run
Open the notebook in Colab and run all cells from top to bottom.
