# Bank customer churn: ten classifiers and a resampling leak

Which bank customers are about to leave? Ten classifiers, from naive Bayes and Bayesian network classifiers to gradient boosting, compared under one protocol: same train/test split, same cross-validation folds, AUC as the main metric. The analysis also measures how much the first version of this project overstated its results by balancing the classes before splitting.

**Key result:** XGBoost ranks customers best, with a **test AUC of 0.868**, just ahead of GBM (0.862) and a small neural network (0.859). The Bayesian network classifiers trail at about 0.81, and logistic regression at 0.76. With a threshold picked on the training data, the model catches **79% of churners** instead of 50%.

![ROC curves of the top models](figures/roc-top3.png)

## Data

4,986 bank customers from Germany and Spain with ten predictors (credit score, age, tenure, balance, number of products, activity, country, gender, credit card, salary) and a churn label; 24.6% churned. The file is not included here; see [`data/README.md`](data/README.md).

![Churn rate by customer group](figures/churn-rates.png)

Customers with three or four products almost all leave, as do a third of inactive members and of customers in Germany.

## What I did

**Protocol**
- Split 80/20 first, stratified, keeping the real churn rate in the test set.
- Tuned every model with the same five cross-validation folds, so their scores can be compared fold by fold.
- Learned scaling, and the quartile cuts used by the Bayesian classifiers, on the training data only.
- Used AUC as the main metric, since a model that always says "stays" already gets 75% accuracy.
- Chose a decision threshold for the best model from its out-of-fold training predictions, not from the test set.

**Models**

| Family | Models |
| --- | --- |
| Baseline | Logistic regression |
| Bayesian classifiers (discretised data) | Naive Bayes, Tree-Augmented Naive Bayes (TAN) |
| Tree ensembles | Bagging, Random Forest, GBM, XGBoost |
| Other | SVM (radial kernel), multilayer perceptron, KNN |

## Results

Test set (996 customers, 24.6% churners), default threshold of 0.5:

| Model | Test AUC | Accuracy | Kappa | Sensitivity | Specificity |
| --- | --- | --- | --- | --- | --- |
| **XGBoost** | **0.868** | 0.842 | 0.517 | 0.502 | 0.953 |
| GBM | 0.862 | 0.837 | 0.503 | 0.494 | 0.949 |
| Multilayer perceptron | 0.859 | 0.828 | 0.482 | 0.494 | 0.937 |
| Random Forest | 0.852 | 0.835 | 0.470 | 0.424 | 0.969 |
| Bagging | 0.840 | 0.828 | 0.496 | 0.531 | 0.925 |
| SVM | 0.830 | 0.823 | 0.451 | 0.445 | 0.947 |
| TAN | 0.815 | 0.822 | 0.431 | 0.404 | 0.959 |
| Naive Bayes | 0.808 | 0.815 | 0.424 | 0.424 | 0.943 |
| KNN | 0.807 | 0.789 | 0.279 | 0.257 | 0.963 |
| Logistic regression | 0.759 | 0.773 | 0.248 | 0.261 | 0.940 |

- Cross-validated and test AUC agree within about 0.005 for every model, so the ranking is stable.
- Boosting, the neural network and Random Forest form a top group within 0.016 AUC of each other. TAN improves slightly on naive Bayes by modelling dependencies between predictors.
- At 0.5, even the best model finds only half of the churners, because they are the minority class.

**Choosing a threshold for XGBoost** (picked on out-of-fold training predictions with Youden's J, then applied to the test set):

| Threshold | Accuracy | Sensitivity | Specificity | Precision |
| --- | --- | --- | --- | --- |
| 0.50 | 0.842 | 0.502 | 0.953 | 0.778 |
| 0.22 | 0.787 | 0.788 | 0.787 | 0.547 |

Lowering the threshold to 0.22 catches 79% of churners; about half of the customers it flags would actually leave.

Age and number of products drive the GBM's predictions most, followed by activity, balance and country.

![Cross-validated AUC by model](figures/cv-auc.png)

## The resampling leak

The original version undersampled the customers who stayed, created synthetic churners with SMOTE, and only then split the data into train and test. SMOTE builds each synthetic churner by interpolating between real ones, so test points could be near-copies of training points, and the test set was 50% churners instead of 25%.

The same GBM, trained under both protocols:

| Protocol | Test AUC | Accuracy | Kappa | Churners in test |
| --- | --- | --- | --- | --- |
| Balance, then split (original) | 0.876 | 0.791 | 0.582 | 50% |
| Split first, real proportions | 0.862 | 0.837 | 0.503 | 24.6% |

Here the leak inflated AUC only slightly (+0.014). The bigger problem was the test set itself: the original accuracy and kappa described a population with twice as many churners as the bank has, so they could not be compared with any real-world baseline.

## Stack

R · caret · bnclassify · gbm · xgboost · randomForest · kernlab · nnet · pROC · themis · ggplot2

## Reproduce

```r
# place data/bank-churn.csv first
rmarkdown::render("analysis/bank-churn-classifiers.Rmd", output_format = "github_document")
```

## Limitations and next steps

- Logistic regression treats the number of products as linear and misses that two products is the safest level; a categorical encoding or splines would make it a fairer baseline.
- The threshold maximises sensitivity plus specificity; a real campaign would set it from the cost of contacting a customer and the value of keeping one.
- Next: calibrate the probabilities and add SHAP values to explain individual predictions.

## Repository layout

```
analysis/   R Markdown source and rendered report (.md)
figures/    figures used in this README
data/       data description only
```

---
Project completed in 2023 · More work at [github.com/patriciabordoli](https://github.com/patriciabordoli)
