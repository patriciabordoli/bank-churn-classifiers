# Bank customer churn: ten classifiers and a resampling leak

Which bank customers are about to leave? Ten classifiers, from naive Bayes and Bayesian network classifiers to gradient boosting, compared under one protocol: same train/test split, same cross-validation folds, AUC as the main metric. The analysis also measures how much the first version of this project overstated its results by balancing the classes before splitting.

**Key result:** TODO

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

TODO: results table

TODO: threshold

![Cross-validated AUC by model](figures/cv-auc.png)

## The resampling leak

The original version undersampled the customers who stayed, created synthetic churners with SMOTE, and only then split the data into train and test. SMOTE builds each synthetic churner by interpolating between real ones, so test points could be near-copies of training points, and the test set was 50% churners instead of 25%.

TODO: leak table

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
