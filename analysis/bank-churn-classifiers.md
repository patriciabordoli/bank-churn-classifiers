Bank customer churn: ten classifiers and a resampling leak
================

- [0. Libraries](#0-libraries)
- [1. Data](#1-data)
- [2. Exploration](#2-exploration)
- [3. Train/test split](#3-traintest-split)
- [4. Models](#4-models)
- [5. Results](#5-results)
  - [5.1 Cross-validation](#51-cross-validation)
  - [5.2 Test set](#52-test-set)
  - [5.3 Choosing a threshold](#53-choosing-a-threshold)
- [6. The resampling leak](#6-the-resampling-leak)
- [7. Figures for the README](#7-figures-for-the-readme)
- [8. Session info](#8-session-info)

The goal is to predict which bank customers will leave (churn) and to
compare ten classifiers, from naive Bayes and Bayesian network
classifiers to boosting, under one evaluation protocol.

The first version of this project balanced the classes (undersampling
plus SMOTE) **before** splitting into train and test. Section 6 measures
how much that inflated the results.

# 0. Libraries

``` r
suppressPackageStartupMessages({
  library(here)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(knitr)
  library(caret)
  library(pROC)
  library(themis)      # SMOTE, used only to reproduce the leaky protocol
  library(bnclassify)  # naive Bayes and TAN on discrete data
  library(gbm)
  library(xgboost)
  library(randomForest)
  library(ipred)       # bagged trees
  library(kernlab)     # SVM
  library(nnet)        # multilayer perceptron
})

fig_dir <- here("figures")
dir.create(fig_dir, showWarnings = FALSE)
save_fig <- function(plot, file, width = 8, height = 5) {
  ggsave(file.path(fig_dir, file), plot, width = width, height = height, dpi = 150, bg = "white")
}
```

# 1. Data

`data/bank-churn.csv`: one row per customer, with ten predictors and the
churn label (see `data/README.md`).

``` r
raw <- read.csv(here("data", "bank-churn.csv"))

churn_df <- raw %>%
  select(-customer_id) %>%
  mutate(
    country       = factor(country),
    gender        = factor(gender),
    credit_card   = factor(credit_card, levels = c(0, 1), labels = c("No", "Yes")),
    active_member = factor(active_member, levels = c(0, 1), labels = c("No", "Yes")),
    # positive class first: caret's twoClassSummary treats the first level as the event
    churn         = factor(churn, levels = c(1, 0), labels = c("Churn", "Stay"))
  )

dim(churn_df)
```

    ## [1] 4986   11

``` r
colSums(is.na(churn_df))
```

    ##     credit_score          country           gender              age 
    ##                0                0                0                0 
    ##           tenure          balance  products_number      credit_card 
    ##                0                0                0                0 
    ##    active_member estimated_salary            churn 
    ##                0                0                0

``` r
churn_df %>% count(churn) %>% mutate(share = round(n / sum(n), 3)) %>% kable()
```

| churn |    n | share |
|:------|-----:|------:|
| Churn | 1227 | 0.246 |
| Stay  | 3759 | 0.754 |

About one customer in four leaves. A model that always predicts “Stay”
is right 75% of the time, so accuracy alone is a poor yardstick. The
main metric below is the area under the ROC curve (AUC), which does not
depend on a threshold.

# 2. Exploration

``` r
rate_by <- function(var) {
  churn_df %>%
    group_by(level = as.character(.data[[var]])) %>%
    summarise(churn_rate = mean(churn == "Churn"), n = n(), .groups = "drop") %>%
    mutate(variable = var)
}
rates <- bind_rows(lapply(c("country", "gender", "active_member", "credit_card", "products_number"), rate_by))

p_rates <- ggplot(rates, aes(level, churn_rate)) +
  geom_col(fill = "steelblue") +
  geom_text(aes(label = paste0("n=", n)), vjust = -0.4, size = 3) +
  facet_wrap(~ variable, scales = "free_x") +
  scale_y_continuous(labels = scales::percent, limits = c(0, 1.05)) +
  labs(title = "Churn rate by customer group", x = NULL, y = "Churn rate") +
  theme_minimal()
p_rates
```

![](bank-churn-classifiers_files/figure-gfm/eda-rates-1.png)<!-- -->

``` r
p_numeric <- churn_df %>%
  select(churn, credit_score, age, tenure, balance, estimated_salary) %>%
  pivot_longer(-churn) %>%
  ggplot(aes(value, fill = churn)) +
  geom_density(alpha = 0.5) +
  facet_wrap(~ name, scales = "free") +
  scale_fill_manual(values = c(Churn = "darkorange", Stay = "steelblue")) +
  labs(title = "Numeric predictors by outcome", x = NULL, y = NULL, fill = NULL) +
  theme_minimal()
p_numeric
```

![](bank-churn-classifiers_files/figure-gfm/eda-numeric-1.png)<!-- -->

# 3. Train/test split

The split comes first, on the raw data, stratified by the outcome. The
test set keeps the real churn rate and is used only once, at the end.
Scaling is learned inside each model’s training folds (`preProcess`),
and the folds are the same for every model, so the cross-validation
results can be compared pair by pair.

``` r
set.seed(42)
in_train <- createDataPartition(churn_df$churn, p = 0.8, list = FALSE)
train <- churn_df[in_train, ]
test  <- churn_df[-in_train, ]

set.seed(42)
folds <- createFolds(train$churn, k = 5, returnTrain = TRUE)

ctrl <- trainControl(
  method          = "cv",
  index           = folds,
  classProbs      = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

tibble(set = c("train", "test"), n = c(nrow(train), nrow(test)),
       churn_rate = c(mean(train$churn == "Churn"), mean(test$churn == "Churn"))) %>%
  kable(digits = 3)
```

| set   |    n | churn_rate |
|:------|-----:|-----------:|
| train | 3990 |      0.246 |
| test  |  996 |      0.246 |

Discrete version for the Bayesian network classifiers: numeric
predictors are cut at quartiles computed on the training set only.

``` r
num_vars <- c("credit_score", "age", "tenure", "balance", "estimated_salary", "products_number")
breaks <- lapply(train[num_vars], function(x) unique(quantile(x, c(0, 0.25, 0.5, 0.75, 1))))

discretise <- function(df) {
  for (v in num_vars) {
    b <- breaks[[v]]
    b[1] <- -Inf; b[length(b)] <- Inf
    df[[v]] <- cut(df[[v]], breaks = b, include.lowest = TRUE)
  }
  df
}
train_dis <- discretise(train)
test_dis  <- discretise(test)
sapply(train_dis[num_vars], nlevels)
```

    ##     credit_score              age           tenure          balance 
    ##                4                4                4                4 
    ## estimated_salary  products_number 
    ##                4                2

# 4. Models

``` r
fit <- function(method, data = train, ...) {
  set.seed(42)
  train(churn ~ ., data = data, method = method, metric = "ROC", trControl = ctrl, ...)
}
```

**Baseline and Bayesian classifiers**

``` r
m_glm <- fit("glm", family = "binomial", preProcess = c("center", "scale"))

m_nb  <- train(x = train_dis[, setdiff(names(train_dis), "churn")], y = train_dis$churn,
               method = "nbDiscrete", metric = "ROC", trControl = ctrl,
               tuneGrid = expand.grid(smooth = c(0, 1, 5, 10)))

m_tan <- train(x = train_dis[, setdiff(names(train_dis), "churn")], y = train_dis$churn,
               method = "tan", metric = "ROC", trControl = ctrl,
               tuneGrid = expand.grid(score = c("loglik", "bic", "aic"), smooth = c(0, 1, 5, 10)))
```

**Tree ensembles**

``` r
m_bag <- fit("treebag", nbagg = 100)
m_rf  <- fit("rf", ntree = 500, tuneGrid = expand.grid(mtry = 2:6))
m_gbm <- fit("gbm", verbose = FALSE,
             tuneGrid = expand.grid(n.trees = seq(50, 400, by = 50), interaction.depth = 1:4,
                                    shrinkage = 0.05, n.minobsinnode = 10))
m_xgb <- fit("xgbTree", verbosity = 0,
             tuneGrid = expand.grid(nrounds = c(100, 200, 400), eta = c(0.03, 0.1),
                                    max_depth = c(2, 3, 4), gamma = 0, colsample_bytree = 0.8,
                                    min_child_weight = 1, subsample = 0.8))
```

**Kernel, neural and neighbourhood methods**

``` r
m_svm  <- fit("svmRadial", preProcess = c("center", "scale"), tuneLength = 6)
```

    ## line search fails -1.572824 -0.04797022 1.258026e-05 7.154822e-06 -3.398693e-08 4.699953e-09 -3.939371e-13

    ## line search fails -2.880843 1.133949 1.153974e-05 8.138374e-06 -7.55728e-08 3.84693e-08 -5.590129e-13

    ## line search fails -2.365445 0.640633 1.700732e-05 1.062706e-05 -8.962615e-08 4.010776e-08 -1.098073e-12

``` r
m_mlp  <- fit("nnet", preProcess = c("center", "scale"), trace = FALSE, maxit = 300,
              tuneGrid = expand.grid(size = c(2, 4, 8), decay = c(0.01, 0.1, 0.5)))
m_knn  <- fit("knn", preProcess = c("center", "scale"), tuneGrid = expand.grid(k = seq(5, 51, by = 2)))
```

# 5. Results

## 5.1 Cross-validation

All ten models were tuned on the same five folds, so their fold-by-fold
AUCs can be compared directly.

``` r
models <- list(GBM = m_gbm, XGBoost = m_xgb, `Random forest` = m_rf, Bagging = m_bag,
               SVM = m_svm, MLP = m_mlp, KNN = m_knn, `Logistic regression` = m_glm,
               `Naive Bayes` = m_nb, TAN = m_tan)
cv <- resamples(models)

cv_long <- cv$values %>%
  select(Resample, ends_with("~ROC")) %>%
  pivot_longer(-Resample, names_to = "model", values_to = "auc") %>%
  mutate(model = sub("~ROC", "", model))

# folds where a model could not produce class probabilities (kernlab's SVM occasionally fails here)
cv_long %>% group_by(model) %>% summarise(failed_folds = sum(is.na(auc))) %>% filter(failed_folds > 0)
```

    ## # A tibble: 1 × 2
    ##   model failed_folds
    ##   <chr>        <int>
    ## 1 SVM              1

``` r
cv_long <- filter(cv_long, !is.na(auc))

p_cv <- cv_long %>%
  mutate(model = reorder(model, auc, FUN = mean)) %>%
  ggplot(aes(auc, model)) +
  geom_point(alpha = 0.4, colour = "grey40") +
  stat_summary(fun = mean, geom = "point", size = 3, colour = "steelblue") +
  labs(title = "Cross-validated AUC (5 folds; blue = mean)", x = "AUC", y = NULL) +
  theme_minimal()
p_cv
```

![](bank-churn-classifiers_files/figure-gfm/cv-compare-1.png)<!-- -->

## 5.2 Test set

Each model predicts the untouched test set (the discrete version for
naive Bayes and TAN).

``` r
test_data_for <- function(name) if (name %in% c("Naive Bayes", "TAN")) test_dis else test

test_probs <- lapply(names(models), function(nm) {
  predict(models[[nm]], newdata = test_data_for(nm), type = "prob")$Churn
})
names(test_probs) <- names(models)

metrics <- bind_rows(lapply(names(models), function(nm) {
  p    <- test_probs[[nm]]
  pred <- factor(ifelse(p >= 0.5, "Churn", "Stay"), levels = c("Churn", "Stay"))
  cm   <- confusionMatrix(pred, test$churn, positive = "Churn")
  tibble(
    Model         = nm,
    `CV AUC`      = mean(cv$values[[paste0(nm, "~ROC")]], na.rm = TRUE),
    `Test AUC`    = as.numeric(auc(roc(test$churn, p, levels = c("Stay", "Churn"), direction = "<", quiet = TRUE))),
    Accuracy      = cm$overall[["Accuracy"]],
    Kappa         = cm$overall[["Kappa"]],
    Sensitivity   = cm$byClass[["Sensitivity"]],
    Specificity   = cm$byClass[["Specificity"]]
  )
})) %>% arrange(desc(`Test AUC`))

cat(kable(metrics, digits = 3), sep = "\n")
```

| Model               | CV AUC | Test AUC | Accuracy | Kappa | Sensitivity | Specificity |
|:--------------------|-------:|---------:|---------:|------:|------------:|------------:|
| XGBoost             |  0.863 |    0.868 |    0.842 | 0.517 |       0.502 |       0.953 |
| GBM                 |  0.861 |    0.862 |    0.837 | 0.503 |       0.494 |       0.949 |
| MLP                 |  0.858 |    0.859 |    0.828 | 0.482 |       0.494 |       0.937 |
| Random forest       |  0.854 |    0.852 |    0.835 | 0.470 |       0.424 |       0.969 |
| Bagging             |  0.840 |    0.840 |    0.828 | 0.496 |       0.531 |       0.925 |
| SVM                 |  0.836 |    0.830 |    0.823 | 0.451 |       0.445 |       0.947 |
| TAN                 |  0.815 |    0.815 |    0.822 | 0.431 |       0.404 |       0.959 |
| Naive Bayes         |  0.805 |    0.808 |    0.815 | 0.424 |       0.424 |       0.943 |
| KNN                 |  0.807 |    0.807 |    0.789 | 0.279 |       0.257 |       0.963 |
| Logistic regression |  0.762 |    0.759 |    0.773 | 0.248 |       0.261 |       0.940 |

Sensitivity is the share of real churners the model catches with the
default 0.5 threshold. It is low for most models because churners are
the minority class.

``` r
top3 <- metrics$Model[1:3]
roc_df <- bind_rows(lapply(c(top3, "Logistic regression"), function(nm) {
  r <- roc(test$churn, test_probs[[nm]], levels = c("Stay", "Churn"), direction = "<", quiet = TRUE)
  tibble(model = sprintf("%s (AUC %.3f)", nm, as.numeric(auc(r))),
         fpr = 1 - r$specificities, tpr = r$sensitivities)
}))

p_roc <- ggplot(roc_df, aes(fpr, tpr, colour = model)) +
  geom_abline(linetype = "dashed", colour = "grey60") +
  geom_path(linewidth = 0.9) +
  coord_equal() +
  labs(title = "ROC curves on the test set", x = "False positive rate", y = "True positive rate", colour = NULL) +
  theme_minimal() +
  theme(legend.position = "bottom", legend.direction = "vertical")
p_roc
```

![](bank-churn-classifiers_files/figure-gfm/roc-top-1.png)<!-- -->

## 5.3 Choosing a threshold

A retention campaign cares more about finding churners than about
overall accuracy. For the best model, the threshold is chosen on its
out-of-fold training predictions (Youden’s J, which balances sensitivity
and specificity) and then applied to the test set.

``` r
best_name <- metrics$Model[1]
best <- models[[best_name]]
oof <- best$pred
for (p in names(best$bestTune)) oof <- oof[oof[[p]] == best$bestTune[[p]], ]

roc_oof <- roc(oof$obs, oof$Churn, levels = c("Stay", "Churn"), direction = "<", quiet = TRUE)
thr <- as.numeric(coords(roc_oof, "best", best.method = "youden", ret = "threshold")[1, 1])

cm_at <- function(t) {
  pred <- factor(ifelse(test_probs[[best_name]] >= t, "Churn", "Stay"), levels = c("Churn", "Stay"))
  confusionMatrix(pred, test$churn, positive = "Churn")
}
thr_table <- bind_rows(lapply(c(0.5, thr), function(t) {
  cm <- cm_at(t)
  tibble(Threshold = round(t, 3), Accuracy = cm$overall[["Accuracy"]],
         Sensitivity = cm$byClass[["Sensitivity"]], Specificity = cm$byClass[["Specificity"]],
         Precision = cm$byClass[["Precision"]])
}))
cat("Best model:", best_name, "\n\n")
```

Best model: XGBoost

``` r
cat(kable(thr_table, digits = 3), sep = "\n")
```

| Threshold | Accuracy | Sensitivity | Specificity | Precision |
|----------:|---------:|------------:|------------:|----------:|
|     0.500 |    0.842 |       0.502 |       0.953 |     0.778 |
|     0.221 |    0.787 |       0.788 |       0.787 |     0.547 |

``` r
imp <- varImp(m_gbm)$importance %>%
  tibble::rownames_to_column("variable") %>%
  arrange(desc(Overall))

p_imp <- ggplot(imp, aes(Overall, reorder(variable, Overall))) +
  geom_col(fill = "steelblue") +
  labs(title = "GBM variable importance", x = "Relative importance", y = NULL) +
  theme_minimal()
p_imp
```

![](bank-churn-classifiers_files/figure-gfm/importance-1.png)<!-- -->

# 6. The resampling leak

The original analysis did this, in order: undersample the customers who
stay to 1,400, create synthetic churners with SMOTE up to 1,400,
**then** split 80/20. That has two effects:

1.  SMOTE builds each synthetic churner by interpolating between real
    churners. When the split happens afterwards, a test point can be a
    near-copy of training points.
2.  The test set is 50% churners instead of 25%, so accuracy and kappa
    describe a population the bank does not have.

To measure the effect, the same GBM grid is trained with the leaky
protocol and with the protocol above.

``` r
set.seed(42)
# all predictors as numbers, as SMOTE needs
full_num <- data.frame(model.matrix(churn ~ . - 1, data = churn_df), churn = churn_df$churn)
names(full_num) <- make.names(names(full_num))

stay_idx   <- which(full_num$churn == "Stay")
churn_idx  <- which(full_num$churn == "Churn")
undersampled <- full_num[c(churn_idx, sample(stay_idx, 1400)), ]
balanced <- smote(undersampled, var = "churn", over_ratio = 1)
table(balanced$churn)
```

    ## 
    ## Churn  Stay 
    ##  1400  1400

``` r
set.seed(42)
in_train_leak <- createDataPartition(balanced$churn, p = 0.8, list = FALSE)
train_leak <- balanced[in_train_leak, ]
test_leak  <- balanced[-in_train_leak, ]

set.seed(42)
ctrl_leak <- trainControl(method = "cv", number = 5, classProbs = TRUE, summaryFunction = twoClassSummary)
m_gbm_leak <- train(churn ~ ., data = train_leak, method = "gbm", metric = "ROC", trControl = ctrl_leak,
                    verbose = FALSE, tuneGrid = m_gbm$results[, names(m_gbm$bestTune)] %>% distinct())

p_leak <- predict(m_gbm_leak, test_leak, type = "prob")$Churn
cm_leak <- confusionMatrix(factor(ifelse(p_leak >= 0.5, "Churn", "Stay"), levels = c("Churn", "Stay")),
                           test_leak$churn, positive = "Churn")
```

``` r
gbm_row <- metrics %>% filter(Model == "GBM")
leak_table <- tibble(
  Protocol      = c("Balance, then split (original)", "Split first, real proportions (this report)"),
  `Test AUC`    = c(as.numeric(auc(roc(test_leak$churn, p_leak, levels = c("Stay", "Churn"), direction = "<", quiet = TRUE))),
                    gbm_row$`Test AUC`),
  Accuracy      = c(cm_leak$overall[["Accuracy"]], gbm_row$Accuracy),
  Kappa         = c(cm_leak$overall[["Kappa"]], gbm_row$Kappa),
  `Churn share in test` = c(mean(test_leak$churn == "Churn"), mean(test$churn == "Churn"))
)
cat(kable(leak_table, digits = 3), sep = "\n")
```

| Protocol | Test AUC | Accuracy | Kappa | Churn share in test |
|:---|---:|---:|---:|---:|
| Balance, then split (original) | 0.876 | 0.791 | 0.582 | 0.500 |
| Split first, real proportions (this report) | 0.862 | 0.837 | 0.503 | 0.246 |

# 7. Figures for the README

``` r
save_fig(p_cv, "cv-auc.png")
save_fig(p_roc, "roc-top3.png", width = 7, height = 7)
save_fig(p_imp, "gbm-importance.png", height = 4.5)
```

# 8. Session info

``` r
sessionInfo()
```

    ## R version 4.6.1 (2026-06-24)
    ## Platform: aarch64-apple-darwin23
    ## Running under: macOS Golden Gate 27.2.1
    ## 
    ## Matrix products: default
    ## BLAS:   /Library/Frameworks/R.framework/Versions/4.6/Resources/lib/libRblas.0.dylib 
    ## LAPACK: /Library/Frameworks/R.framework/Versions/4.6/Resources/lib/libRlapack.dylib;  LAPACK version 3.12.1
    ## 
    ## locale:
    ## [1] en_US.UTF-8/en_US.UTF-8/en_US.UTF-8/C/en_US.UTF-8/en_US.UTF-8
    ## 
    ## time zone: Europe/Madrid
    ## tzcode source: internal
    ## 
    ## attached base packages:
    ## [1] stats     graphics  grDevices utils     datasets  methods   base     
    ## 
    ## other attached packages:
    ##  [1] nnet_7.3-20          kernlab_0.9-33       ipred_0.9-16        
    ##  [4] randomForest_4.7-1.2 xgboost_3.2.1.1      gbm_2.3.1           
    ##  [7] bnclassify_0.4.8     themis_1.1.0         recipes_1.4.0       
    ## [10] pROC_1.19.1          caret_7.1-0          lattice_0.23-1      
    ## [13] knitr_1.52           ggplot2_4.0.3        tidyr_1.3.2         
    ## [16] dplyr_1.2.1          here_1.0.2          
    ## 
    ## loaded via a namespace (and not attached):
    ##  [1] tidyselect_1.2.1    timeDate_4052.112   farver_2.1.2       
    ##  [4] S7_0.2.2            fastmap_1.2.0       RANN_2.6.3         
    ##  [7] digest_0.6.39       rpart_4.1.27        timechange_0.4.0   
    ## [10] lifecycle_1.0.5     yardstick_1.5.0     survival_3.8-6     
    ## [13] magrittr_2.0.5      compiler_4.6.1      rlang_1.3.0        
    ## [16] tools_4.6.1         utf8_1.2.6          yaml_2.3.12        
    ## [19] data.table_1.18.6.1 labeling_0.4.3      plyr_1.8.9         
    ## [22] RColorBrewer_1.1-3  withr_3.0.3         purrr_1.2.2        
    ## [25] grid_4.6.1          stats4_4.6.1        e1071_1.7-17       
    ## [28] future_1.83.0       globals_0.20.0      scales_1.4.0       
    ## [31] iterators_1.0.14    MASS_7.3-65         cli_3.6.6          
    ## [34] rmarkdown_2.32      ragg_1.5.2          generics_0.1.4     
    ## [37] otel_0.2.0          rstudioapi_0.19.0   future.apply_1.21.0
    ## [40] reshape2_1.4.5      proxy_0.4-29        stringr_1.6.0      
    ## [43] splines_4.6.1       assertthat_0.2.1    parallel_4.6.1     
    ## [46] matrixStats_1.5.0   vctrs_0.7.3         hardhat_1.4.4      
    ## [49] Matrix_1.7-5        jsonlite_2.0.0      listenv_1.1.0      
    ## [52] systemfonts_1.3.6   foreach_1.5.2       gower_1.0.2        
    ## [55] glue_1.8.1          parallelly_1.50.0   codetools_0.2-20   
    ## [58] lubridate_1.9.5     stringi_1.8.9       gtable_0.3.6       
    ## [61] ROSE_0.0-4          tibble_3.3.1        pillar_1.11.1      
    ## [64] htmltools_0.5.9     entropy_1.3.2       lava_1.11          
    ## [67] R6_2.6.1            textshaping_1.1.0   rprojroot_2.1.1    
    ## [70] evaluate_1.0.5      class_7.3-23        Rcpp_1.1.2         
    ## [73] nlme_3.1-169        prodlim_2026.03.11  xfun_0.62          
    ## [76] pkgconfig_2.0.3
