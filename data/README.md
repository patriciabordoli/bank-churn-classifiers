# Data

The data file is not included in this repository. To run the analysis, place it here:

```
data/bank-churn.csv
```

It has 4,986 bank customers from Germany and Spain, one row each, with these columns:

| Column | Type | Description |
| --- | --- | --- |
| `customer_id` | integer | Customer identifier (dropped before modelling) |
| `credit_score` | integer | Credit score |
| `country` | character | Germany or Spain |
| `gender` | character | Female or Male |
| `age` | integer | Age in years |
| `tenure` | integer | Years as a customer |
| `balance` | numeric | Account balance |
| `products_number` | integer | Number of bank products held (1 to 4) |
| `credit_card` | 0/1 | Has a credit card |
| `active_member` | 0/1 | Is an active member |
| `estimated_salary` | numeric | Estimated yearly salary |
| `churn` | 0/1 | Left the bank (1) or stayed (0) |

1,227 customers (24.6%) churned. There are no missing values.

The columns match the public *Bank Customer Churn* dataset on Kaggle, which has 10,000 customers from France, Germany and Spain; this file looks like its Germany and Spain subset.
