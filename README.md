# Loan approval classification

Machine Learning (P375) - Final assignment

Repository: https://github.com/ignaciochurru10/MACHINE-LEARNING

This repository contains our group work for the course. We chose a real problem (deciding whether a loan application is approved), we formulated it as a machine learning problem, we explored the data, and we trained, tuned and compared five classification models. The assignment instructions are in the `docs/` folder. Only the `main` branch is the final version.

## Authors

- Ignacio de Churruca de Carlos - ignacio.churruca@cunef.edu
- Javier Martín San Antonio - j.martinsanantonio@cunef.edu
- Jaime Méndez Rodríguez de Tembleque - jaime.mendez@cunef.edu

## Summary

- **Problem:** predict, from the information of a loan application, whether it is approved (`loan_status` = 1) or rejected (0). The model reproduces the recorded decisions; it does not predict repayment.
- **Data:** Loan Approval Classification Dataset (Kaggle), 45,000 applications and 14 columns. After removing 5 applications with an impossible age, 44,995 rows.
- **Method:** one stratified 80/20 train/test split, 5-fold cross-validation inside the training set, the same folds, features and metrics for every model, hyperparameters tuned with PR-AUC, and a decision threshold chosen with an explicit cost ratio (one wrong approval costs as much as 9 wrong rejections).
- **Models:** logistic regression (base model), SVM, CART, Random Forest and XGBoost.
- **Result.** XGBoost leads the five-fold comparison with mean average precision 0.89828. Its OOF threshold is 0.95. Test AP is 0.89828 on 8,999 applications.

## What the assignment asks for, and where it is

| Requirement (`docs/2. ML [P375]. Final Assignment.pdf`) | Where |
|---|---|
| Problem, data and technical approach | Sections 1, 2 and 3 |
| Corrected first assignment (with the instructor's corrections) | Section "Corrections to the first assignment" and section 4 (EDA) |
| Specific approach, metrics and why | Section 3 |
| Dataset partitioning, justified | Section 5.1 |
| Feature engineering: transformations (logs, ratios, aggregations) and feature selection | Sections 5.2 and 5.3 |
| Base model and candidate algorithms, compared and justified | Sections 6 and 8, notebooks `02` to `07` |
| Hyperparameter selection, with techniques and justification | Section 6 |
| Final training and evaluation, with what is trained and evaluated on | Sections 5.4, 7 and 8 |
| Final conclusions | Section 9 |
| Jupyter notebooks, one per stage | Section 10 |
| Authors and repository path | Top of this file |

## Corrections to the first assignment

The first assignment is part of this one. We corrected every comment of the instructor:

| Comment | What we did |
|---|---|
| The model reproduces recorded decisions and the cost of the mistakes is unknown | Section 1 explains what the target means and shows an illustrative cost ratio (about 9 to 1) calculated with the amounts of the dataset. The cost ratio is used to choose the decision threshold (section 7) |
| The EDA needed to be extended and to end in conclusions and actions | The EDA notebook was extended, and its last section has a table with what we found and did for each variable |
| The age rule | We use 120 years as a fixed plausibility limit. This excludes five applications without estimating a cutoff on the sample. |
| Work experience | It is checked against the original age (`person_age - 16`): no applicant has more experience than the age allows |
| Partition and excluded variables | Sections 4 and 5 explain the split and why each variable is kept or excluded |
| Library versions and notebook numbering | `requirements.txt` has the exact versions, and the notebooks are numbered in the order they must be run |

## 1. Business problem

Lending is one of the main businesses of a bank, and also one of its main risks. Every time someone asks for a loan, the bank has to decide whether to approve it or not. It is not an easy decision, because both mistakes cost money. If the bank approves a loan that is never paid back, it loses that money. If it rejects a client who would have paid without problems, it loses the interest and also the client.

The modelling exercise compares predicted approvals and rejections with the recorded decisions. Each application receives one of these two predictions.

What we want to do is build a model that predicts, from the information in the application, whether a loan will be approved or rejected. It could be used to speed up the easy cases and leave the doubtful ones to a person, to take decisions in a more consistent way, and to give an answer to the client much faster.

**What the model does, and what it does not do.** The target of the dataset is the recorded decision (`loan_status`: 1 = approved, 0 = rejected). So the model learns to **reproduce the decisions that are recorded in the data**. It does **not** predict whether a client will repay the loan, and with this dataset we cannot say whether using it would reduce losses or increase profit. The EDA gives a reason to be careful with the meaning of the target: approved applications have a higher interest rate and a higher loan-to-income ratio, and a lower median income, which is the opposite of what we would expect from a bank that approves the safest clients. This is typical of a default label, and the dataset is a synthetic extension of the Credit Risk Dataset. We take the documentation at its word (1 = approved), but we keep this limit in mind in every conclusion. The same caveat is in section 1 of the notebook.

**What the two mistakes would cost.** The dataset has no column with costs, so we cannot measure them. What we can do is show the order of magnitude with the amounts of the dataset itself (these figures are illustrative, not real costs of a bank):

- The average loan is **$9,583** (the median is $8,000) and the average interest rate is **11.0%**. In one year, the interest of an average loan is about **$1,055**.
- Approving a loan that is not paid back can lose a large part of the amount lent (up to $9,583 for an average loan, before any recovery). Rejecting a good client loses, at most, the interest that the loan would have produced (about $1,055 a year). In this example one wrong approval is as expensive as about **9 wrong rejections**.
- The 10,000 approved applications of the dataset add up to **$108.6 million** in loans, so even a small improvement in the quality of the decisions matters.

This is the reason why we do not judge the models with accuracy alone. Since the two mistakes do not cost the same, we look at precision and recall of the approved class, we choose the decision threshold with an explicit cost ratio like the one above, and we show how the result changes when the ratio changes (sections 3 and 7).

## 2. Data

We use the **Loan Approval Classification Dataset**, downloaded from Kaggle:
https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data

The file is `loan_data.csv` and it has 45,000 applications (rows) and 14 columns. The description of the dataset says that it is a synthetic version of another Kaggle dataset, the Credit Risk Dataset (https://www.kaggle.com/datasets/laotse/credit-risk-dataset), made bigger with synthetic data.

The columns are:

| Variable | Type | What it contains |
|---|---|---|
| `person_age` | numeric | Age of the applicant, in years |
| `person_gender` | categorical | Gender of the applicant (male or female) |
| `person_education` | categorical | Highest education level (High School, Associate, Bachelor, Master, Doctorate) |
| `person_income` | numeric | Annual income, in US dollars |
| `person_emp_exp` | numeric | Years of work experience |
| `person_home_ownership` | categorical | Housing situation (RENT, MORTGAGE, OWN, OTHER) |
| `loan_amnt` | numeric | Amount requested, in US dollars |
| `loan_intent` | categorical | What the loan is for (education, medical, venture, personal, home improvement, debt consolidation) |
| `loan_int_rate` | numeric | Interest rate of the loan, in % |
| `loan_percent_income` | numeric | Loan amount divided by the annual income |
| `cb_person_cred_hist_length` | numeric | Length of the credit history, in years |
| `credit_score` | numeric | Credit score of the applicant |
| `previous_loan_defaults_on_file` | categorical | Whether the applicant has defaulted on a previous loan (yes or no) |
| `loan_status` | target | 1 if the loan is approved and 0 if it is rejected. 10,000 applications are approved (22.2%) and 35,000 are rejected |

**Advantages**

- It is big enough to work with (45,000 rows) and it has both numeric and categorical variables.
- The variables are easy to understand from a business point of view: they are the same things a bank asks in a real loan application.
- It has no missing values and no duplicated rows, so we can focus on detecting and treating outliers and wrong values.
- The target is not balanced (22% against 78%), which is realistic and lets us practise how to deal with it.
- It is free and easy to download, so everybody in the group works with exactly the same file.
- It is well suited to classification models.

**Disadvantages**

- It is mostly synthetic data, so what we learn is about the generated data and not about real clients of a bank. The page does not say which bank, which country or which years the data comes from.
- It has some wrong values (for example, ages of 144 years), which we treat in the EDA.
- Most applicants are young, so the conclusions are mainly valid for young clients (see section 4).

## 3. Formulation of the problem

This is a supervised learning problem, and more exactly a **binary classification** problem.

- **Target:** `loan_status` (1 = approved, 0 = rejected).
- **Feature vector:** 9 variables of the application: 5 numeric (`person_age`, `person_income`, `loan_amnt`, `loan_percent_income`, `credit_score`) and 4 categorical (`person_education`, `loan_intent`, `person_home_ownership`, `previous_loan_defaults_on_file`). The other 4 predictors of the dataset (`person_gender`, `person_emp_exp`, `cb_person_cred_hist_length` and `loan_int_rate`) are not used (section 5).

**Why classification models.** The target has two classes, and a probability of approval is more useful than a yes/no answer, because it lets the bank choose how cautious it wants to be. All the models give a probability, and a threshold turns it into a decision.

**Evaluation metrics, and why.** 22.2% of the applications are approved, so accuracy alone is misleading: a model that rejects everybody has 77.8% accuracy. We calculate six metrics for every model, and we use each one for what it is good at:

| Metric | What it tells us | How we use it |
|---|---|---|
| **PR-AUC** (average precision) | How well the model puts the approved applications first, looking at precision and recall at every threshold. It is the most informative metric with an unbalanced target | **The metric to tune the hyperparameters and to compare models**, because it does not depend on the threshold |
| ROC-AUC | The probability that an approved application gets a higher score than a rejected one | Reported for every model |
| Precision | Of the applications that the model approves, how many were really approved | Reported, and important for the cost: a low precision means wrong approvals |
| Recall | Of the really approved applications, how many the model finds | Reported |
| F1 | Mean of precision and recall | Reported |
| Accuracy | Share of correct predictions | Only as a reference |

We use **average precision (AP)**, computed by `average_precision_score` and labelled PR-AUC in the tables. It weights precision by increments in recall. The primary selection criterion is mean AP across the five training folds. We use the lower out-of-fold cost to break an exact tie. ROC-AUC and metrics on the held-out applications provide additional context.

Every metric is calculated for **all the applicants** and also for **the applicants without previous defaults**. Nobody with a previous default is approved, so that half of the data is easy, and the real difficulty is in the other half, where the classes are almost balanced.

**The threshold uses the cost of the mistakes.** Section 1 shows that a wrong approval costs about as much as 9 wrong rejections. So the decision threshold is not 0.5: it is chosen to minimise `(9 x wrong approvals + wrong rejections) / applications` (section 7).

## 4. Exploratory data analysis

The whole analysis is in `notebooks/00_loan_approval_eda.ipynb`, written in English and following the CRISP-DM phases, with the explanation of every decision. This is a summary.

**Quality of the data**

- There are no missing values and no duplicated rows, and the categorical variables have a small number of clean categories.
- `person_age`: the maximum is 144 years, which is impossible. We did not remove rows with the IQR rule because it would also remove many normal ages between 40 and 60, and we did not cap the ages at a percentile because that threshold is estimated from the data (it would have to be computed on the training set only) and it also modifies plausible ages. Instead, we use a fixed rule: only the **5 applicants older than 120 years** (two of 123 and three of 144) are considered errors, and these 5 applications are removed. All the other ages, up to 116, are kept, and no value is estimated from the data. Even so, the study is in practice about **young applicants**: the median age is 26, 75% of them are 30 or younger and only about 1% are above 48.
- `person_emp_exp`: the maximum is 125 years. Checked against the original age (`person_age - 16`), **no applicant has more experience than the age allows**. The impossible values are only those of the 5 applicants with an impossible age, which left the dataset with those applications. In the first version of the analysis we had flagged 169 rows, but that was an effect of capping the age before doing the check.
- `person_income` is very skewed (maximum of 5.6 million against a median of 67,048, once the 5 applications with an impossible age are removed; the original maximum of 7.2 million belonged to one of them). We kept the extreme values, because they are possible in real life, and we saw that a logarithmic scale makes the distribution much more symmetric.
- `loan_amnt` (maximum of 35,000, which looks like a limit set by the lender) and `loan_int_rate` (between 5.42% and 20%) did not need any change.
- `loan_percent_income` (between 0 and 0.66, consistent with `loan_amnt / person_income`), `credit_score` (between 390 and 792 after removing the 5 applications with an impossible age, all valid) and `cb_person_cred_hist_length` (between 2 and 30 years, never longer than `person_age - 16`) are also plausible and were kept. The frequency tables of the categorical variables show clean categories, with only one rare one (`OTHER` in `person_home_ownership`, 0.26%).

**Target and relationships between variables**

- `loan_status` is not balanced: 78% rejected and 22% approved. We need metrics that look at both classes, and we also test class weights.
- `previous_loan_defaults_on_file` is the most important variable (Cramér's V of 0.54). No applicant with a previous default is approved (0 out of 22,856), while 45.2% of the applicants without it are. So half of the dataset is easy, and the real difficulty is in the other half, where the classes are almost balanced.
- `person_gender` has very little association with the target (22.20% approved for men and 22.25% for women, Cramér's V of 0.001) and `person_education` almost none (Cramér's V of 0.007). The most related categorical variables after the previous defaults are `person_home_ownership` (0.26) and `loan_intent` (0.14).
- `person_age` and `person_emp_exp` carry almost the same information (correlation of 0.95), and `cb_person_cred_hist_length` is also very related to them (0.88 with the age). This matters for the models that do not like correlated variables.
- The two numeric variables most related to the target are `loan_percent_income` (correlation of 0.38) and `loan_int_rate` (0.33). Their effect is not a straight line: the approval rate jumps when the loan is 25% of the income (from 48% to 84-90% among applicants without previous defaults) and rises faster above an interest rate of 14%.
- `credit_score` looks useless on its own (correlation of -0.01), but among applicants without previous defaults it has a clear inverse relation with the target (-0.20), which is hidden by the previous defaults.
- The approval rate goes slightly down with the age and the experience, and approved applications have a lower median income and a higher interest rate and loan-to-income ratio. This is not what we would expect, so we keep in mind the meaning of `loan_status` (1 = approved, as described on Kaggle) in every conclusion.

**What the EDA decided for the modelling:** remove the 5 impossible ages, use a fixed housing reference group after splitting, exclude `loan_int_rate` from the models (possible leakage), evaluate also without previous defaults, and look at the variables that repeat each other. These decisions are explained in the next section.

## 5. Dataset partitioning and feature selection

### 5.1. Train/test split and cross-validation

We split the data once, at the beginning of the modelling phase, into **80% for training and 20% for testing** (35,996 and 8,999 applications), with a fixed random seed (42) so that everybody gets the same split. The split is **stratified by `loan_status`**, so that both parts keep the 22.2% of approved applications.

- We reserve the test rows for reporting. Hyperparameter selection, threshold optimisation and the ranking in notebook 07 use only training folds.
- For the hyperparameters and to compare the models we use **5-fold cross-validation inside the training set**, instead of a fixed validation set (for example 70/10/20). Every training row is used for validation once, and the result is the mean of five estimates, so it is more stable than one single validation set. Each fold has about 7,200 rows.
- The folds are **stratified by `loan_status` and by `previous_loan_defaults_on_file`**, so that every fold keeps the share of approved applications and the share of applicants with previous defaults. The notebook shows that a plain `KFold` would leave differences of more than one point between folds, and that our folds differ by 0.01 points at most.
- **The same folds are used for every model** (they are saved in the column `fold` of `data/processed/train.parquet`), so the differences between models are not caused by the split.
- Everything that is learned from the data (scaling, encoding and tuning) is done inside a pipeline, fitted only on the training part of each fold. If it used the validation fold, the model would be evaluated on data that had already influenced its preprocessing, and the results would be too optimistic (data leakage).

### 5.2. Variables that are not used

| Variable | Decision | Reason |
|---|---|---|
| `person_gender` | Excluded | It has no relation with the target (Cramér's V of 0.001). It is also a protected characteristic: using it to decide on a loan would be discriminatory and it is not allowed in many countries |
| `loan_int_rate` | Excluded from all the models | **Possible data leakage.** The interest rate is not information that the applicant brings: the lender sets it as a result of assessing the applicant (risk-based pricing), together with the decision to approve or reject. So it does not exist yet when a new application has to be decided, and using it would let the model learn part of the decision from a variable that already contains it, overestimating its performance. The data is consistent with this: it is the second most related numeric variable (0.33), it is almost unrelated to the other variables (at most 0.15), so its information cannot be rebuilt from what the applicant provides, and rejected applications also have a rate, which would not happen in a real approval process. In a first comparison, keeping it raised the ROC-AUC of the logistic regression among applicants without previous defaults from about 0.81 to 0.87, which shows how much a model would rely on it |
| `loan_percent_income` | Kept, but treated carefully | It is **derived from two other columns**: it is practically equal to `loan_amnt / person_income` (the largest difference is 0.005, which looks like rounding). It does not add new information, but it is the strongest numeric variable (0.38), with a jump in the approval rate at 0.25, and the ratio is easier for a model to use than the two variables separately. For linear models, we compare using the ratio alone with using the three variables, to avoid redundancy |
| `person_emp_exp` | Excluded from all the models | It is almost the same as `person_age` (correlation of 0.95) and has the same weak relation with the target. Linear models are sensitive to this redundancy (VIF of 11 for the experience and 14 for the age), and we want their coefficients to be interpretable. We keep `person_age`, the variable most related to the other two |
| `cb_person_cred_hist_length` | Excluded from all the models | It is also very related to the age (0.88) and to the experience (0.84), and its relation with the target is just as weak. Once it and the experience are dropped, every numeric variable has a VIF of at most 2.1 |
| `previous_loan_defaults_on_file` | Kept | It works as a strict rule (nobody with a previous default is approved). It is the main variable, and it is the reason why we also evaluate inside the group without previous defaults. It comes from the applicant's credit file, which the bank consults before deciding, so, unlike the interest rate, it is information available when the application arrives and it does not cause leakage |
| `person_home_ownership` | Fixed reference group | After splitting, we encode `OTHER` with `RENT`. We reserve explicit indicators for ownership and mortgage. This convention discards the distinction between the other two labels and uses no approval rates. |

### 5.3. Transformations and encoding

- **Categorical variables: dummy encoding** (one column per category except a reference one), the same for all the models. We compared it with one-hot in the logistic regression: the performance is the same, but with dummies the design matrix has no redundant columns and the coefficients can be read as the effect compared with a reference category. We do not use ordinal encoding, not even for education: every level gets its own coefficient and the data says whether there is an order. The reference categories are the most frequent ones (`RENT`, `EDUCATION`) or the normal situation (`No` previous defaults, `High School`).
- **Numeric variables:** standardised only for the models that need it (logistic regression and SVM). The tree-based models (CART, Random Forest and XGBoost) use the original units, because scaling does not change their splits.
- **Logarithm of `person_income`:** income is very skewed (skewness of 26). The logarithm raised the PR-AUC of the logistic regression from 0.804 to 0.814, more than the average of the two fold standard deviations (0.0055), so it is used in that model. Tree models are not affected by it, so they do not use it.
- **Ratio:** `loan_percent_income` (loan amount divided by income) is already in the dataset. It is the numeric variable most related to the target, with a jump in the approval rate at 0.25, and we keep it.
- **Aggregations and other new variables:** none. The dataset has one row per application and no identifier or date, so there is nothing to aggregate. We considered a binary variable `loan_percent_income >= 0.25` for the linear model, but the tree models find that jump on their own and we did not want a different set of variables for each model, so it is not added.
- **Dimensionality reduction (PCA):** not used. There is little redundancy left after dropping the correlated variables, and with enough components the performance is the same as without PCA, so we prefer to keep every coefficient tied to one variable.

### 5.4. What is trained on, and what is evaluated on

This is the most delicate point of the project, so we write it down for every step:

| Step | Trained on | Evaluated on | Notebook |
|---|---|---|---|
| Choice of encoding and PCA | The training part of each fold | The validation fold | `02` |
| Hyperparameter search | The training part of each fold (4/5 of the training set) | The validation fold (1/5 of the training set), PR-AUC | `02` to `06` |
| Decision threshold | A model trained on 4 folds, for each fold | Its predictions on the fold it did not see (out-of-fold) over the whole training set | `02` to `06` |
| Selection of the final model | The training part of each fold | Mean validation AP, then OOF cost if tied | `07` |
| **Final training** | **The whole training set (35,996 rows)** | - | `02` to `06` |
| **Final evaluation** | **All training rows** | **The 8,999 test applications with fixed thresholds** | `02` to `07` |

The validation results inform tuning, so they may be optimistic. The individual notebooks report test metrics and notebook 07 reproduces them after selecting a model from training data. The label patterns were also explored during the initial EDA. A fresh external sample would be needed for a fully independent assessment.

## 6. Models and hyperparameter selection

We train one notebook per model. All of them load the same split and folds with the shared code of `notebooks/loan_approval.py`, and calculate the same metrics, so the comparison is fair.

**Base model and candidates.** In notebook 02, section 4.1, the untuned logistic regression uses L2 regularisation, `C = 1`, income on its original scale and a threshold of 0.5. It achieves a mean validation AP of 0.804. The tables below show the tuned logistic regression with log income (section 4.2), `C = 0.1` and a threshold of 0.83. Its mean validation AP is 0.814. The candidates are models that can capture the non-linear effects found in the EDA, such as the jump at a loan-to-income ratio of 0.25: an SVM with a non-linear kernel, a single decision tree (CART), a Random Forest and XGBoost (boosted trees).

**Hyperparameter selection.** For every model we tune the hyperparameters with the **PR-AUC of the 5 shared folds**, and the best combination is retrained on the whole training set. The search method depends on the size of the search space and on how slow the model is:

- **Grid search** when the space is small enough to try every combination (logistic regression, SVM and CART).
- **Random search** for the Random Forest: its full grid has 7,200 combinations and each one trains hundreds of trees, so we try 48 random combinations, which explores every hyperparameter at the same time.
- **Bayesian optimisation** for XGBoost. We start with 20 random candidates and use a Gaussian process with expected improvement for the remaining 236. All 256 use the same five folds. We fix the seed at 42 and use two threads per XGBoost fit in both notebooks.

| Model | Notebook | Search | Combinations | Selected hyperparameters | PR-AUC, cross-validation |
|---|---|---|---|---|---|
| Logistic regression | `02_loan_logistic_regression.ipynb` | Grid | 48 | `C` = 0.1, L2, no class weights, log income | 0.814 |
| SVM | `03_loan_svm.ipynb` | Grid | 320 | RBF kernel, `C` = 10, `gamma` = 0.1, no class weights | 0.843 |
| CART | `04_loan_cart.ipynb` | Grid | 288 | Gini, no depth limit, `min_samples_leaf` = 20, `ccp_alpha` = 0.0001 | 0.862 |
| Random Forest | `05_loan_random_forest.ipynb` | Random | 48 of 7,200 | 500 trees, no depth limit, `min_samples_leaf` = 5, `max_features` = 0.8, entropy | 0.888 |
| XGBoost | `06_loan_xgboost.ipynb` | Bayesian | 256 | Trial 237, 1459 trees, depth 10, learning rate 0.03362. Full settings in `models/loan_xgboost_params.json` | 0.898 |

The selected hyperparameters of every model are saved in `models/` and the results of every combination are saved in `reports/`.

**What each search tried, and why.**

| Model | Hyperparameters and values | Why these values |
|---|---|---|
| Logistic regression | `C` from 0.0001 to 1,000 (eight powers of ten), `l1_ratio` of 0, 0.5 or 1, and class weights of none or balanced | The 48 combinations cover L2, elastic net and L1 with the saga solver. Setting `penalty="elasticnet"` explicitly lets the solver use all three values of `l1_ratio` in scikit-learn 1.6.1. |
| SVM | Linear kernel (`C`, 8 values), RBF kernel (`C`: 8 values, `gamma`: 9 values) and polynomial kernel (`C`, `gamma`, `degree` 2 or 3, `coef0` 0 or 1), each with and without class weights. 320 combinations | To see whether a non-linear boundary helps and which kernel is best. Separate dictionaries avoid testing parameters that a kernel ignores |
| CART | `criterion`: gini, entropy; `max_depth`: 3, 5, 7, 10, 15, none; `min_samples_leaf`: 1, 20, 50, 100; `ccp_alpha`: 0, 0.0001, 0.001; `class_weight`: none or balanced. 288 combinations | From a very simple tree to no limit. A minimum leaf size and pruning limit the tree better than a fixed depth |
| Random Forest | `n_estimators`: 100 to 500; `max_depth`: 5, 8, 12, 16, none; `min_samples_leaf`: 1 to 20; `max_features`: sqrt, 0.3, 0.5, 0.8; `criterion`; `class_weight`; `max_samples`. 48 random combinations of 7,200 | The number of trees curve flattens around 200 to 300. A random search explores all the hyperparameters at once, which is more efficient than a grid when only some of them matter |
| XGBoost | `n_estimators` 100 to 1,500; `max_depth` 2 to 10; `learning_rate` 0.01 to 0.3 (log); `min_child_weight` 1 to 30; `subsample` and `colsample_bytree` 0.5 to 1; `gamma` 0 to 10; `reg_alpha` 0 to 10; `reg_lambda` 0.01 to 100 (log); `scale_pos_weight` 1 to 3.5. 256 Bayesian trials | Ten hyperparameters and a model that takes longer to train: Bayesian optimisation uses the previous results to choose the next trial. Class weights go up to the approximate rejected/approved ratio (3.5) |

**Cross-validation of the five tuned models.** Notebook `07_loan_model_comparison.ipynb` reports the mean across the same five training folds. The number in parentheses is the standard deviation of AP across those five folds. We use `ddof=0` to describe the full set of fold scores, matching `std_ap` in the trial CSVs.

| Model | PR-AUC | ROC-AUC | ROC-AUC without previous defaults |
|---|---|---|---|
| Logistic regression | 0.8143 (0.0053) | 0.9368 | 0.8179 |
| SVM | 0.8434 (0.0062) | 0.9409 | 0.8319 |
| CART | 0.8617 (0.0060) | 0.9487 | 0.8524 |
| Random Forest | 0.8876 (0.0058) | 0.9592 | 0.8824 |
| XGBoost | 0.8983 (0.0070) | 0.9638 | 0.8955 |

**Selection on training data.** The first criterion is mean AP across the five validation folds. Lower cost at the model's own OOF threshold breaks an exact tie. A separate cost column makes the decision trade-off explicit.

| Model | Mean CV AP | OOF threshold | OOF recall | OOF cost |
|---|---:|---:|---:|---:|
| XGBoost | 0.89828 | 0.95 | 0.4434 | 0.12821 |
| Random Forest | 0.88762 | 0.93 | 0.4325 | 0.12813 |
| CART | 0.86169 | 0.96 | 0.4330 | 0.13151 |
| SVM | 0.84344 | 0.93 | 0.3404 | 0.15810 |
| Logistic regression | 0.81431 | 0.83 | 0.2424 | 0.18588 |

XGBoost ranks first on mean AP. Random Forest has the lowest OOF cost. Test results are excluded from both calculations.

Some things we saw while tuning:

- A decision tree with no limits memorises the training data (PR-AUC of 1.0 on training and 0.575 on validation). Limiting the leaf size and pruning lifts the validation PR-AUC to 0.862.
- The base Random Forest's training AP was 1.0000 against validation AP of 0.8776. Tuning reduced this gap from 0.1224 to 0.1006 (0.9882 training, 0.8876 validation). Some overfitting remains. The held-out AP of 0.8865 agrees closely with the validation estimate.
- In the logistic regression, tuning changes almost nothing (0.8138 to 0.8143): its limit is being linear, not its hyperparameters.
- Tuning XGBoost changed validation AP from 0.89299 to 0.89828 and the training–validation gap from 0.07637 to 0.05286.

## 7. Decision threshold

We minimise `(9 × false approvals + false rejections) / applications` over thresholds 0.01 to 0.99 in steps of 0.01. Each training row receives a score from a model fitted on the other four folds. The SVM uses sigmoid calibration with three inner folds for this step. The thresholds and OOF costs are in section 6.

A high threshold trades recall for fewer false approvals. Scores need not be calibrated probabilities. Each notebook checks how the threshold changes for ratios 1, 3, 5, 9 and 15. The ratio of 9 is an illustrative assumption.

## 8. Final evaluation and model comparison

We refit each model on 35,996 training applications and evaluate the fixed configurations on the same 8,999 test applications.

| Model | ROC-AUC | PR-AUC | Threshold | Precision | Recall | Wrong approvals | Wrong rejections | Cost per application |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.9347 | 0.8111 | 0.83 | 0.9721 | 0.2610 | 15 | 1,478 | 0.1792 |
| SVM | 0.9387 | 0.8416 | 0.93 | 0.9874 | 0.3535 | 9 | 1,293 | 0.1527 |
| CART | 0.9460 | 0.8542 | 0.96 | 0.9989 | 0.4405 | 1 | 1,119 | 0.1253 |
| Random Forest | 0.9584 | 0.8865 | 0.93 | 0.9977 | 0.4375 | 2 | 1,125 | 0.1270 |
| XGBoost | 0.9632 | 0.8983 | 0.95 | 0.9989 | 0.4555 | 1 | 1,089 | 0.1220 |

Notebook 07 checks the winning settings and per-fold AP against the trials CSVs, recomputes OOF thresholds and verifies the error counts and costs against the confusion matrices.

**Applicants without previous defaults** (the difficult half), with the same thresholds:

| Model | ROC-AUC | PR-AUC | Precision | Recall | Wrong approvals | Wrong rejections | Cost per application |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.8123 | 0.8112 | 0.9721 | 0.2610 | 15 | 1,478 | 0.3639 |
| SVM | 0.8255 | 0.8424 | 0.9874 | 0.3535 | 9 | 1,293 | 0.3100 |
| CART | 0.8445 | 0.8542 | 0.9989 | 0.4405 | 1 | 1,119 | 0.2545 |
| Random Forest | 0.8802 | 0.8865 | 0.9977 | 0.4375 | 2 | 1,125 | 0.2579 |
| XGBoost | 0.8941 | 0.8983 | 0.9989 | 0.4555 | 1 | 1,089 | 0.2477 |

**The same models with the default threshold of 0.5** (all the applicants), to see what the cost-based threshold changes:

| Model | Precision | Recall | Wrong approvals | Wrong rejections | Cost per application |
|---|---|---|---|---|---|
| Logistic regression | 0.7265 | 0.6815 | 513 | 637 | 0.5838 |
| SVM | 0.8034 | 0.6375 | 312 | 725 | 0.3926 |
| CART | 0.7988 | 0.6630 | 334 | 674 | 0.4089 |
| Random Forest | 0.8302 | 0.7015 | 287 | 597 | 0.3534 |
| XGBoost | 0.6864 | 0.8910 | 814 | 218 | 0.8383 |

Compare both tables to see how many false approvals the cost rule avoids and how many additional recorded approvals it misses.

### Paired bootstrap on the test applications

We resampled the same row indices for all models in each of 2,000 replicates. The table gives observed differences (XGBoost minus each alternative) and paired 95% percentile intervals. Higher AP and lower cost favour XGBoost. These are descriptive intervals conditional on the fitted models and thresholds, without multiplicity adjustment.

| Alternative | AP difference [95% interval] | Cost difference [95% interval] | Cost interpretation |
|---|---:|---:|---|
| Logistic regression | +0.08713 [+0.07660, +0.09785] | -0.05723 [-0.06612, -0.04845] | Favours XGBoost |
| SVM | +0.05665 [+0.04946, +0.06392] | -0.03067 [-0.03800, -0.02400] | Favours XGBoost |
| CART | +0.04413 [+0.03826, +0.05019] | -0.00333 [-0.00667, +0.00022] | Inconclusive |
| Random Forest | +0.01182 [+0.00838, +0.01528] | -0.00500 [-0.00911, -0.00122] | Favours XGBoost |

An interval containing zero leaves the direction uncertain. It does not establish a tie. The cost reflects both error types, with each false approval carrying a weight of nine.

**Selected model.** XGBoost was selected by mean validation AP. We refit the winning configuration from `models/loan_xgboost_params.json` on all training rows and applied its OOF threshold of 0.95. CART offers an interpretable alternative with 125 leaves. Notebook 06 includes the TreeSHAP analysis.

## 9. Conclusions

1. XGBoost achieves test ROC-AUC of 0.9632 and AP of 0.8983. The approval rate is 0.222, the reference precision for a random ranking.
2. Moving the threshold from 0.50 to 0.95 changes false approvals from 814 to 1 and false rejections from 218 to 1,089. Recall at the selected threshold is 45.55%.
3. Each score leads to either approval or rejection. Cost measures disagreement with recorded decisions under an assumed weight. Estimating financial losses would require repayment data and actual costs.
4. **The main variable is the history of defaults.** Nobody with a previous default is approved, so the real work of the models is in the other half of the applicants, where the classes are almost balanced and the ROC-AUC of the models goes from 0.81 to 0.89.
5. The tree ensembles have higher validation AP than the linear baseline. Their training scores can still overstate performance on new applications. Section 6 quantifies this gap.

**Limits.**

- The target is the recorded decision, so the model reproduces the criteria of whoever made those decisions (or of the process that generated the data); it does not tell us whether a client will repay the loan, and it cannot say whether using it would reduce losses. The EDA shows relations that go against what a bank would expect (a higher loan-to-income ratio and a higher interest rate mean more approvals), which fits a default label more than an approval label.
- The data is mostly synthetic and almost all the applicants are young, so the results are valid for this dataset and not necessarily for a real portfolio.
- The cost ratio of 9 to 1 is illustrative, calculated with the amounts of the dataset. With other costs the best threshold changes (see the sensitivity tables of the notebooks).
- We did not use `loan_int_rate` because it is set by the lender together with the decision. If the real process had the rate available before the decision, the models could use it and would perform better.
- `person_gender` is not used, for legal and ethical reasons. We have not studied whether the models treat other groups differently (for example, by age), and a real use would need that analysis.

**Possible next steps:** calibrate the probabilities of every model and compare the calibration, study the fairness of the decisions by group, and test the model with real data from a bank.

## 10. Repository and how to run it

```text
MACHINE-LEARNING/
|-- README.md
|-- requirements.txt
|-- data/
|   |-- raw/       (original loan_data.csv)
|   `-- processed/ (loan_data_prepared.csv, train.parquet, test.parquet)
|-- docs/          (instructions of the assignments)
|-- models/        (selected hyperparameters and threshold of every model, in JSON)
|-- reports/       (results of every hyperparameter combination, in CSV)
|-- presentation/  (slides with the business case)
`-- notebooks/
    |-- 00_loan_approval_eda.ipynb
    |-- 01_loan_preprocessing_split.ipynb
    |-- 02_loan_logistic_regression.ipynb
    |-- 03_loan_svm.ipynb
    |-- 04_loan_cart.ipynb
    |-- 05_loan_random_forest.ipynb
    |-- 06_loan_xgboost.ipynb
    |-- 07_loan_model_comparison.ipynb
    `-- loan_approval.py   (code shared by the notebooks 01 to 07)
```

| Notebook | What it does |
|---|---|
| `00_loan_approval_eda` | Business understanding, data understanding, cleaning and EDA with conclusions and actions. Exports `data/processed/loan_data_prepared.csv` |
| `01_loan_preprocessing_split` | Features to use, encoding, preprocessing pipeline, stratified train/test split and cross-validation folds. Saves `train.parquet` and `test.parquet` |
| `02` to `06` | One model each: base model or candidate, hyperparameter search, decision threshold and test evaluation. Each one saves its hyperparameters in `models/` and its trials in `reports/`. Each one compares its result only with the models before it |
| `07_loan_model_comparison` | Compares configurations on training folds, selects by mean AP with OOF cost as tie-breaker, then reports test metrics, confusion matrices and paired bootstrap intervals. Explains XGBoost and Random Forest with SHAP and outlines future steps |

The CSV files in `data/raw` and `data/processed` are included in version control (the `data` folder is left empty in the ZIP that we upload to Canvas). To run the project:

1. Select the regular Python 3 kernel (tested with Python 3.11). If dependencies are missing, install them into that interpreter with `python -m pip install -r requirements.txt`. The shared `N_JOBS = 2` controls parallel estimators and searches. XGBoost evaluates two folds at a time with two threads per fit.
2. Run `notebooks/00_loan_approval_eda.ipynb`. If `data/raw/loan_data.csv` is missing, it downloads the file from Kaggle.
3. Run `notebooks/01_loan_preprocessing_split.ipynb`. It saves the split and the folds in `data/processed/`.
4. With the saved JSONs and CSVs, run `07_loan_model_comparison.ipynb` directly to recompute the comparison. This refits the selected models without repeating their searches. To reproduce a search, run its notebook (`02` to `06`). Notebook 06 resumes its CSV. To repeat all 256 proposals from scratch, archive that CSV first.
5. If the input data, folds or search settings change, archive the affected results before running the relevant notebooks again. A new split requires all five model searches.

We use Git and GitHub: each member of the group works in their own branch, everybody makes commits, and the branches are merged into `main` with pull requests. `main` is the version we deliver.
