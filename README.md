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
- **Result:** XGBoost is the best model (test ROC-AUC 0.963, PR-AUC 0.898). With the chosen threshold it makes 1 or 2 wrong approvals in 8,999 test applications (see section 8).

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
| The age rule | Ages above 120 years are impossible and those 5 applications are removed. We do not use a threshold estimated from the data, so there is no leakage |
| Work experience | It is checked against the original age (`person_age - 16`): no applicant has more experience than the age allows |
| Partition and excluded variables | Sections 4 and 5 explain the split and why each variable is kept or excluded |
| Library versions and notebook numbering | `requirements.txt` has the exact versions, and the notebooks are numbered in the order they must be run |

## 1. Business problem

Lending is one of the main businesses of a bank, and also one of its main risks. Every time someone asks for a loan, the bank has to decide whether to approve it or not. It is not an easy decision, because both mistakes cost money. If the bank approves a loan that is never paid back, it loses that money. If it rejects a client who would have paid without problems, it loses the interest and also the client.

Right now a lot of this work is still done by analysts reviewing each application by hand, or with fixed rules like "reject if income is below X". Doing it by hand is slow and two analysts can take different decisions for the same case. Fixed rules are faster, but they look at each variable on its own and miss combinations: a loan of 10,000 can be fine for someone with a high income and very risky for someone with a low one.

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

We use PR-AUC and not ROC-AUC to choose because, when most applications are rejected, ROC-AUC can look good even if the model is not good at finding the approved ones. We do not use F1 or accuracy to choose, because they depend on a threshold and they count both mistakes as equal, which is not true in this problem.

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
- `person_gender` has no relation with the target (22.2% approved for men and for women, Cramér's V of 0.001) and `person_education` almost none (Cramér's V of 0.007). The most related categorical variables after the previous defaults are `person_home_ownership` (0.26) and `loan_intent` (0.14).
- `person_age` and `person_emp_exp` carry almost the same information (correlation of 0.95), and `cb_person_cred_hist_length` is also very related to them (0.88 with the age). This matters for the models that do not like correlated variables.
- The two numeric variables most related to the target are `loan_percent_income` (correlation of 0.38) and `loan_int_rate` (0.33). Their effect is not a straight line: the approval rate jumps when the loan is 25% of the income (from 48% to 84-90% among applicants without previous defaults) and rises faster above an interest rate of 14%.
- `credit_score` looks useless on its own (correlation of -0.01), but among applicants without previous defaults it has a clear inverse relation with the target (-0.20), which is hidden by the previous defaults.
- The approval rate goes slightly down with the age and the experience, and approved applications have a lower median income and a higher interest rate and loan-to-income ratio. This is not what we would expect, so we keep in mind the meaning of `loan_status` (1 = approved, as described on Kaggle) in every conclusion.

**What the EDA decided for the modelling:** remove the 5 impossible ages, group `OTHER` in `person_home_ownership`, exclude `loan_int_rate` from the models (possible leakage), evaluate also without previous defaults, and look at the variables that repeat each other. These decisions are explained in the next section.

## 5. Dataset partitioning and feature selection

### 5.1. Train/test split and cross-validation

We split the data once, at the beginning of the modelling phase, into **80% for training and 20% for testing** (35,996 and 8,999 applications), with a fixed random seed (42) so that everybody gets the same split. The split is **stratified by `loan_status`**, so that both parts keep the 22.2% of approved applications.

- The **test set is used once**, at the end, to report the final result. No decision is taken with it: not the variables, the encoding, the hyperparameters or the threshold.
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
| `person_home_ownership` | Kept, grouping `OTHER` | `OTHER` has only 117 applications (0.26%), so it is grouped with `RENT`, the category with the most similar approval rate |

### 5.3. Transformations and encoding

- **Categorical variables: dummy encoding** (one column per category except a reference one), the same for all the models. We compared it with one-hot in the logistic regression: the performance is the same, but with dummies the design matrix has no redundant columns and the coefficients can be read as the effect compared with a reference category. We do not use ordinal encoding, not even for education: every level gets its own coefficient and the data says whether there is an order. The reference categories are the most frequent ones (`RENT`, `EDUCATION`) or the normal situation (`No` previous defaults, `High School`).
- **Numeric variables:** standardised only for the models that need it (logistic regression and SVM). The tree-based models (CART, Random Forest and XGBoost) use the original units, because scaling does not change their splits.
- **Logarithm of `person_income`:** income is very skewed (skewness of 26). The logarithm raised the PR-AUC of the logistic regression from 0.804 to 0.814, more than the standard deviation between folds (0.006), so it is used in that model. Tree models are not affected by it, so they do not use it.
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
| Cross-validation comparison of the models | The training part of each fold | The validation fold | `07` |
| **Final training** | **The whole training set (35,996 rows)** | - | `02` to `06` |
| **Final evaluation** | - | **The test set (8,999 rows), used once** | `02` to `07` |

The test set is never used to choose a variable, a hyperparameter or a threshold. The cross-validation results are a little optimistic, because the same folds chose the hyperparameters, and that is why the final result is the one of the test set.

## 6. Models and hyperparameter selection

We train one notebook per model. All of them load the same split and folds with the shared code of `notebooks/loan_approval.py`, and calculate the same metrics, so the comparison is fair.

**Base model and candidates.** The **base model** is the logistic regression with the default settings of scikit-learn (cross-validation PR-AUC of 0.804): it is simple, fast and interpretable, and it gives a reference to beat. It is **untuned**: `C = 1`, income on its original scale and the usual threshold of 0.5, evaluated on the validation folds (notebook `02`, section 4.1). The tables below show the logistic regression after tuning (log income, `C = 0.1` and its own threshold), so the base model is a lower reference than the "Logistic regression (base)" rows. The candidates are models that can capture the non-linear effects found in the EDA, such as the jump at a loan-to-income ratio of 0.25: an SVM with a non-linear kernel, a single decision tree (CART), a Random Forest and XGBoost (boosted trees).

**Hyperparameter selection.** For every model we tune the hyperparameters with the **PR-AUC of the 5 shared folds**, and the best combination is retrained on the whole training set. The search method depends on the size of the search space and on how slow the model is:

- **Grid search** when the space is small enough to try every combination (logistic regression, SVM and CART).
- **Random search** for the Random Forest: its full grid has 7,200 combinations and each one trains hundreds of trees, so we try 48 random combinations, which explores every hyperparameter at the same time.
- **Bayesian optimisation** (scikit-optimize) for XGBoost, which has 10 hyperparameters: 256 trials, where each new trial is chosen using the results of the previous ones.

| Model | Notebook | Search | Combinations | Selected hyperparameters | PR-AUC, cross-validation |
|---|---|---|---|---|---|
| Logistic regression | `02_loan_logistic_regression.ipynb` | Grid | 48 | `C` = 0.1, L2, no class weights, log income | 0.814 |
| SVM | `03_loan_svm.ipynb` | Grid | 320 | RBF kernel, `C` = 10, `gamma` = 0.1, no class weights | 0.843 |
| CART | `04_loan_cart.ipynb` | Grid | 288 | Gini, no depth limit, `min_samples_leaf` = 20, `ccp_alpha` = 0.0001 | 0.862 |
| Random Forest | `05_loan_random_forest.ipynb` | Random | 48 of 7,200 | 500 trees, no depth limit, `min_samples_leaf` = 5, `max_features` = 0.8, entropy | 0.888 |
| XGBoost | `06_loan_xgboost.ipynb` | Bayesian | 256 | 401 trees, depth 8, learning rate 0.069, and regularisation (see `models/loan_xgboost_params.json`) | 0.898 |

The selected hyperparameters of every model are saved in `models/` and the results of every combination are saved in `reports/`.

**What each search tried, and why.**

| Model | Hyperparameters and values | Why these values |
|---|---|---|
| Logistic regression | `C`: 0.0001 to 1,000 (8 values, log scale); `l1_ratio`: 0, 0.5, 1 (L2, mix, L1); `class_weight`: none or balanced. 48 combinations | `C` controls how much the coefficients are shrunk. The three penalties and the class weights are the usual options. The `saga` solver supports all of them |
| SVM | Linear kernel (`C`, 8 values), RBF kernel (`C`: 8 values, `gamma`: 9 values) and polynomial kernel (`C`, `gamma`, `degree` 2 or 3, `coef0` 0 or 1), each with and without class weights. 320 combinations | To see whether a non-linear boundary helps and which kernel is best. Separate dictionaries avoid testing parameters that a kernel ignores |
| CART | `criterion`: gini, entropy; `max_depth`: 3, 5, 7, 10, 15, none; `min_samples_leaf`: 1, 20, 50, 100; `ccp_alpha`: 0, 0.0001, 0.001; `class_weight`: none or balanced. 288 combinations | From a very simple tree to no limit. A minimum leaf size and pruning limit the tree better than a fixed depth |
| Random Forest | `n_estimators`: 100 to 500; `max_depth`: 5, 8, 12, 16, none; `min_samples_leaf`: 1 to 20; `max_features`: sqrt, 0.3, 0.5, 0.8; `criterion`; `class_weight`; `max_samples`. 48 random combinations of 7,200 | The number of trees curve flattens around 200 to 300. A random search explores all the hyperparameters at once, which is more efficient than a grid when only some of them matter |
| XGBoost | `n_estimators` 100 to 1,500; `max_depth` 2 to 10; `learning_rate` 0.01 to 0.3 (log); `min_child_weight` 1 to 30; `subsample` and `colsample_bytree` 0.5 to 1; `gamma` 0 to 10; `reg_alpha` 0 to 10; `reg_lambda` 0.01 to 100 (log); `scale_pos_weight` 1 to 3.5. 256 Bayesian trials | Ten hyperparameters and a model that takes longer to train: Bayesian optimisation uses the previous results to choose the next trial. Class weights go up to the approximate rejected/approved ratio (3.5) |

**Base model against candidates, in cross-validation.** The same 5 folds of the training set, the five tuned models (mean of the folds, with the standard deviation between folds in brackets). The notebook `07_loan_model_comparison.ipynb` calculates this table:

| Model | PR-AUC | ROC-AUC | ROC-AUC without previous defaults |
|---|---|---|---|
| Logistic regression (base) | 0.814 (0.006) | 0.937 | 0.818 |
| SVM | 0.843 (0.007) | 0.941 | 0.832 |
| CART | 0.862 (0.007) | 0.949 | 0.852 |
| Random Forest | 0.888 (0.006) | 0.959 | 0.882 |
| XGBoost | 0.897 (0.007) | 0.963 | 0.894 |

Each model beats the previous one in all the 5 folds. XGBoost has 0.897 here and 0.898 in the table above, because XGBoost does not give exactly the same result on every computer.

Some things we saw while tuning:

- A decision tree with no limits memorises the training data (PR-AUC of 1.0 on training and 0.575 on validation). Limiting the leaf size and pruning lifts the validation PR-AUC to 0.862.
- The Random Forest fits the training data perfectly too, but averaging 500 different trees gives a much better validation result than one tree. More than about 200 trees hardly improves it.
- In the logistic regression, tuning changes almost nothing (0.8138 to 0.8143): its limit is being linear, not its hyperparameters.
- XGBoost improves a little over its default settings (0.893 to 0.898) and the gap between training and validation shrinks by a third.

## 7. Decision threshold

A model gives a probability, and the threshold turns it into approve or reject. With 0.5 both mistakes count the same, and we have said that they do not. So for every model we choose the threshold that **minimises the cost** `(9 x wrong approvals + wrong rejections) / applications`, using **out-of-fold predictions of the training set** (each row predicted by a model that did not see it), never the test set. The thresholds are 0.83 for the logistic regression, 0.93 for the SVM (calibrated with a sigmoid, because its scores are not probabilities), 0.96 for CART, 0.93 for the Random Forest and 0.92 for XGBoost.

All of them are high: with a ratio of 9 to 1, the model only approves when it is almost sure. The notebooks also show how the threshold changes with other cost ratios (1, 3, 5, 9 and 15). With a ratio of 1 the best threshold is close to 0.5, and as wrong approvals become more expensive it goes up. This matters because the costs of section 1 are only illustrative.

## 8. Final evaluation and model comparison

Every final model is trained on the whole training set and applied **once** to the test set (8,999 applications), with the threshold of section 7. These are the results for all the applicants:

| Model | ROC-AUC | PR-AUC | Threshold | Precision | Recall | Wrong approvals | Wrong rejections | Cost per application |
|---|---|---|---|---|---|---|---|---|
| Logistic regression (base) | 0.935 | 0.811 | 0.83 | 0.972 | 0.261 | 15 | 1,478 | 0.179 |
| SVM | 0.939 | 0.842 | 0.93 | 0.987 | 0.354 | 9 | 1,293 | 0.153 |
| CART | 0.946 | 0.854 | 0.96 | 0.999 | 0.440 | 1 | 1,119 | 0.125 |
| Random Forest | 0.958 | 0.886 | 0.93 | 0.998 | 0.438 | 2 | 1,125 | 0.127 |
| **XGBoost** | **0.963** | **0.898** | 0.92 | 0.998 | **0.465** | 2 | **1,071** | **0.121** |

These are the values printed in each model notebook. The notebook `07_loan_model_comparison.ipynb` rebuilds the five final models from the saved hyperparameters and thresholds, checks that they reproduce these results (differences below 0.001 in PR-AUC), and does the comparison below. XGBoost is not exactly reproducible between computers: in notebook 07 the same model gives 1 wrong approval and 1,077 wrong rejections instead of 2 and 1,071 (the cost stays at 0.121), and a cross-validation PR-AUC of 0.897 instead of 0.898. The conclusions do not change.

**Applicants without previous defaults** (the difficult half), with the same thresholds:

| Model | ROC-AUC | PR-AUC | Precision | Recall | Wrong approvals | Wrong rejections | Cost per application |
|---|---|---|---|---|---|---|---|
| Logistic regression (base) | 0.812 | 0.811 | 0.972 | 0.261 | 15 | 1,478 | 0.364 |
| SVM | 0.826 | 0.842 | 0.987 | 0.354 | 9 | 1,293 | 0.310 |
| CART | 0.845 | 0.854 | 0.999 | 0.440 | 1 | 1,119 | 0.255 |
| Random Forest | 0.880 | 0.886 | 0.998 | 0.438 | 2 | 1,125 | 0.258 |
| **XGBoost** | **0.894** | **0.898** | 0.998 | **0.465** | 2 | **1,071** | **0.246** |

**The same models with the default threshold of 0.5** (all the applicants), to see what the cost-based threshold changes:

| Model | Precision | Recall | Wrong approvals | Wrong rejections | Cost per application |
|---|---|---|---|---|---|
| Logistic regression | 0.727 | 0.682 | 513 | 637 | 0.584 |
| SVM | 0.803 | 0.638 | 312 | 725 | 0.393 |
| CART | 0.799 | 0.663 | 334 | 674 | 0.409 |
| Random Forest | 0.830 | 0.702 | 287 | 597 | 0.353 |
| XGBoost | 0.777 | 0.797 | 457 | 406 | 0.502 |

With 0.5 the models find more of the approved applications (recall of 0.64 to 0.80), but they make between 287 and 513 wrong approvals, and the cost per application is about 3 to 4 times higher. The cost-based threshold trades some recall for almost no wrong approvals.

What the table says:

- **The test results are close to the cross-validation results** for every model (for example, 0.898 PR-AUC in the test set against 0.898 in cross-validation for XGBoost, and 0.886 against 0.888 for the Random Forest), so the tuning did not overfit the validation folds.
- **The ranking of the models is clear**: logistic regression < SVM < CART < Random Forest < XGBoost, in ROC-AUC and PR-AUC. The nonlinear models are better because the approval rate does not change in a straight line (for example, it jumps at a loan-to-income ratio of 0.25), and the ensembles of trees are better than one tree because averaging many trees reduces the variance.
- **The order is the same in every fold.** In cross-validation each model beats the previous one in 5 of 5 folds. In a paired bootstrap of the test set (2,000 resamples), the PR-AUC differences between neighbouring models are real: for example, XGBoost beats the Random Forest by +0.011 (95% interval from +0.007 to +0.015) in 100% of the resamples.
- **At the chosen thresholds, the three tree-based models are similar in cost** (0.121 to 0.127). That cost depends on only 1 or 2 wrong approvals (each one counts 9), and the bootstrap shows that the cost differences among XGBoost, the Random Forest and CART are **not significant**. So we do not choose the model because of its cost, but because of its ranking quality.

**Final training and evaluation of the selected model.** XGBoost is trained on the whole training set (35,996 rows) with the hyperparameters of `models/loan_xgboost_params.json` (401 trees, `max_depth` 8, `learning_rate` 0.069, `min_child_weight` 4, `subsample` 0.98, `colsample_bytree` 0.50, `gamma` 0.48, `reg_alpha` 2.10, `reg_lambda` 0.049 and `scale_pos_weight` 1.5), and it is evaluated once on the test set (8,999 rows) with the threshold of 0.92. The test result is the same as in cross-validation (PR-AUC of 0.898 in both).

**Selected model: XGBoost.** It has the best ROC-AUC and PR-AUC (in all the folds and in the bootstrap), the highest recall at a precision of 0.998, and a cost that is the lowest or equal to the lowest. Its price is that it is hard to explain (401 trees). If a bank needed decisions that can be explained one by one, CART would be the alternative: almost the same cost, 1 wrong approval and 125 readable rules, but a lower PR-AUC (0.854). The details and the checks are in `notebooks/07_loan_model_comparison.ipynb`. The logistic regression is easy to explain, but it is clearly worse. The models that we interpreted agree on the main variables: previous defaults first, then the loan-to-income ratio, income and home ownership (the logistic regression, CART and the Random Forest, in their notebooks; the XGBoost notebook has a TreeSHAP plot).

## 9. Conclusions

1. **The problem can be learned well from the application data.** The best model reaches a ROC-AUC of 0.963 and a PR-AUC of 0.898 on data it has never seen, against 0.222 for a model with no skill (the share of approved applications).
2. **The threshold matters as much as the model.** At 0.5, XGBoost makes 457 wrong approvals in the test set. At 0.92, which is chosen with the 9 to 1 cost ratio, it makes 2, at the price of more wrong rejections (1,071 against 406). The model approves about 10% of all applicants (21% of those without previous defaults) and finds 46% of the approved applications, with almost no wrong approvals.
3. **How a bank could use it:** to approve automatically the applications that the model is sure about, and to send the rest to an analyst. That keeps wrong approvals very low, and it speeds up the easy cases. It does not replace the analyst for the doubtful ones: more than half of the approved applications are left for review.
4. **The main variable is the history of defaults.** Nobody with a previous default is approved, so the real work of the models is in the other half of the applicants, where the classes are almost balanced and the ROC-AUC of the models goes from 0.81 to 0.89.
5. **The simple models are worse because the effects are not linear**, and the more flexible the model, the better the result. We did not see signs of overfitting in any model once it was tuned.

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
| `07_loan_model_comparison` | Rebuilds the five final models from the saved configurations, checks that the results can be reproduced, compares them (cross-validation, test set, curves and a bootstrap of the test set), and chooses the final model |

The CSV files in `data/raw` and `data/processed` are included in version control (the `data` folder is left empty in the ZIP that we upload to Canvas). To run the project:

1. Create an environment and install the libraries with `pip install -r requirements.txt`.
2. Run `notebooks/00_loan_approval_eda.ipynb`. If `data/raw/loan_data.csv` is missing, it downloads the file from Kaggle.
3. Run `notebooks/01_loan_preprocessing_split.ipynb`. It saves the split and the folds in `data/processed/`.
4. Run the model notebooks `02` to `06` in any order, and then `07_loan_model_comparison.ipynb`, which needs the saved files of all of them (it takes about 10 minutes). Each one loads the saved split with `load_splits()`, so every model is trained, tuned and tested on exactly the same rows and folds. The searches of the SVM, the Random Forest and XGBoost take several minutes. The last section of the SVM and XGBoost notebooks reads the saved configuration without repeating the search.
5. If the EDA cleaning steps change, run the EDA and then the preprocessing notebook again, and then the models.

We use Git and GitHub: each member of the group works in their own branch, everybody makes commits, and the branches are merged into `main` with pull requests. `main` is the version we deliver.
