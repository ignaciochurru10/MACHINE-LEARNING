# Loan approval classification

Machine Learning (P375) - Final assignment

Repository: https://github.com/ignaciochurru10/MACHINE-LEARNING

We study how well five classifiers reproduce recorded loan decisions. The [final assignment](docs/2.%20ML%20%5BP375%5D.%20Final%20Assignment.pdf) asks us to justify the full modelling process. This document follows that process from the business question to the limits of the final result. The version for assessment is on `main`.

## Authors

- Ignacio de Churruca de Carlos - ignacio.churruca@cunef.edu
- Javier Martín San Antonio - j.martinsanantonio@cunef.edu
- Jaime Méndez Rodríguez de Tembleque - jaime.mendez@cunef.edu

## Summary

**XGBoost led all five validation folds**, with mean average precision (AP) of **0.89828**. Random Forest reached 0.88762 and the untuned logistic baseline reached 0.8039. We chose the algorithm on those validation folds.

**The decision rule is deliberately selective.** With a threshold of 0.95, XGBoost predicted 912 approvals among 8,999 test applications. Of those predictions, 911 matched the recorded label. It also missed 1,089 of the 2,000 recorded approvals. These counts explain how 99.89% precision can coexist with 45.55% recall.

**Scope.** The data contain approval labels and no repayment outcomes. We study agreement with those labels under an assumed error cost. The results cannot establish profitability or creditworthiness.

[Data split](#5-dataset-partitioning-and-feature-selection) · [Validation results](#6-models-and-hyperparameter-selection) · [Decision threshold](#7-decision-threshold) · [Test results](#8-final-evaluation-and-model-comparison) · [Conclusions](#9-conclusions) · [Run the project](#10-repository-and-how-to-run-it)

## What the assignment asks for, and where it is

| Requirement (`docs/2. ML [P375]. Final Assignment.pdf`) | Where |
|---|---|
| Problem, data and technical approach | Sections 1, 2 and 3 |
| Corrected first assignment (with the instructor's corrections) | Section "Corrections to the first assignment" and section 4 (EDA) |
| Specific approach, metrics and why | Section 3 |
| Dataset partitioning, justified | Section 5.1 |
| Feature engineering: transformations (logs, ratios, aggregations) and feature selection | Sections 5.2 and 5.3 |
| Base model and candidate algorithms, compared and justified | Section 6, [baseline in 02](notebooks/02_loan_logistic_regression.ipynb) and [selection in 07](notebooks/07_loan_model_comparison.ipynb) |
| Hyperparameter selection, with techniques and justification | Section 6 |
| Final training and evaluation, with what is trained and evaluated on | Sections 5.4, 7 and 8 |
| Final conclusions | Section 9 |
| Jupyter notebooks, one per stage | Section 10 |
| Authors and repository path | Top of this file |

## Corrections to the first assignment

The first assignment is part of this one. We corrected every comment of the instructor:

| Comment | What we did |
|---|---|
| Recorded decisions and unknown error costs | Section 1 motivates an illustrative 9 to 1 cost ratio. Section 7 shows how changing it changes the decision rule. |
| The EDA needed to be extended and to end in conclusions and actions | The EDA notebook was extended, and its last section has a table with what we found and did for each variable |
| The age rule | We use 120 years as a fixed plausibility limit. This excludes five applications without estimating a cutoff on the sample. |
| Work experience | It is checked against the original age (`person_age - 16`): no applicant has more experience than the age allows |
| Partition and excluded variables | Sections 4 and 5 explain the split and why each variable is kept or excluded |
| Library versions and notebook numbering | `requirements.txt` has the exact versions, and the notebooks are numbered in the order they must be run |

## 1. Business problem

Can information available at application time help us reproduce the approval decisions recorded in the dataset? We give every application a score and predict one of two labels. The exercise has no third outcome for manual review.

We follow the dataset description and interpret `loan_status = 1` as a recorded approval. The exploratory analysis raises a question about this interpretation. Applications labelled approved tend to have higher interest rates and higher loan-to-income ratios. The dataset includes synthetic observations, and we cannot identify the original decision process from these patterns. Verifying the label definition would be essential before applying the model elsewhere.

### What counts as an error?

| Prediction | Recorded label | Interpretation in this project | Illustrative weight |
|---|---|---|---:|
| Approve | Rejected | False approval (FP) | 9 |
| Reject | Approved | False rejection (FN) | 1 |
| Matches the recorded decision | Same as prediction | Agreement | 0 |

A false approval means disagreement with a recorded rejection. We do not know whether that applicant would have repaid the loan. Likewise, a false rejection does not establish that the bank lost a profitable customer.

**Why use nine?** As a scale illustration, the mean loan is about USD 9,583 and the mean annual rate is about 11%. One year of simple interest on that example is roughly USD 1,055. The principal is about nine times that amount. This comparison motivates one scenario for asymmetric errors. It omits recovery, duration, funding costs and repayment behaviour. Our score therefore counts weighted disagreements per application, in abstract units. Section 7 also considers four other weights.

## 2. Data

We use the [Loan Approval Classification Dataset](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data), a synthetic extension of the [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset). The original `loan_data.csv` contains 45,000 applications and 14 columns. The fixed age check removes five rows before splitting, leaving 44,995 applications.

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

**What the sample supports.** Numeric and categorical predictors allow us to compare a linear model, a kernel classifier and tree-based methods on the same applications. There are no missing values or duplicate rows. The minority class comprises about 22% of applications, so the choice of metric matters.

**Where the sample is limited.** Most applicants are young, some ages are implausible and the source includes synthetic records. We have no application dates, lending institution or borrower identifiers with which to construct a future-period or borrower-level evaluation. The row split estimates performance within this particular dataset.

## 3. Formulation of the problem

This is a supervised learning problem, and more exactly a **binary classification** problem.

- **Target:** `loan_status` (1 = approved, 0 = rejected).
- **Feature vector:** 9 variables of the application: 5 numeric (`person_age`, `person_income`, `loan_amnt`, `loan_percent_income`, `credit_score`) and 4 categorical (`person_education`, `loan_intent`, `person_home_ownership`, `previous_loan_defaults_on_file`). The other 4 predictors of the dataset (`person_gender`, `person_emp_exp`, `cb_person_cred_hist_length` and `loan_int_rate`) are not used (section 5).

**From scores to labels.** Each pipeline produces a score for class 1. Ranking by that score lets us ask which model brings recorded approvals to the top. A threshold then turns the ranking into a decision. A score of 0.95 should only be interpreted as a 95% chance of approval if calibration has been established.

**Why we use several metrics.** Predicting rejection for every application would be about 77.8% accurate while recovering none of the approvals. The first two metrics assess ranking. The other four depend on the threshold.

| Metric | What it tells us | How we use it |
|---|---|---|
| **Average precision (AP)** | Precision weighted by the increase in recall as the threshold falls | Tune and rank candidates. False positives near the top of the ranking reduce precision. |
| ROC-AUC | How often a randomly chosen positive outranks a negative, with half credit for ties | Assess separation overall and within the subgroup without defaults |
| Precision | Share of predicted approvals that match recorded approvals | Measure agreement among positive predictions |
| Recall | Share of recorded approvals recovered | Quantify how many positive cases the rule misses |
| F1 | Harmonic mean of precision and recall | Summarise the two without an explicit error cost |
| Accuracy | Share of all predictions that match the label | Compare with the majority-class reference |

The tables use **PR-AUC** as shorthand for the AP returned by `average_precision_score`. We calculate AP separately within each fold and average the five results. We use AP because the project prioritises ranking recorded approvals over a range of possible thresholds. An exact tie is resolved by the lower out-of-fold (OOF) cost. A project with a binding error budget could instead select by cost from the outset.

We report results overall and among applicants without previous defaults. The second group is a subset of the first. All recorded approvals are in that subset, so its approval rate is much higher and its random-ranking precision baseline also changes.

**Decision metric.** We count false approvals (FP) and false rejections (FN) after applying the threshold. In the main scenario, cost per application is `(9 × FP + FN) / n`. The denominator is the number of applications in the group being evaluated.

## 4. Exploratory data analysis

[Notebook 00](notebooks/00_loan_approval_eda.ipynb) examines the full dataset, including label patterns, before splitting. The findings below motivate the modelling choices and subgroup analysis. They describe this sample and cannot establish how future applicants will be assessed.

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

- The training set supplies all folds used to fit transformations, tune models, select thresholds and rank algorithms. The five individual notebooks report test metrics on the same held-out rows. The comparison notebook repeats that reporting after computing the validation ranking.
- For the hyperparameters and to compare the models we use **5-fold cross-validation inside the training set**, instead of a fixed validation set (for example 70/10/20). Every training row is used for validation once, and the result is the mean of five estimates, so it is more stable than one single validation set. Each fold has about 7,200 rows.
- The folds are **stratified by `loan_status` and by `previous_loan_defaults_on_file`**, so that every fold keeps the share of approved applications and the share of applicants with previous defaults. The notebook shows that a plain `KFold` would leave differences of more than one point between folds, and that our folds differ by 0.01 points at most.
- **The same folds are used for every model** (they are saved in the column `fold` of `data/processed/train.parquet`), so the differences between models are not caused by the split.
- Within each fold, the pipeline fits its encoder and any scaler using the four training portions. The validation portion is transformed with those fitted values. The search then uses validation scores to choose settings. This distinction matters because the winning settings have benefited from those scores.

### 5.2. Variables that are not used

| Variable | Decision | Reason |
|---|---|---|
| `person_gender` | Excluded | We exclude this sensitive attribute. Other variables may still carry related information. A separate audit would be needed to assess group disparities. |
| `loan_int_rate` | Excluded | The lender may determine the rate during underwriting. The data do not establish that the rate was available before the decision. Excluding it avoids relying on potentially later information. |
| `loan_percent_income` | Kept | This rounded ratio is consistent with `loan_amnt / person_income` within 0.005. Giving the ratio directly to the models makes a nonlinear relationship available even to the linear classifier. We retain both components, so their individual contributions require care. |
| `person_emp_exp` | Excluded from all the models | It is almost the same as `person_age` (correlation of 0.95) and has the same weak relation with the target. Linear models are sensitive to this redundancy (VIF of 11 for the experience and 14 for the age), and we want their coefficients to be interpretable. We keep `person_age`, the variable most related to the other two |
| `cb_person_cred_hist_length` | Excluded from all the models | It is also very related to the age (0.88) and to the experience (0.84), and its relation with the target is just as weak. Once it and the experience are dropped, every numeric variable has a VIF of at most 2.1 |
| `previous_loan_defaults_on_file` | Kept | We assume the credit history predates the application. No applicant with a previous default has a recorded approval in this sample. Its timing and construction need verification before external use. |
| `person_home_ownership` | Fixed reference group | After splitting, we encode `OTHER` with `RENT`. We reserve explicit indicators for ownership and mortgage. This convention discards the distinction between the other two labels and uses no approval rates. |

### 5.3. Transformations and encoding

- **Categorical variables: dummy encoding** (one column per category except a reference one), the same for all the models. We compared it with one-hot in the logistic regression: the performance is the same, but with dummies the design matrix has no redundant columns and the coefficients can be read as the effect compared with a reference category. We do not use ordinal encoding, not even for education: every level gets its own coefficient and the data says whether there is an order. The reference categories are the most frequent ones (`RENT`, `EDUCATION`) or the normal situation (`No` previous defaults, `High School`).
- **Numeric variables:** standardised only for the models that need it (logistic regression and SVM). The tree-based models (CART, Random Forest and XGBoost) use the original units, because scaling does not change their splits.
- **Logarithm of `person_income`:** income is very skewed (skewness of 26). The logarithm raised the PR-AUC of the logistic regression from 0.804 to 0.814, more than the average of the two fold standard deviations (0.0055), so it is used in that model. Tree models are not affected by it, so they do not use it.
- **Ratio:** `loan_percent_income` (loan amount divided by income) is already in the dataset. It is the numeric variable most related to the target, with a jump in the approval rate at 0.25, and we keep it.
- **Aggregations and other new variables:** none. The dataset has one row per application and no identifier or date, so there is nothing to aggregate. We considered a binary variable `loan_percent_income >= 0.25` for the linear model, but the tree models find that jump on their own and we did not want a different set of variables for each model, so it is not added.
- **Dimensionality reduction (PCA):** not used. There is little redundancy left after dropping the correlated variables, and with enough components the performance is the same as without PCA, so we prefer to keep every coefficient tied to one variable.

### 5.4. What is trained on, and what is evaluated on

In each validation round, four folds supply the fitting rows and the fifth supplies the scores. Each training application receives exactly one OOF prediction for a fixed configuration. We pool those scores when counting errors. For AP we average the five within-fold rankings, since comparing scores across separate fits can change the ranking.

| Step | Trained on | Evaluated on | Notebook |
|---|---|---|---|
| Choice of encoding and PCA | The training part of each fold | The validation fold | `02` |
| Hyperparameter search | The training part of each fold (4/5 of the training set) | The validation fold (1/5 of the training set), PR-AUC | `02` to `06` |
| Decision threshold | A model trained on 4 folds, for each fold | Its predictions on the fold it did not see (out-of-fold) over the whole training set | `02` to `06` |
| Selection of the final model | The training part of each fold | Mean validation AP, then OOF cost if tied | `07` |
| Refit the fixed pipelines | All 35,996 training applications | No further optimisation | `02` to `07` |
| Report the selected model and supplementary diagnostics | No fitting on test | 8,999 test applications, with the thresholds fixed | `02` to `07` |

**What is independent here?** No test metric enters the programmed selection rule. However, the same folds informed tuning, and the original EDA and subsequent test reports exposed the team to the label patterns. Thus the validation results can be optimistic, and the shared test describes this split. Running notebook 07 again does not produce a new evaluation sample. A fully independent assessment would require previously unseen data.

## 6. Models and hyperparameter selection

### 6.1. Start with a simple benchmark

[Notebook 02, section 4.1](notebooks/02_loan_logistic_regression.ipynb) fits logistic regression with `C = 1`, L2 regularisation, no class weighting and income on its original scale. On the five validation folds this gives **mean AP 0.8039**. This untuned benchmark is distinct from the tuned logistic regression in the tables below.

An SVM tests whether a curved boundary helps. CART expresses combinations of features through individual splits. Random Forest averages many trees to reduce sensitivity to any single sample. XGBoost adds trees sequentially to improve the current score. All use the same nine predictors, rows and folds through [the shared module](notebooks/loan_approval.py).

### 6.2. Search within each model family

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

### 6.3. Compare the selected configurations on validation folds

[Notebook 07, section 2](notebooks/07_loan_model_comparison.ipynb) reports the mean across the five validation folds. The number in parentheses is the standard deviation of AP across the five folds (`ddof=0`), matching `std_ap` in the trial CSVs. It describes variation across folds, rather than a confidence interval.

| Model | PR-AUC | ROC-AUC | ROC-AUC without previous defaults |
|---|---|---|---|
| Logistic regression | 0.8143 (0.0053) | 0.9368 | 0.8179 |
| SVM | 0.8434 (0.0062) | 0.9409 | 0.8319 |
| CART | 0.8617 (0.0060) | 0.9487 | 0.8524 |
| Random Forest | 0.8876 (0.0058) | 0.9592 | 0.8824 |
| XGBoost | 0.8983 (0.0070) | 0.9638 | 0.8955 |

**Selection on the validation folds.** The first criterion is mean AP across the five validation folds. Lower cost at the model's own OOF threshold breaks an exact tie. A separate cost column makes the decision trade-off explicit.

| Model | Mean CV AP | OOF threshold | OOF recall | OOF cost |
|---|---:|---:|---:|---:|
| XGBoost | 0.89828 | 0.95 | 0.4434 | 0.12821 |
| Random Forest | 0.88762 | 0.93 | 0.4325 | 0.12813 |
| CART | 0.86169 | 0.96 | 0.4330 | 0.13151 |
| SVM | 0.84344 | 0.93 | 0.3404 | 0.15810 |
| Logistic regression | 0.81431 | 0.83 | 0.2424 | 0.18588 |

**Decision.** XGBoost has the highest AP in every validation fold. Its mean exceeds Random Forest's by 0.01066. The tie-breaker is never needed. Random Forest has the lowest OOF cost on the tested threshold grid. The two facts address different objectives.

### 6.4. What changed during tuning?

- **Logistic regression.** Using log income raises mean validation AP from 0.8039 to 0.8138. Tuning adds only 0.0005. The representation of income mattered more than the penalty search.
- **SVM.** The best linear kernel reaches 0.8033. The polynomial and RBF kernels reach 0.8404 and 0.8434. This comparison suggests that nonlinear structure matters.
- **CART.** An unrestricted tree achieves training AP of 1.000 and validation AP of 0.575. Larger leaves and pruning lift validation AP to 0.8617. The selected tree has 125 leaves.
- **Random Forest.** Tuning raises validation AP from 0.8776 to 0.8876 and reduces the training minus validation gap from 0.1224 to 0.1006. Some overfitting remains.
- **XGBoost.** Tuning raises validation AP from 0.89299 to 0.89828. The gap falls from 0.07637 to 0.05286. Trial 237 leads the search, although the 256 trials share the same validation folds.

## 7. Decision threshold

For each selected configuration, we evaluate thresholds from 0.01 to 0.99 in steps of 0.01 using OOF scores from the 35,996 training applications. We take the first threshold that minimises the weighted cost on this grid. The SVM fits its sigmoid calibration using three inner folds within each outer training partition. Its final refit uses the five saved folds for calibration.

**Why is the XGBoost threshold so high?** A false approval counts nine times as much as a false rejection in the main scenario. The model also gives the positive class a training weight of three, which can shift the score scale. The threshold is chosen empirically. [Notebook 06, section 5](notebooks/06_loan_xgboost.ipynb) shows how the preferred operating point changes when the error weights change.

| Weight per false approval, with one per false rejection | 1 | 3 | 5 | 9 | 15 |
|---|---:|---:|---:|---:|---:|
| XGBoost threshold at minimum OOF cost | 0.70 | 0.88 | 0.89 | **0.95** | 0.96 |

**How close are the two ensembles?** At their respective thresholds, XGBoost makes 18 false approvals and misses 4,453 approvals out of fold. Random Forest makes 8 and misses 4,540. XGBoost recovers 87 more approvals but adds 10 false approvals. Those extra errors carry 90 units of cost, leaving a difference of just **three units** over the entire training set.

The result depends on the sample, weights and threshold grid. It would be misleading to claim that either ensemble reliably minimises future costs on the strength of this difference. The AP criterion selects XGBoost for ranking, and the 9 to 1 scenario determines its operating point.

## 8. Final evaluation and model comparison

### 8.1. Primary result for the selected XGBoost model

We refit the [winning configuration](models/loan_xgboost_params.json) on all 35,996 training applications. Applying the fixed 0.95 threshold gives the following counts on the 8,999 test applications.

| Recorded decision | Predicted rejection | Predicted approval | Total |
|---|---:|---:|---:|
| Rejected | 6,998 | 1 | 6,999 |
| Approved | 1,089 | 911 | 2,000 |
| Total | 8,087 | 912 | 8,999 |

**Precision and recall have different denominators.** Among predicted approvals, 911 of 912 match the recorded decision (99.89% precision). Among recorded approvals, 911 of 2,000 are recovered (45.55% recall). The weighted cost is `(9 × 1 + 1,089) / 8,999 = 0.12201` units per application.

**Ranking quality.** Test AP is 0.898281 and mean validation AP is 0.898277. Both round to 0.89828. Their agreement on this split is encouraging. The gap between training and validation in section 6.4 still warrants caution.

### 8.2. Supplementary results for all five fixed models

The individual notebooks reported the same test sample. We retain the scores, confusion matrices and curves for transparency. They describe the behaviour of the fitted rules. Notebook 07 assigns `FINAL` in section 2 using validation AP and the OOF tie-breaker, before computing the test tables below. No row in these tables determines the choice.

<details>
<summary>Show the five models at their own thresholds, in the subgroup and at 0.50</summary>

**All applicants at each model's selected threshold**

| Model | ROC-AUC | PR-AUC | Threshold | Precision | Recall | Wrong approvals | Wrong rejections | Cost per application |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.9347 | 0.8111 | 0.83 | 0.9721 | 0.2610 | 15 | 1,478 | 0.1792 |
| SVM | 0.9387 | 0.8416 | 0.93 | 0.9874 | 0.3535 | 9 | 1,293 | 0.1527 |
| CART | 0.9460 | 0.8542 | 0.96 | 0.9989 | 0.4405 | 1 | 1,119 | 0.1253 |
| Random Forest | 0.9584 | 0.8865 | 0.93 | 0.9977 | 0.4375 | 2 | 1,125 | 0.1270 |
| XGBoost | 0.9632 | 0.8983 | 0.95 | 0.9989 | 0.4555 | 1 | 1,089 | 0.1220 |

The comparison notebook checks each winning configuration, its five fold scores, mean AP and standard deviation against the trial files. It also recomputes each OOF threshold and checks the ten test confusion matrices against the reported costs.

**Applicants without previous defaults at the same thresholds**

| Model | ROC-AUC | PR-AUC | Precision | Recall | Wrong approvals | Wrong rejections | Cost per application |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.8123 | 0.8112 | 0.9721 | 0.2610 | 15 | 1,478 | 0.3639 |
| SVM | 0.8255 | 0.8424 | 0.9874 | 0.3535 | 9 | 1,293 | 0.3100 |
| CART | 0.8445 | 0.8542 | 0.9989 | 0.4405 | 1 | 1,119 | 0.2545 |
| Random Forest | 0.8802 | 0.8865 | 0.9977 | 0.4375 | 2 | 1,125 | 0.2579 |
| XGBoost | 0.8941 | 0.8983 | 0.9989 | 0.4555 | 1 | 1,089 | 0.2477 |

**All applicants at the common reference threshold of 0.50**

| Model | Precision | Recall | Wrong approvals | Wrong rejections | Cost per application |
|---|---|---|---|---|---|
| Logistic regression | 0.7265 | 0.6815 | 513 | 637 | 0.5838 |
| SVM | 0.8034 | 0.6375 | 312 | 725 | 0.3926 |
| CART | 0.7988 | 0.6630 | 334 | 674 | 0.4089 |
| Random Forest | 0.8302 | 0.7015 | 287 | 597 | 0.3534 |
| XGBoost | 0.6864 | 0.8910 | 814 | 218 | 0.8383 |

</details>

**Why the subgroup matters.** The 4,567 test applicants with a previous default all have recorded rejections. At the selected thresholds the models also reject all of them. Excluding them leaves exactly the same errors among 4,432 applications. For XGBoost the cost per application therefore rises from 0.1220 to 0.2477. Its ROC-AUC falls from 0.9632 to 0.8941, exposing a harder ranking task. The reference precision for random ranking rises from 22.2% to 45.1%.

### 8.3. How much do the observed differences vary?

We draw 2,000 bootstrap samples of the 8,999 test applications with replacement. Each replicate uses the same rows for all five models. This preserves the pairing when we subtract each alternative's AP and cost from XGBoost's. A positive AP difference or a negative cost difference points towards XGBoost on these rows.

These descriptive 95% percentile intervals condition on the fitted models and thresholds. They omit variation from retraining, tuning and selection, and have no adjustment for multiple comparisons. They are supplementary to the validation decision in section 6.

| Alternative | AP difference [95% interval] | Cost difference [95% interval] |
|---|---:|---:|
| Logistic regression | +0.08713 [+0.07660, +0.09785] | -0.05723 [-0.06612, -0.04845] |
| SVM | +0.05665 [+0.04946, +0.06392] | -0.03067 [-0.03800, -0.02400] |
| CART | +0.04413 [+0.03826, +0.05019] | -0.00333 [-0.00667, +0.00022] |
| Random Forest | +0.01182 [+0.00838, +0.01528] | -0.00500 [-0.00911, -0.00122] |

The cost difference relative to Random Forest is negative on test, whereas the narrow advantage on the validation folds went to Random Forest. Sampling variation in the two types of error can change this ordering. The cost interval against CART includes zero, leaving its direction uncertain. That result cannot establish equivalence.

### 8.4. What moves the model scores?

[Notebook 07, section 7](notebooks/07_loan_model_comparison.ipynb) explains the same 300 test applications for the two leaders in validation. For each application we add the signed SHAP contributions of the dummy columns belonging to one variable. We then average their absolute sizes across applications. A variable can be important even when it raises some scores and lowers others.

Previous defaults have the largest mean absolute contribution for both models. Income ranks second for XGBoost and the loan-to-income ratio ranks second for Random Forest. XGBoost uses 64 training applications as its reference, while Random Forest uses the distribution along its tree paths. The rankings are easier to compare than exact magnitudes. The separate plot in notebook 06 uses log-odds and individual encoded columns.

One example shows why the threshold matters. XGBoost scores the application at 94.57%, below its 95% threshold. Random Forest scores it at 95.15%, above its 93% threshold. At a common threshold of 93% both would approve. The example was chosen to illustrate disagreement. Its frequency cannot be inferred from that case.

## 9. Conclusions

### What we would choose and why

For the stated objective of ranking recorded approvals, **we select XGBoost**. On the common validation folds its mean AP improves by about 0.094 over untuned logistic regression and 0.011 over Random Forest. The individual experiments help explain that progression. Transforming income improves the linear model, a nonlinear SVM captures additional structure, and restricting the tree makes it much less prone to memorising the training data. The two ensembles achieve the strongest validation rankings.

A different objective could lead to a different decision. Random Forest achieves the lowest OOF cost on the tested grid, by three weighted units. CART offers an inspectable decision path for an individual application. Neither consideration overrules the ranking criterion used here.

### What the selected threshold sacrifices

The selected rule predicts approval for about one in ten applications. Compared with 0.50, the 0.95 threshold avoids **813 false approvals** and creates **871 additional false rejections** on test. Accuracy falls from 88.53% to 87.89%. Weighted cost falls from 0.83832 to 0.12201 because a false approval carries nine times the weight. Those results are consistent. The two measures value the same errors differently.

Missing 54.45% of recorded approvals is a substantial limitation if coverage matters. A stakeholder requiring minimum recall would need to define that requirement before tuning. We could then compare feasible operating points on the validation folds and evaluate the frozen rule on fresh data.

### What the evidence supports

The models reproduce strong patterns in this partly synthetic sample. In particular, none of the 22,856 applicants with a previous default has a recorded approval. Performance within the remaining group gives a more demanding check. The sharp change around a loan-to-income ratio of 25% also merits investigation. A SHAP contribution describes how the fitted score is assembled. It cannot establish that increasing a loan request would increase the chance of approval.

The same folds supported many tuning decisions, the initial exploration covered the full dataset, and the team saw test results for several models. Repeated evaluation on these rows cannot measure how the complete selection process will perform elsewhere. Actual financial impact remains unknown because there are no repayment outcomes, recoveries or observed error costs.

### What to investigate next

1. **Check the source data.** Verify the label definition, feature timestamps and generation rules. Repeat validation without the prior-default indicator to measure how much the ranking depends on it.
2. **Measure stability.** Use nested cross-validation to repeat the search and threshold choice within each outer training fold. Test sensitivity to threshold spacing alongside the cost ratios already studied.
3. **Check calibration and group errors.** Compare out-of-fold reliability curves and Brier scores. Report group-specific errors with sample sizes and uncertainty. Excluding gender alone cannot establish equal treatment.
4. **Validate externally.** Freeze preprocessing, settings and threshold before evaluating a new cohort. Record repayment and loss information separately if the objective changes to financial risk.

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
| `02` to `06` | Establish the baseline in 02, tune each family on the validation folds and choose its OOF threshold. Save settings and trials, then describe its fixed test results. |
| `07_loan_model_comparison` | Verify the saved configurations and select by mean validation AP in section 2. Report test diagnostics in sections 3 to 5, the selected rule in section 6 and SHAP explanations in section 7. Sections 8 and 9 cover conclusions and future work. |

### Reproduce the results

Use the same Python 3.11 interpreter for the notebooks and the dependencies. From the repository root, run `python -m pip install -r requirements.txt`. The shared `N_JOBS = 2` controls parallel estimators and searches. During the XGBoost search, two folds can run concurrently with two threads per fit.

**To inspect the submitted results**, open [notebook 07](notebooks/07_loan_model_comparison.ipynb) with its saved outputs. The files in `models/` store parameters, decision thresholds and the cost ratio. The CSVs in `reports/` contain the trials. The JSON files contain no fitted estimators.

**To reproduce the comparison**, use the saved `train.parquet` and `test.parquet` files and run notebook 07 from the top. It refits the winning configuration from each family for validation and reporting. It does not repeat the hyperparameter searches.

**To rebuild the data or repeat a search**, follow these steps.

1. If the data folder is empty, run [notebook 00](notebooks/00_loan_approval_eda.ipynb). It downloads the dataset from Kaggle if the raw file is missing and exports a prepared CSV.
2. Run [notebook 01](notebooks/01_loan_preprocessing_split.ipynb) to regenerate the two Parquet files and the validation fold assignments.
3. Run notebooks 02 to 06 to repeat the searches, then run 07. XGBoost resumes its saved CSV. Archive that CSV before starting a fresh search. If the data or folds change, archive the previous configurations and trials and rerun all five searches.

We use Git and GitHub: each member of the group works in their own branch, everybody makes commits, and the branches are merged into `main` with pull requests. `main` is the version we deliver.
