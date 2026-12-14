# Loan approval classification

Machine Learning

Repository: https://github.com/ignaciochurru10/MACHINE-LEARNING

This repository contains our group work for the first continuous-assessment assignment of Machine Learning. In this assignment we choose a real problem and a dataset, we formulate the problem in machine learning terms and we do an exploratory data analysis (EDA) to understand the data. The next assignments will use the same dataset and the same problem, and they will be based on classification models.

## Authors

- Ignacio de Churruca de Carlos - ignacio.churruca@cunef.edu
- Javier Martín San Antonio - j.martinsanantonio@cunef.edu
- Jaime Méndez Rodríguez de Tembleque - jaime.mendez@cunef.edu

## 1. Business problem

Lending is one of the main businesses of a bank, and also one of its main risks. Every time someone asks for a loan, the bank has to decide whether to approve it or not. It is not an easy decision, because both mistakes cost money. If the bank approves a loan that is never paid back, it loses that money. If it rejects a client who would have paid without problems, it loses the interest and also the client.

Right now a lot of this work is still done by analysts reviewing each application by hand, or with fixed rules like "reject if income is below X". Doing it by hand is slow and two analysts can take different decisions for the same case. Fixed rules are faster, but they look at each variable on its own and miss combinations: a loan of 10,000 can be fine for someone with a high income and very risky for someone with a low one.

What we want to do is build a model that predicts, from the information in the application, whether a loan will be approved or rejected. It could be used to speed up the easy cases and leave the doubtful ones to a person, to take decisions in a more consistent way, and to give an answer to the client much faster.

**What the model does, and what it does not do.** The target of the dataset is the recorded decision (`loan_status`: 1 = approved, 0 = rejected). So the model learns to **reproduce the decisions that are recorded in the data**. It does **not** predict whether a client will repay the loan, and with this dataset we cannot say whether using it would reduce losses or increase profit. The EDA gives a reason to be careful with the meaning of the target: approved applications have a higher interest rate and a higher loan-to-income ratio, and a lower median income, which is the opposite of what we would expect from a bank that approves the safest clients. This is typical of a default label, and the dataset is a synthetic extension of the Credit Risk Dataset. We take the documentation at its word (1 = approved), but we keep this limit in mind in every conclusion. The same caveat is in section 1 of the notebook.

**What the two mistakes would cost.** The dataset has no column with costs, so we cannot measure them. What we can do is show the order of magnitude with the amounts of the dataset itself (these figures are illustrative, not real costs of a bank):

- The average loan is **$9,583** (the median is $8,000) and the average interest rate is **11.0%**. In one year, the interest of an average loan is about **$1,055**.
- Approving a loan that is not paid back can lose a large part of the amount lent (up to $9,583 for an average loan, before any recovery). Rejecting a good client loses, at most, the interest that the loan would have produced (about $1,055 a year). In this example one wrong approval is as expensive as about **9 wrong rejections**.
- The 10,000 approved applications of the dataset add up to **$108.6 million** in loans, so even a small improvement in the quality of the decisions matters.

This is the reason why we will not judge the models with accuracy alone. Since the two mistakes do not cost the same, in the modelling phase we will look at precision and recall of each class, and we will choose the decision threshold with an explicit cost ratio like the one above, and we will show how the result changes when the ratio changes.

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
- It is well suited to the classification models of the next assignments.

**Disadvantages**

- It is mostly synthetic data, so what we learn is about the generated data and not about real clients of a bank. The page does not say which bank, which country or which years the data comes from.
- It has some wrong values (for example, ages of 144 years), which we treat in the EDA.
- Most applicants are young, so the conclusions are mainly valid for young clients (see section 5).

## 3. Formulation of the problem

This is a supervised learning problem, and more exactly a binary classification problem.

- **Target:** `loan_status` (1 = approved, 0 = rejected).
- **Feature vector:** the other 13 variables of the dataset (the 6 of the applicant, the 4 of the loan and the 3 of the credit history listed above), once they have been cleaned and transformed. For example, the categorical ones will have to be encoded and the numeric ones scaled when the model needs it.

**Train/test partition.** We will split the data once, at the beginning of the modelling phase, into **80% for training and 20% for testing** (35,996 and 8,999 applications, once the 5 applications with an impossible age are removed), with a fixed random seed so that everybody gets the same split. The split is **stratified by `loan_status`**, so that both parts keep the 22.2% of approved applications. The test set is not used to take any decision: the choice of variables, the encoding, the scaling, the resampling and the tuning of the hyperparameters are fitted on the training set only (the last one with cross-validation inside it), and the test set is used once at the end to report the final result. We also report the result separately for the applicants without previous defaults, which is the difficult half of the problem.

**What we exclude or treat in a special way, and why.** The only wrong values are the 5 impossible ages (above 120 years) and the work experience that depends on them. The EDA **removes these 5 applications**, so the prepared dataset has 44,995 rows, no missing values, and no imputation is needed. A record with an impossible age cannot be trusted, and 5 rows out of 45,000 (0.011%, all of them rejected) are too few to change anything. Removing them does not cause **data leakage**, because the rule that identifies them (age above 120) is fixed and does not learn anything from the data. Everything that *is* learned from the data (the scaling, the encoding and the tuning) is fitted inside a pipeline on the training data only (in cross-validation, on the training part of each fold), because if it used the test set or the validation fold, the model would be evaluated on data that has already influenced its preprocessing, and the results would be too optimistic. About the variables:

| Variable | Decision | Reason |
|---|---|---|
| `person_gender` | Excluded | It has no relation with the target (Cramér's V of 0.001). It is also a protected characteristic: using it to decide on a loan would be discriminatory and it is not allowed in many countries |
| `loan_int_rate` | Excluded from all the models | **Possible data leakage.** The interest rate is not information that the applicant brings: the lender sets it as a result of assessing the applicant (risk-based pricing), together with the decision to approve or reject. So it does not exist yet when a new application has to be decided, and using it would let the model learn part of the decision from a variable that already contains it, overestimating its performance. The data is consistent with this: it is the second most related numeric variable (0.33), it is almost unrelated to the other variables (at most 0.15), so its information cannot be rebuilt from what the applicant provides, and rejected applications also have a rate, which would not happen in a real approval process. In a first comparison, keeping it raised the ROC-AUC of the logistic regression among applicants without previous defaults from about 0.81 to 0.87, which shows how much a model would rely on it |
| `loan_percent_income` | Kept, but treated carefully | It is **derived from two other columns**: it is practically equal to `loan_amnt / person_income` (the largest difference is 0.005, which looks like rounding). It does not add new information, but it is the strongest numeric variable (0.38), with a jump in the approval rate at 0.25, and the ratio is easier for a model to use than the two variables separately. For linear models, we compare using the ratio alone with using the three variables, to avoid redundancy |
| `person_emp_exp` | Excluded from all the models | It is almost the same as `person_age` (correlation of 0.95) and has the same weak relation with the target. Linear models are sensitive to this redundancy (VIF of 11 for the experience and 14 for the age), and we want their coefficients to be interpretable. We keep `person_age`, the variable most related to the other two |
| `cb_person_cred_hist_length` | Excluded from all the models | It is also very related to the age (0.88) and to the experience (0.84), and its relation with the target is just as weak. Once it and the experience are dropped, every numeric variable has a VIF of at most 2.1 |
| `previous_loan_defaults_on_file` | Kept | It works as a strict rule (nobody with a previous default is approved). It is the main variable, and it is the reason why we also evaluate inside the group without previous defaults. It comes from the applicant's credit file, which the bank consults before deciding, so, unlike the interest rate, it is information available when the application arrives and it does not cause leakage |
| `person_home_ownership` | Kept, grouping `OTHER` | `OTHER` has only 117 applications (0.26%), so it is grouped with another category |

## 4. Technical approach

We follow the CRISP-DM methodology that we saw in class, which has six phases: business understanding, data understanding, data preparation, modelling, evaluation and deployment. In this first assignment we work on the first three, which means understanding the problem (this README) and doing the exploratory data analysis in the notebook.

In the analysis we check the types of the variables and their distributions, look for missing, duplicated and wrong values, and detect and treat outliers. For each problem we find, we explain what we decided to do and why. We work in Python (pandas, matplotlib and seaborn) in Jupyter notebooks, and we share the work with Git and GitHub, each one in a branch.

For the next assignments we will use classification models. Since the target is not balanced, we will not evaluate them with accuracy alone: we will also look at precision, recall and the area under the ROC curve, and we will check the models inside the group of applicants without previous defaults, which is the difficult one (see below).

## 5. Exploratory data analysis: what we have found

The whole analysis is in `notebooks/00_loan_approval_eda.ipynb`, with the explanation of every decision. This is a summary.

**Quality of the data**

- There are no missing values and no duplicated rows, and the categorical variables have a small number of clean categories.
- `person_age`: the maximum is 144 years, which is impossible. We did not remove rows with the IQR rule because it would also remove many normal ages between 40 and 60, and we did not cap the ages at a percentile because that threshold is estimated from the data (it would have to be computed on the training set only) and it also modifies plausible ages. Instead, we use a fixed rule: only the **5 applicants older than 120 years** (two of 123 and three of 144) are considered errors, and these 5 applications are removed. All the other ages, up to 116, are kept, and no value is estimated from the data. Even so, the study is in practice about **young applicants**: the median age is 26, 75% of them are 30 or younger and only about 1% are above 48.
- `person_emp_exp`: the maximum is 125 years. Checked against the original age (`person_age - 16`), **no applicant has more experience than the age allows**. The impossible values are only those of the 5 applicants with an impossible age, which left the dataset with those applications. In the first version of the analysis we had flagged 169 rows, but that was an effect of capping the age before doing the check.
- `person_income` is very skewed (maximum of 5.6 million against a median of 67,048, once the 5 applications with an impossible age are removed; the original maximum of 7.2 million belonged to one of them). We kept the extreme values, because they are possible in real life, and we saw that a logarithmic scale makes the distribution much more symmetric.
- `loan_amnt` (maximum of 35,000, which looks like a limit set by the lender) and `loan_int_rate` (between 5.42% and 20%) did not need any change.
- `loan_percent_income` (between 0 and 0.66, consistent with `loan_amnt / person_income`), `credit_score` (between 390 and 792 after removing the 5 applications with an impossible age, all valid) and `cb_person_cred_hist_length` (between 2 and 30 years, never longer than `person_age - 16`) are also plausible and were kept. The frequency tables of the categorical variables show clean categories, with only one rare one (`OTHER` in `person_home_ownership`, 0.26%).

**Target and relationships between variables**

- `loan_status` is not balanced: 78% rejected and 22% approved. We will need class weights, resampling or the right metrics.
- `previous_loan_defaults_on_file` is the most important variable (Cramér's V of 0.54). No applicant with a previous default is approved (0 out of 22,856), while 45.2% of the applicants without it are. So half of the dataset is easy, and the real difficulty is in the other half, where the classes are almost balanced.
- `person_gender` has no relation with the target (22.2% approved for men and for women, Cramér's V of 0.001) and `person_education` almost none (Cramér's V of 0.007). The most related categorical variables after the previous defaults are `person_home_ownership` (0.26) and `loan_intent` (0.14).
- `person_age` and `person_emp_exp` carry almost the same information (correlation of 0.95), and `cb_person_cred_hist_length` is also very related to them (0.88 with the age). This matters for the models that do not like correlated variables.
- The two numeric variables most related to the target are `loan_percent_income` (correlation of 0.38) and `loan_int_rate` (0.33). Their effect is not a straight line: the approval rate jumps when the loan is 25% of the income (from 48% to 84-90% among applicants without previous defaults) and rises faster above an interest rate of 14%.
- `credit_score` looks useless on its own (correlation of -0.01), but among applicants without previous defaults it has a clear inverse relation with the target (-0.20), which is hidden by the previous defaults.
- The approval rate goes slightly down with the age and the experience, and approved applications have a lower median income and a higher interest rate and loan-to-income ratio. This is not what we would expect, so the meaning of `loan_status` (1 = approved, as described on Kaggle) will be checked carefully before interpreting any model.

**Actions for the next assignments**

- Exclude `loan_int_rate` from the models, because it is set by the lender together with the decision (possible data leakage, see section 3).
- Encode all the categorical variables with one-hot or dummies (no ordinal encoding), and scale the numeric ones when the model needs it. Check whether dimensionality reduction (PCA) is needed. Both questions are answered with the logistic regression in `notebooks/02_loan_logistic_regression.ipynb` (sections 1 and 2) and apply to all the models: **dummies** (same performance as one-hot, but interpretable coefficients) and **no PCA** (the difference in performance is small, so we choose not to use it to keep the model interpretable).
- Deal with the class imbalance and evaluate also inside the group without previous defaults.
- Tune the hyperparameters of each model with PR-AUC as the metric and the same cross-validation folds. We consider three search methods (grid search, random search and Bayesian optimisation with scikit-optimize) and use one or another depending on the model: grid search for small search spaces, and random search or Bayesian optimisation when there are many hyperparameters or each model is slow to train.
- Group the rare category `OTHER` of `person_home_ownership`.
- Decide which variables to keep once we start modelling, following the table of section 3.

## 6. The notebook

`notebooks/00_loan_approval_eda.ipynb` is written in English and follows the CRISP-DM phases:

1. **Business understanding:** the problem and what the bank wants to achieve.
2. **Data understanding:** how the data is loaded, a table that explains every variable, and the descriptive statistics.
3. **Data preparation:** the check of missing and duplicated values, and the analysis of the variables one by one, with the treatment of outliers and wrong values: age, income, work experience, loan amount and interest rate, loan-to-income ratio, credit score, credit history length, frequency tables of the categorical variables and the target. Then the correlations between numeric variables, the association between categorical variables (Cramér's V) and a detailed study of the relationship of the main variables with the target, each one with a hypothesis written before looking at the data.
4. **Conclusions and actions:** a table with what we found and did for each variable, the main conclusions and the actions for the next stages.
5. **Export:** the prepared dataset is saved to `data/processed/loan_data_prepared.csv`.

For every decision the notebook explains what was seen, what options there were and why one was chosen. The three of us worked on it, each one in our own branch, and the final version is in `main`.

## 7. Repository and how to run it

```text
MACHINE-LEARNING/
|-- README.md
|-- requirements.txt
|-- data/
|   |-- raw/       (original loan_data.csv)
|   `-- processed/ (loan_data_prepared.csv, train.parquet, test.parquet)
|-- docs/
`-- notebooks/
    |-- 00_loan_approval_eda.ipynb
    |-- 01_loan_preprocessing_split.ipynb
    |-- 02_loan_logistic_regression.ipynb
    `-- loan_approval.py   (code shared by the notebooks 01, 02, ...)
```

The CSV files in `data/raw` and `data/processed` are included in version control (the `data` folder is left empty in the ZIP that we upload to Canvas). `data/raw` stores the unchanged original data and `data/processed` stores the dataset prepared by the EDA. To run the project:

1. Create an environment and install the libraries with `pip install -r requirements.txt`.
2. Run `notebooks/00_loan_approval_eda.ipynb`. If `data/raw/loan_data.csv` is missing, it downloads the file from Kaggle. The last cell exports `data/processed/loan_data_prepared.csv`, without the 5 applications with an impossible age (44,995 rows and no missing values).
3. Run `notebooks/01_loan_preprocessing_split.ipynb`. It loads the prepared CSV directly, without running the EDA or its plots, explains the features, the encoding, the preprocessing pipeline and the cross-validation folds, and saves the stratified train/test split to `data/processed/train.parquet` (with the validation fold of each row in the column `fold`) and `data/processed/test.parquet`.
4. Run the model notebooks, one per architecture, starting with `notebooks/02_loan_logistic_regression.ipynb`. Each one loads the saved split with `load_splits()`, so every model is trained, tuned and tested on exactly the same rows and folds. The shared code (lists of variables, preprocessing pipeline, metrics, evaluation and cost of the threshold) is in `notebooks/loan_approval.py`.
5. After changing the EDA cleaning steps, run the EDA and then the preprocessing notebook again to refresh the prepared CSV and the split.

The prepared CSV retains categorical values and the target. Encoding, scaling and resampling must be fitted on training data in the modelling workflow. No statistic estimated from the data is used in the EDA, so the prepared CSV can be split without leakage; the 5 applications with an impossible age are removed with a fixed rule (age above 120), which does not cause leakage either.

We use Git and GitHub: each member of the group works in their own branch, everybody makes commits, and the branches are merged into `main`, which is the version we deliver.
