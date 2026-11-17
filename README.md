# Loan Approval Classification

**Course:** Machine Learning [P375] · CUNEF Universidad · Master in Data Science and AI
**Repository:** https://github.com/ignaciochurru10/MACHINE-LEARNING

## Authors

| Full name | CUNEF email |
|---|---|
| Ignacio de Churruca | ignacio.churruca@cunef.edu |
| Javier Martín | _javier.…@cunef.edu_ |
| Jaime _surname_ | _jaime.…@cunef.edu_ |

_(Full names and emails to be confirmed by each author before submission.)_

---

## 1. Business problem

Every lender must decide, for each loan application, whether to grant the loan. A wrong decision
is costly in both directions: approving a loan that will not be repaid creates a direct loss,
while rejecting a good applicant means lost interest income and a lost customer. Doing this by
hand is slow, expensive and inconsistent between analysts.

**Goal:** build a classification model that predicts whether a loan application will be
**approved or rejected** (`loan_status`) from the applicant's profile, the requested loan and the
applicant's credit history.

**Why it matters**
- **Speed and cost:** applications that the model scores with high confidence can be processed
  automatically, leaving analysts to review the borderline cases.
- **Consistency:** the same profile gets the same decision, which also helps with audits.
- **Transparency:** an interpretable model shows which factors drive decisions, which matters in
  a regulated activity that directly affects people.

**Shortcomings of existing approaches** _(to be reinforced with real references before submission)_
- Manual underwriting depends on individual judgement and does not scale.
- Fixed rule-based scorecards cannot capture interactions between variables (for example, the
  same loan amount is acceptable at one income level and risky at another).
- Machine learning models can capture these interactions, but they must be validated carefully
  and explained, since credit decisions can be unfair or discriminatory if they are not.

## 2. Data

| | |
|---|---|
| **Dataset** | Loan Approval Classification Dataset |
| **Source (link)** | Kaggle: https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data |
| **Also published at** | OpenML: https://api.openml.org/d/46434 (listed as CC BY 4.0). _Check the licence shown on the Kaggle page._ |
| **Derived from** | Kaggle "Credit Risk Dataset" (`laotse`): https://www.kaggle.com/datasets/laotse/credit-risk-dataset |
| **File** | `loan_data.csv` |
| **Size** | 45,000 rows × 14 columns (one row per application) |
| **Nature** | **Largely synthetic**: described as a synthetic version inspired by the original Credit Risk dataset, enlarged with SMOTENC |
| **Period, country, lender** | Not documented. The data contains no dates. |

> **The data is not included in this repository** (the `data/` folder is empty by design).
> Download `loan_data.csv` from the Kaggle link above, either manually into `data/` or with
> `kagglehub`, as done in the notebook.

### Variables

| Group | Variable | Description |
|---|---|---|
| Applicant | `person_age` | Age in years |
| | `person_gender` | Gender |
| | `person_education` | Highest education level |
| | `person_income` | Annual income |
| | `person_emp_exp` | Years of work experience |
| | `person_home_ownership` | RENT / MORTGAGE / OWN / OTHER |
| Loan | `loan_amnt` | Requested amount |
| | `loan_intent` | Purpose of the loan |
| | `loan_int_rate` | Interest rate (%) |
| | `loan_percent_income` | Loan amount divided by annual income |
| Credit history | `cb_person_cred_hist_length` | Length of credit history (years) |
| | `credit_score` | Credit score |
| | `previous_loan_defaults_on_file` | Previous defaults on file (Yes / No) |
| **Target** | `loan_status` | **1 = approved, 0 = rejected** (per the dataset's data dictionary; to be confirmed on the Kaggle page). 10,000 rows are 1 (22.2%) and 35,000 are 0 (77.8%) |

### Advantages
- Clean and easy to model: no missing values and no duplicated rows.
- Large enough (45,000 rows) for a proper train/validation/test split, cross-validation and
  hyperparameter tuning.
- A mix of numeric and categorical variables with a clear business meaning.
- An imbalanced target (22.2% positive), which makes the choice of evaluation metrics meaningful.

### Disadvantages and limitations
- **Synthetic data.** Conclusions describe the generated data, not real lending behaviour, and
  the lender, country and period are unknown.
- **Unrealistic patterns found in a first inspection:**
  - 50.8% of applicants have a previous default on file, and **none of them** is approved
    (0 of 22,858), which behaves like a hard rule.
  - `credit_score` is almost uncorrelated with the target (≈ -0.01), whereas in real lending it
    is one of the strongest predictors.
  - Approval rates rise with the interest rate and with the loan-to-income ratio, the opposite of
    what underwriting normally does. These patterns resemble default risk (the original dataset's
    target) more than approval, so the meaning of the target should be handled with care.
  - The class split is exactly 10,000 / 35,000, which suggests it was constructed.
- **Errors and outliers:** ages up to 144, up to 125 years of work experience, and incomes above
  7 million.
- **Possible leakage:** `loan_int_rate` is usually set after the decision is made, so it may not
  be a legitimate predictor (to be analysed in the EDA).
- No time variable, so temporal validation is not possible.

## 3. Scientific formulation

| | |
|---|---|
| **Learning type** | Supervised learning |
| **Task** | Binary classification |
| **Target** | `loan_status` (1 = approved, 0 = rejected) |
| **Feature vector** | The 13 remaining variables (applicant, loan and credit-history variables listed above), after cleaning, encoding of categorical variables and transformations, plus engineered features (for example log of income, loan amount ÷ income, experience ÷ age) |
| **Points to decide in the EDA** | Treatment of impossible ages and experience; treatment of the skewed income; whether to keep `loan_int_rate` and `loan_percent_income` as predictors |

**Evaluation (to be justified):** because the classes are imbalanced, accuracy alone is not
enough. The main metrics will be precision, recall and F1 of the positive class, ROC-AUC and the
confusion matrix, with a decision threshold chosen from the business cost of each type of error.

## 4. Technical approach

The project follows the **CRISP-DM** methodology seen in class:

1. **Business understanding:** problem, objective and success criteria (this README).
2. **Data understanding:** structure, variable meaning, descriptive statistics, quality problems.
3. **Data preparation:** missing and duplicated values, erroneous values, outliers, encoding,
   transformations and scaling, feature engineering.
4. **Modelling:** stratified train/validation/test split; base model (logistic regression) and
   candidates (decision tree, random forest, gradient boosting, Naive Bayes); hyperparameter
   tuning with cross-validation.
5. **Evaluation:** metrics on the test set, error analysis and interpretability.
6. **Deployment/conclusions:** recommendations and limitations.

The first assignment covers phases 1 to 3 (EDA); later assignments build on the same dataset.

## 5. Exploratory Data Analysis (work in progress)

Status of `notebooks/00_eda_loan_approval.ipynb`:

- **Structure:** 45,000 × 14; 8 numeric and 5 categorical predictors plus the target.
- **Missing values and duplicates:** none.
- **Erroneous values:** ages up to 144. Treated so far by winsorizing `person_age` at the 99th
  percentile (48 years). _The team should confirm whether capping is preferable to correcting
  or removing only the impossible values, because it also changes legitimate older applicants._
- **Still to do:** outliers in the remaining numeric variables, distributions and skewness,
  relationship of each variable with the target, correlations, leakage analysis, and a final
  table of conclusions and actions.
