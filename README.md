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
- **Feature vector:** the other 13 variables of the dataset (the 6 of the applicant, the 4 of the loan and the 3 of the credit history listed above), once they have been cleaned and transformed. For example, the categorical ones will have to be encoded and the numeric ones scaled when the model needs it. Some of these variables may be removed later if they do not help.

## 4. Technical approach

We follow the CRISP-DM methodology that we saw in class, which has six phases: business understanding, data understanding, data preparation, modelling, evaluation and deployment. In this first assignment we work on the first three, which means understanding the problem (this README) and doing the exploratory data analysis in the notebook.

In the analysis we check the types of the variables and their distributions, look for missing, duplicated and wrong values, and detect and treat outliers. For each problem we find, we explain what we decided to do and why. We work in Python (pandas, matplotlib and seaborn) in Jupyter notebooks, and we share the work with Git and GitHub, each one in a branch.

For the next assignments we will use classification models. Since the target is not balanced, we will not evaluate them with accuracy alone: we will also look at precision, recall and the area under the ROC curve, and we will check the models inside the group of applicants without previous defaults, which is the difficult one (see below).

## 5. Exploratory data analysis: what we have found

The whole analysis is in `notebooks/00_loan_approval_eda.ipynb`, with the explanation of every decision. This is a summary.

**Quality of the data**

- There are no missing values and no duplicated rows, and the categorical variables have a small number of clean categories.
- `person_age`: the maximum is 144 years, which is impossible. We did not remove rows with the IQR rule because it would also remove many normal ages between 40 and 60. Instead, we **winsorized** the ages at the 99th percentile, so every age above 48 became 48 (443 rows, less than 1% of the data). After this, the ages go **from 20 to 48 years**. There were very few clients above 48, too few for a model to learn anything about them, so this study is in practice about **young applicants**: the median age is 26 and 75% of them are 30 or younger.
- `person_emp_exp`: the maximum is 125 years. We limited the experience to the age minus 16, which changes 169 rows, without removing any of them.
- `person_income` is very skewed (maximum of 7.2 million against a median of 67,048). We kept the extreme values, because they are possible in real life, and we saw that a logarithmic scale makes the distribution much more symmetric.
- `loan_amnt` (maximum of 35,000, which looks like a limit set by the lender) and `loan_int_rate` (between 5.42% and 20%) did not need any change.

**Target and relationships between variables**

- `loan_status` is not balanced: 78% rejected and 22% approved. We will need class weights, resampling or the right metrics.
- `previous_loan_defaults_on_file` is the most important variable (Cramér's V of 0.54). No applicant with a previous default is approved (0 out of 22,858), while 45.2% of the applicants without it are. So half of the dataset is easy, and the real difficulty is in the other half, where the classes are almost balanced.
- `person_gender` has no relation with the target (22.2% approved for men and for women, Cramér's V of 0.001) and `person_education` almost none (Cramér's V of 0.007). The most related categorical variables after the previous defaults are `person_home_ownership` (0.26) and `loan_intent` (0.14).
- `person_age` and `person_emp_exp` carry almost the same information (correlation of 0.95), and `cb_person_cred_hist_length` is also very related to them (0.87 with the age). This matters for the models that do not like correlated variables.
- The approval rate goes slightly down with the age and the experience, and approved applications have a lower median income and a higher interest rate and loan-to-income ratio. This is not what we would expect, so the meaning of `loan_status` (1 = approved, as described on Kaggle) will be checked carefully before interpreting any model.

**Actions for the next assignments**

- Check whether `loan_int_rate` contains the decision of the bank, comparing the models with and without it.
- Encode the categorical variables (one-hot for the nominal ones, ordinal for the education) and scale the numeric ones when the model needs it.
- Deal with the class imbalance and evaluate also inside the group without previous defaults.
- Decide which variables to keep once we start modelling.

## 6. The notebook

`notebooks/00_loan_approval_eda.ipynb` is written in English and follows the CRISP-DM phases:

1. **Business understanding:** the problem and what the bank wants to achieve.
2. **Data understanding:** how the data is loaded, a table that explains every variable, and the descriptive statistics.
3. **Data preparation:** the check of missing and duplicated values, the analysis of the variables one by one (age, income, work experience, loan amount, interest rate and target) with the treatment of outliers and wrong values, the correlations between numeric variables, the association between categorical variables (Cramér's V) and the relationship of the variables with the target.

For every decision the notebook explains what was seen, what options there were and why one was chosen. The three of us worked on it, each one in our own branch, and the final version is in `main`.

## 7. Repository and how to run it

```text
MACHINE-LEARNING/
|-- README.md
|-- requirements.txt
|-- data/
|   |-- raw/       (original loan_data.csv; not uploaded)
|   `-- processed/ (loan_data_prepared.csv; not uploaded)
|-- docs/
`-- notebooks/
    |-- 00_loan_approval_eda.ipynb
    `-- 01_loan_approval_models.ipynb
```

The CSV files are **not** included in the repository. `data/raw` stores the unchanged original data and `data/processed` stores the dataset prepared by the EDA. To run the project:

1. Create an environment and install the libraries with `pip install -r requirements.txt`.
2. Run `notebooks/00_loan_approval_eda.ipynb`. If `data/raw/loan_data.csv` is missing, it downloads the file from Kaggle. The last cell exports `data/processed/loan_data_prepared.csv` with the existing age and work-experience corrections.
3. Open `notebooks/01_loan_approval_models.ipynb`. It loads the prepared CSV directly, without running the EDA or its plots. It contains the loading code, features/target separation and a starting outline for modelling; classifiers have not been added yet.
4. After changing the EDA cleaning steps, run it again to refresh the prepared CSV.

The prepared CSV retains categorical values and the target. Encoding, scaling and resampling must be fitted on training data in the modelling workflow. The EDA age percentile was estimated on all rows; for strict held-out evaluation, start from the raw CSV and estimate that threshold on training data only.

We use Git and GitHub: each member of the group works in their own branch, everybody makes commits, and the branches are merged into `main`, which is the version we deliver.
