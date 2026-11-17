# MACHINE-LEARNING
# Loan approval classification

Machine Learning [P375] - CUNEF Universidad - Master in Data Science and AI

Repository: https://github.com/ignaciochurru10/MACHINE-LEARNING

## Authors

- Ignacio de Churruca 
- Javier Martín 
- Jaime Mendez

## 1. Business problem

Every time someone asks a bank for a loan, the bank has to decide whether to approve it or not. It is not an easy decision, because both mistakes cost money. If the bank approves a loan that is never paid back, it loses that money. If it rejects a client who would have paid without problems, it loses the interest and also the client.

Right now a lot of this work is still done by analysts reviewing each application by hand, or with fixed rules like "reject if income is below X". Doing it by hand is slow and two analysts can take different decisions for the same case. Fixed rules are faster, but they look at each variable on its own and miss combinations: a loan of 10,000 can be fine for someone with a high income and very risky for someone with a low one.

What we want to do is build a model that predicts, from the information in the application, whether a loan will be approved or rejected. It could be used to speed up the easy cases and leave the doubtful ones to a person, and to take decisions in a more consistent way.

## 2. Data

We use the **Loan Approval Classification Dataset**, downloaded from Kaggle:
https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data

The file is `loan_data.csv` and it has 45,000 applications (rows) and 14 columns. The description of the dataset says that it is a synthetic version of another Kaggle dataset, the Credit Risk Dataset (https://www.kaggle.com/datasets/laotse/credit-risk-dataset), made bigger with synthetic data.

The columns are:

- Applicant: `person_age`, `person_gender`, `person_education`, `person_income`, `person_emp_exp` (years of work experience), `person_home_ownership`.
- Loan: `loan_amnt` (amount), `loan_intent` (what the loan is for), `loan_int_rate` (interest rate), `loan_percent_income` (loan amount divided by income).
- Credit history: `cb_person_cred_hist_length` (years of credit history), `credit_score`, `previous_loan_defaults_on_file` (yes or no).
- Target: `loan_status`, which is 1 if the loan is approved and 0 if it is rejected. 10,000 applications are approved (22.2%) and 35,000 are rejected.

**Advantages**

- It is big enough to work with (45,000 rows) and it has numeric and categorical variables.
- The variables are easy to understand from a business point of view.
- It has no missing values and no duplicated rows, so we can focus on other problems of the data.
- The target is not balanced (22% against 78%), which is realistic and we will have to take it into account.

**Disadvantages**

- It is mostly synthetic data, so what we learn from it is about the generated data and not about real clients of a bank. The page does not say which bank, which country or which years the data comes from, and there are no dates in the file.
- There are clearly wrong values. For example, the maximum age is 144 years and the maximum work experience is 125 years, and some incomes go above 7 million.
- Some things look strange for real loans. All the applicants with a previous default on file (about half of them) are rejected, and the credit score has almost no relation with the target.
- The variable `loan_int_rate` could be a problem, because in real life the interest rate is usually set after the bank decides, so it may contain information that we would not have when taking the decision. We have to look at this in the analysis.

## 3. Formulation of the problem

This is a supervised learning problem, and more exactly a binary classification problem.

- **Target:** `loan_status` (1 = approved, 0 = rejected).
- **Feature vector:** the other 13 variables of the dataset (the 6 of the applicant, the 4 of the loan and the 3 of the credit history listed above), once they have been cleaned and transformed. For example, the categorical ones will have to be encoded.

## 4. Technical approach

We follow the CRISP-DM methodology that we saw in class, which has six phases: business understanding, data understanding, data preparation, modelling, evaluation and deployment. In this first assignment we work on the first three, which means understanding the problem (this README) and doing the exploratory data analysis in the notebooks.

In the analysis we check the types of the variables and their distributions, look for missing, duplicated and wrong values, and detect and treat outliers. For each problem we find, we explain what we decided to do and why. We work in Python (pandas, matplotlib and seaborn) in Jupyter notebooks, and we share the work with Git and GitHub, each one in a branch.

The data is not included in the repository. To run the notebooks the file `loan_data.csv` has to be downloaded from the Kaggle link above.