# Predicting the Nightly Price of Airbnb Listings in Madrid

**Course:** Machine Learning [P375] · CUNEF Universidad · Master in Data Science and AI
**Repository:** https://github.com/ignaciochurru10/MACHINE-LEARNING

## Authors

| Full name | CUNEF email |
|---|---|
| Ignacio de Churruca | ignacio.churruca@cunef.edu |
| _Teammate 2 full name_ | _name@cunef.edu_ |
| _Teammate 3 full name_ | _name@cunef.edu_ |

---

## 1. Business problem

Madrid is one of Europe's largest short-term rental markets, and pricing a listing correctly is
the single most important decision a host makes. Price it too high and the property stays empty;
too low and the host loses revenue. At the same time, price levels in the city are a central
topic in the public debate about housing and tourism.

**Goal:** build a model that estimates a fair nightly price for an Airbnb listing in Madrid from
its characteristics (location, size, room type, amenities, host profile and review quality).

**Who benefits**
- **Hosts** can price a new listing, or check whether an existing one is over- or under-priced.
- **The platform** can flag outlier prices and support its pricing recommendations.
- **Analysts and city authorities** can see which factors drive prices in each neighbourhood.

**Shortcomings of existing solutions** _(to be refined with sources before submission)_
- Many hosts price by intuition or by copying nearby listings, which ignores differences in
  quality, amenities and reputation.
- Dynamic pricing tools are usually paid, or work as black boxes that give no explanation of
  what drives the suggested price.
- A model built on open data can be inspected, reproduced and explained feature by feature.

## 2. Data

| | |
|---|---|
| **Source** | Inside Airbnb, Madrid (Comunidad de Madrid, Spain): https://insideairbnb.com/get-the-data/ |
| **File used** | `listings.csv.gz` (detailed listings file) |
| **Snapshot** | Scraped between 19 and 22 September 2026 |
| **Size** | 23,109 listings × 90 columns (one row per listing) |
| **License** | Creative Commons, as published by Inside Airbnb _(confirm exact license on the site)_ |

> **The data is not included in this repository.** To reproduce the work, download
> `listings.csv.gz` from the link above and place it in the `data/` folder.

**Content:** numeric variables (accommodates, bedrooms, beds, minimum nights, availability,
number of reviews, review scores, host listing counts, coordinates), categorical variables
(room type, property type, neighbourhood, superhost flag) and text fields (name, description,
amenities).

**Advantages**
- Real, public, large enough for the whole course project, and local to Madrid.
- A rich mix of numeric, categorical, geographic and text variables.
- Realistic data quality problems (missing values, outliers), which makes the EDA meaningful.

**Disadvantages and limitations**
- **Single snapshot:** one month of data, so there is no price history and the model cannot
  capture seasonality or events.
- **Asking prices:** `price` is what hosts ask, not what guests actually paid.
- **Missing target:** about 19% of listings have no price.
- **Empty columns:** about a dozen columns are 100% empty.
- **Leakage risk:** some columns are derived from the price (e.g. `estimated_revenue_l365d`,
  `price_quote_*`) and must not be used as features.
- Scraped data: it may not reflect every listing in the city, and it changes with each update.

## 3. Scientific formulation

| | |
|---|---|
| **Learning type** | Supervised learning |
| **Task** | Regression |
| **Target** | `price` (nightly price in euros; a log transformation will be evaluated because of its skew) |
| **Feature vector** | Property characteristics (`accommodates`, `bedrooms`, `beds`, `bathrooms_text`, `room_type`, `property_type`), location (`neighbourhood_cleansed`, `neighbourhood_group_cleansed`, `latitude`, `longitude`), booking rules (`minimum_nights`, `maximum_nights`, availability), reputation (`number_of_reviews`, review scores, `reviews_per_month`, `host_is_superhost`), host profile (`calculated_host_listings_count`, host tenure) and engineered features (amenity counts, listing age, distance to city centre) |
| **Excluded** | IDs, URLs, empty columns, and any variable derived from the price |

_The final feature set will be decided during the EDA and feature-engineering stages._

**Technical approach (planned)**
1. EDA: types, distributions, missing values, errors and outliers, with a decision for each.
2. Clean the dataset and define the modelling table (rows without a price are removed).
3. Split into train / validation / test sets.
4. Feature engineering and selection.
5. Base model (linear regression) and candidate algorithms (regularised linear models, tree
   ensembles, gradient boosting).
6. Hyperparameter tuning with cross-validation, final training and evaluation on the test set.

**Evaluation metrics (to be justified):** RMSE, MAE and R², evaluated on the original euro scale.

## 4. Exploratory Data Analysis

_To be completed after the analysis in `notebooks/00_eda_airbnb_madrid.ipynb`. Summarise here:_

- **Data types and distributions:** …
- **Missing values:** … (decision and justification for each group of columns)
- **Erroneous data:** …
- **Outliers:** … (method used, decision, justification)
- **Main conclusions and actions for modelling:** …

## 5. Modelling and results

_To be completed for the final assignment: dataset partitioning, feature engineering, base model
and candidates, hyperparameter selection, final evaluation and conclusions._

## 6. Repository structure

```
.
├── README.md
├── data/                  # empty in the submission; download the file as explained above
├── notebooks/
│   └── 00_eda_airbnb_madrid.ipynb
└── ...                    # adapt to the structure shared on Canvas
```

## 7. How to reproduce

```bash
git clone https://github.com/ignaciochurru10/MACHINE-LEARNING.git
cd MACHINE-LEARNING
# 1. Download listings.csv.gz from Inside Airbnb (Madrid) into data/
# 2. Install dependencies (pandas, numpy, matplotlib, seaborn, scikit-learn, jupyter)
# 3. Run the notebooks in order
```

## 8. Git workflow

Each author works on their own branch, merges `main` regularly so that no branch is behind it,
and integrates finished work into `main` through pull requests. Only `main` is evaluated.
