# House Price Analysis: England and Wales

> **Author:** Oladayo Omotayo — MSc Data Science, University of Aberdeen.
> Portfolio project targeting graduate data science roles.

## In plain English

**The problem.** Estate agents, lenders, developers and homebuyers all need
to answer the same question: *what is a home in a given area likely to sell
for?* Getting this wrong means overpaying, under-lending, or building the
wrong homes in the wrong places. This project uses the official record of
every property sale in England and Wales to show what actually drives
prices — and how accurately a price can be estimated from the basic facts
recorded for each sale.

**The data.** HM Land Registry Price Paid Data: the official record of
property sales. I analysed **434,584 standard (Category A) sales** after removing 47 implausible prices, from 434,631 completed between
January and September 2026. For each sale the data records the price, date,
property type (detached, semi-detached, terraced, flat), whether it was a
new build, freehold or leasehold, and the town, district and county.
Addresses were removed before analysis, so nothing here identifies an
individual property.

**What I did, step by step:**

1. Downloaded the official 2026 sales file from HM Land Registry.
2. Cleaned it: kept standard arm's-length sales from January–September
   2026, removed address details and a handful of implausible prices.
3. Explored the patterns: how prices vary by area, property type, tenure
   and month, using charts and summary tables.
4. Built prediction models that learn from January–July sales.
5. Tested them honestly on August–September sales the models had never
   seen — the same way they would be used on future sales.
6. Reported the findings, including where the models struggle and why.

![Workflow](figures/workflow.svg)

**What I found.** Location matters far more than anything else: typical
prices range from about £140,000 in places like Blackpool and County
Durham to over £515,000 in Greater London. Property type matters next
(detached homes typically sell for £420,000, flats for £225,000). Once a
model knows the area and property type, it can estimate a typical sale
price to within about 19% — useful for a first estimate, but
not a substitute for a valuation, because the official data says nothing
about a home's size, condition or exact street.

**What this means for a business or client decision.** If you are pricing
homes, screening lending risk, or choosing where to build or invest, an
area-plus-property-type estimate from recent official sales is a sound,
evidence-based starting point — and this project shows exactly how far it
can be trusted. Budget for local expertise or richer property data
(floor area, bedrooms, condition) before committing money on any single
property, especially in high-value areas where the same percentage error
means a much larger sum of money.

---

## Headline findings (technical summary)

- The **median sale price was £290,000** (mean £358,814; IQR
  £199,995–£427,728) across 434,584 sales after removing 47 implausible
  prices outside £10,000–£10,000,000.
- **Location dominates everything else.** Median prices range from
  £140,000 in Blackpool, County Durham and Hull to
  £518,000 in Windsor and Maidenhead and £515,000 in Greater London
  (counties/unitary authorities with ≥500 sales). At district level,
  Kensington and Chelsea's median (£1,003,000, n=784) is roughly seven
  times the cheapest districts.
- **Detached homes** had a median of £420,000, vs £275,000 semi-detached,
  £240,000 terraced and £225,000 flats/maisonettes.
- **Freehold** sales (median £310,000) look far pricier than **leasehold**
  (£220,000), but this largely reflects composition — leasehold sales are
  disproportionately flats — rather than tenure itself (see modelling).
- Recorded **new-build sales were only 0.4% of transactions** (1,690 sales,
  median £390,000) and their share collapses from 1.8% in January to 0.04%
  in September: new-build registrations lag transfers badly, so any
  "new-build premium" from a recent extract is based on a small, selected
  sample and must be read with caution.
- Monthly median prices were flat through 2026 so far (£287,000–£300,000),
  while recorded volumes fall in August–September because registrations
  lag completions.
- **Prediction:** with property type, tenure, new-build flag and month
  alone, a linear model explains R² = 0.17 of log-price variance on
  Aug–Sep 2026 sales. Adding location (target-encoded district, town and
  county) raises this to R² = 0.64; tree ensembles reach
  R² = 0.676 (random forest) with a mean absolute error of £90,945.
  The remaining error is mostly *within*-district variation — floor area,
  bedrooms, condition and exact street — none of which Price Paid Data
  records.

## Data

- **Source:** [HM Land Registry Price Paid Data](https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads),
  single-year file `pp-2026.csv` (downloaded 19 December 2026; file last
  updated by HM Land Registry on 27 November 2026).
- **Licence / attribution:** © Crown copyright. Contains HM Land Registry
  data licensed under the
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- **Coverage:** England and Wales only (Scotland and Northern Ireland have
  separate registers, despite this repo's "UK" name). **Category A**
  (standard price paid) transactions only, transfer dates
  **1 January – 30 September 2026**. The window stops at September because
  registrations lag transfers by weeks to months; October–November 2026
  transfers in the file are substantially incomplete.
- **Sample:** 532,834 rows in the raw 2026 file → **434,631** Category A
  sales in Jan–Sep → **434,584** after the £10k–£10m price filter.
  318 districts, 113 counties/unitary authorities, 1,141 towns/cities.
- **Privacy:** address-level fields (postcode, PAON, SAON, street, locality)
  are dropped at ingest in `src/download_data.py`. Everything published
  here — tables and figures — is an aggregate; no address-level rows appear
  in this repository. Raw and processed data are git-ignored and
  re-downloaded by the script.

## Approach

1. **Ingest** (`src/download_data.py`): downloads the yearly CSV with
   resumable chunked download, streams it in chunks, keeps only analysis
   columns, filters to Category A Jan–Sep 2026, caches a 3.7 MB processed
   sample (`data/processed/`, git-ignored).
2. **Exploratory analysis** (`src/analysis.py`): price distribution;
   medians by property type, tenure, new-build status, county and district;
   monthly trend. Aggregate tables are written to `results/`.
3. **Modelling:** predict `log(price)` with a **time-based split** —
   train on Jan–Jul 2026 (349,551 sales), test on Aug–Sep 2026
   (85,033 sales) — so evaluation mimics predicting future sales.
   Features: property type, tenure, new-build flag, month (plus sin/cos),
   and location as **smoothed target encodings** of district, town/city
   and county mean log price. Encodings are computed on the training
   period only, out-of-fold for training rows, to avoid target leakage.
   Models compared: train-median baseline; ridge linear regression with
   and without location; random forest (150 trees); histogram gradient
   boosting. Metrics are reported on log price (R²) and back-transformed
   to pounds (MAE, RMSE, median absolute percentage error).

## Results

### Price distribution

Prices are strongly right-skewed: the mean (£358,814) sits well above the
median (£290,000), and 5% of sales exceed roughly £800,000. Modelling log
price rather than price is therefore essential.

![Distribution of sale prices](figures/price_distribution.svg)

### Geography

The north–south / London divide is stark even at county level, and finer
geography widens it further (district medians are in
`results/median_by_district.csv`).

![Median price by county](figures/median_by_county.svg)

### Property type, tenure and new builds

![Price by property type](figures/price_by_property_type.svg)

![Median price by tenure and new-build status](figures/median_by_tenure_newbuild.svg)

Within property types, recorded new builds sold at a median premium of
+2% for detached, +16% for semi-detached, +25% for terraced and +83% for flats (the flat figure likely reflects where new flats are built — disproportionately high-value urban areas — as much as any premium for newness itself) — but with only 1,690 recorded new-build sales and clear
registration-lag selection, treat these as indicative, not definitive.

### Monthly trend

![Monthly trend](figures/monthly_trend.svg)

### Model performance (test: Aug–Sep 2026, 85,033 sales)

| Model | R² (log price) | MAE (£) | RMSE (£) | Median abs. % error |
|---|---:|---:|---:|---:|
| Baseline (train median) | -0.002 | £158,632 | £276,775 | 35.6% |
| Ridge linear (no location) | 0.174 | £143,662 | £261,362 | 33.0% |
| Ridge linear (+ location) | 0.635 | £96,663 | £194,582 | 20.3% |
| Random forest (+ location) | **0.676** | **£90,945** | **£179,224** | 18.8% |
| Hist. gradient boosting (+ location) | 0.676 | £91,058 | £179,540 | **18.7%** |

![Predicted vs actual price](figures/predicted_vs_actual.svg)

![Random forest feature importance](figures/feature_importance.svg)

Adding location is by far the biggest single improvement: the linear
model's R² jumps from 0.174 to 0.635 and its MAE falls by about £47,000.
The two tree ensembles then add a further, smaller gain and are
effectively tied (R² 0.676 for both; random forest marginally ahead on
MAE/RMSE, gradient boosting on median percentage error) — a sign that the
models are approaching the information limit of these features rather
than being limited by algorithm choice.

In the random forest, the three location encodings together account for
about 64% of grouped feature importance (town/city 0.49, district 0.12,
county 0.03), property type for 0.28 and tenure for 0.07; month and
new-build status contribute almost nothing to predictive accuracy
(new-build partly because recorded new builds are so rare in this
extract). The linear model gives interpretable effect sizes holding the
other features fixed: freehold vs leasehold ≈ +11.5%, new build vs
established ≈ +19%, and detached vs flat ≈ 2.4× the price
(`results/linear_coefficients.csv`; numeric features were standardised
before fitting).

Errors are largest in pounds where prices are highest: for the random
forest, MAE by property type ranges from £71,928 (terraced, median price
£245,000 in the test period) to £137,628 (detached, median £421,000),
while median percentage error is worst for flats (22.0%) and detached
homes (21.4%) and best for semi-detached homes (16.7%)
(`results/best_model_error_by_type.csv`).

## Why location granularity caps performance

District/town target encodings capture *average* local price levels, but a
district contains streets whose prices differ by multiples, and Price Paid
Data has no floor area, bedroom count, plot size, age or condition. Two
houses with identical recorded features in the same district can legitimately
differ by £200,000+. Finer geography (postcode sector/district) would help
somewhat — at the cost of sparser, noisier encodings — but the binding
constraint is the missing property attributes, not the algorithm: linear,
random forest and gradient boosting models land close together once location
is included, which is the classic signature of a feature-information limit
rather than a model-capacity limit.

## Limitations

- England and Wales only; no Scotland or Northern Ireland.
- Registration lag: Aug–Sep 2026 (and especially new builds) are
  under-counted and possibly compositionally biased in this extract;
  results will shift slightly as late registrations arrive.
- Category B (additional) transactions — e.g. some portfolio and
  non-market transfers — are excluded, as are prices outside
  £10,000–£10,000,000 (47 sales).
- No property size/room/condition data, no mortgage or buyer data, and
  "Other" property types do not appear in Category A.
- Target encodings summarise each area by a single mean; they cannot
  capture within-area heterogeneity or interactions with property type
  beyond what the tree models recover.
- Prices are nominal 2026 pounds; no inflation adjustment is needed within
  a nine-month window, but month effects are correspondingly weak.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/download_data.py   # downloads pp-2026.csv (~93 MB), builds sample
python src/analysis.py        # EDA tables, figures, models, summary.json
```

Outputs: `figures/*.svg` (embedded above),
`results/*.csv` aggregate tables and `results/summary.json` with most
number quoted in this README. A different year/window can be analysed with
`python src/download_data.py --year 2025 --end-month 12` (the analysis
script's input path and split months would then need updating).

## Repository structure

```
├── README.md
├── requirements.txt
├── LICENSE                  # MIT (code); data is OGL — see above
├── src/
│   ├── download_data.py     # fetch + filter Price Paid Data
│   ├── analysis.py          # EDA, figures, modelling
│   └── analysis.R           # companion R analysis (base R; see note below)
├── figures/                 # SVG figures
├── results/                 # aggregate CSV tables + summary.json
└── data/                    # git-ignored: raw/ + processed/ (downloaded)
```

## R companion

`src/analysis.R` (base R, no packages) reproduces the headline medians and a
log-price regression from the processed sample: `Rscript src/analysis.R`.
Run and verified on 27 December 2026: 434,584 sales, median GBP 290,000,
mean GBP 358,814, log-price regression R-squared 0.1715 without location.
Headline figures in this README are from the verified Python run.

## Author

**Oladayo Omotayo** — MSc Data Science student at the University of Aberdeen,
previously a researcher in ecology and biodiversity conservation in Nigeria.
Interested in applied machine learning and data analysis across business,
finance, tech and the environment.
