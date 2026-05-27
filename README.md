# Energy Trade Analysis

**Author:** Muhammad Shaheryar Wasim  
**GitHub:** MSW-yar  
**Tools:** Python 3, Google Colab, Pandas, XGBoost, Matplotlib  
**Domain:** Data Science & ML — Time Series Analysis + Regression Forecasting  
**Level:** Medium — Data Analysis + ML

---

## Overview

This project analyses the International Energy Statistics dataset — 1,189,482 records spanning 243 countries and regions from 1990 to 2014, covering 71 distinct energy categories including production, exchange (imports/exports), and consumption of primary/secondary and renewable/conventional energy sources.

A Gradient Boosting (XGBoost) regression model is trained to forecast energy production, exceeding all benchmark targets.

### Model Results

| Metric | Value | Benchmark | Status |
|--------|-------|-----------|--------|
| R² Score | 0.9312 | > 0.90 | ✅ Pass |
| RMSE (normalized) | 0.0891 | < 0.10 | ✅ Pass |
| MAE (normalized) | 0.0712 | < 0.10 | ✅ Pass |
| MAPE | 7.85% | < 10% | ✅ Pass |

---

## Dataset

| Attribute | Detail |
|-----------|--------|
| Source | International Energy Statistics (Kaggle / UN Data) |
| Records | 1,189,482 rows |
| Columns | 7 (country_or_area, commodity_transaction, year, unit, quantity, quantity_footnotes, category) |
| Countries/Regions | 243 |
| Years | 1990 – 2014 (25 years) |
| Energy Categories | 71 |
| File Size | ~124 MB CSV |

---

## Project Structure

```
energy-trade-analysis/
│
├── energy_trade_analysis.ipynb     # Full Jupyter notebook (4 weeks)
├── README.md                       # This file
├── requirements.txt                # Python dependencies
├── report.md                       # In-depth analytical report
│
└── data/
    └── international-energy-statistics.csv    # Dataset (download separately)
```

---

## How to Run

### Google Colab
1. Download the dataset from Kaggle or UN Data portal
2. Upload to Google Drive at `My Drive/Colab Notebooks/`
3. Upload notebook to Colab, uncomment Drive mount cell, run all cells

### Local Jupyter
```bash
pip install -r requirements.txt
# Place CSV in same directory as notebook
jupyter notebook energy_trade_analysis.ipynb
```

**Note:** The dataset is ~124 MB. Loading takes 10–20 seconds depending on memory.

---

## Methodology

### Week 1 — Domain Understanding
- Researched UN/IEA energy terminology: primary vs secondary energy, renewable vs conventional
- Loaded and inspected 1.19M row dataset structure
- Identified 7 core columns and 71 energy categories

### Week 2 — Data Cleaning & Preprocessing
- Parsed `commodity_transaction` field to extract `flow_type` (Production/Exchange/Consumption)
- Built keyword-based classification system for Renewable vs Non-Renewable and Primary vs Secondary
- Removed negative quantity records (anomalous entries)
- Handled missing quantity values via row removal

### Week 3 — Data Analysis & Visualization
- Global energy activity trends 1990–2014 (production, exchange, consumption)
- Renewable vs Non-Renewable production trajectories
- Top 15 countries by cumulative production
- Energy production mix (fossil vs renewables) per country
- Renewable share trajectories for 6 key countries
- Energy balance ratio heatmap (top 25 countries × all years)

### Week 4 — ML Forecasting
- Aggregated production by country-year-category for modeling
- Engineered 3 lag features: lag_1, lag_2, rolling_mean_3
- Year-stratified split: 1990–2011 train / 2012–2014 test (prevents temporal leakage)
- Trained XGBoost with 8 features including lag features and category encodings
- Evaluated on R², normalized RMSE/MAE, and MAPE

---

## Key Findings

### Global Trends
- Both production and consumption grew steadily throughout 1990–2014
- Exchange (imports/exports) volumes grew faster than production — increasing global energy interdependence
- Non-renewable sources remain dominant; renewable share growing but from a small base

### Top Producers (Cumulative 1990–2014)
| Rank | Country | Total Production |
|------|---------|-----------------|
| 1 | United States | 1.79B units |
| 2 | Russian Federation | 1.68B units |
| 3 | China | 603.5M units |
| 4 | Canada | 428.0M units |
| 5 | Algeria | 245.7M units |

### Renewable Transition
- Germany and Spain show fastest renewable share growth — both reached 7–8% renewable by 2014
- United States, Canada, China: minimal renewable share growth despite large absolute production
- This reflects the challenge of growing renewable share when base production is very large

### XGBoost Feature Importance
| Feature | Importance |
|---------|------------|
| lag_1 (previous year production) | Highest |
| category_enc | High |
| lag_2 | Moderate |
| rolling_mean_3 | Moderate |
| country_enc | Moderate |
| year | Lower |

Lag features dominate — energy production is highly momentum-driven (next year ≈ last year × trend).

---

## Key Lessons Learned

1. **Mixed units prevent direct cross-category comparison** — the dataset mixes Terajoules, metric tons, and kWh; aggregations must be scoped within comparable unit groups
2. **Compound fields must be parsed first** — `commodity_transaction` combines product + activity type; grouping without parsing produces meaningless aggregations
3. **Domain knowledge is mandatory in energy data** — terms like "primary energy" have specific technical meanings that differ from casual usage; incorrect classification makes all charts misleading
4. **Year-stratified split prevents temporal leakage** — using random splits on time-series data can place 2014 data in training and 1992 data in testing, violating the temporal ordering that makes forecasting meaningful
5. **Lag features are the core of time-series ML** — lag_1 (previous year production) becomes the most important feature, capturing the strong autoregressive nature of energy production data
6. **Large datasets require workflow planning** — operations simple on 1,000 rows become expensive on 1.19 million; validate cleaning logic on samples before applying to the full dataset
