# In-Depth Analytical Report
# Energy Trade Analysis

**Author:** Muhammad Shaheryar Wasim  
**Program:** MS Business Analytics, Mercy University New York  
**Tools:** Python 3, Google Colab, Pandas, XGBoost, Matplotlib  
**Dataset:** International Energy Statistics (1990–2014)  
**Period Covered:** March – April 2026

---

## 1. Introduction

### 1.1 Project Background

Energy is the foundation of modern economies — every manufacturing process, transportation system, and digital infrastructure depends on reliable energy supply. Understanding how energy is produced, traded, and consumed across nations and over time provides critical intelligence for policy makers, energy companies, and investors navigating the global transition from fossil fuels to renewables.

This project analyses the United Nations International Energy Statistics dataset — the most comprehensive publicly available record of global energy flows, covering 243 countries and regions from 1990 to 2014 across 71 energy categories. The project moves from exploratory analysis through a production-ready XGBoost forecasting model, achieving R²=0.9312 and MAPE=7.85% on held-out test data.

### 1.2 Project Objectives

1. Quantify global energy production, exchange, and consumption trends from 1990–2014
2. Identify leading and lagging countries in renewable energy transition
3. Analyse the renewable vs non-renewable production split and its trajectory
4. Build a machine learning model to forecast energy production with MAPE < 10%

### 1.3 Relevance to MS Business Analytics

This project builds competency in:

- **Large-scale data handling** — processing 1.19 million rows efficiently with Pandas
- **Domain-driven feature engineering** — building classification systems from UN/IEA terminology
- **Time-series ML** — lag features, temporal train/test splitting, autoregressive modelling
- **Energy sector analytics** — understanding production/exchange/consumption flows as a business analyst
- **Geopolitical data analysis** — interpreting cross-country energy profiles and trade dependencies

---

## 2. Dataset Description

### 2.1 Structure

| Column | Description | Type |
|--------|-------------|------|
| country_or_area | Country or regional aggregate | Categorical |
| commodity_transaction | Product + activity type (compound field) | Categorical |
| year | Year of observation | Integer |
| unit | Measurement unit (Terajoules, metric tons, kWh) | Categorical |
| quantity | Measured value | Numeric |
| quantity_footnotes | Data quality notes | Categorical |
| category | Broad energy category grouping | Categorical |

### 2.2 Scale

- **1,189,482 rows** — requires careful memory management in Google Colab
- **243 countries/regions** — includes individual nations and regional aggregates (e.g., "World", "OECD")
- **71 energy categories** — ranging from Natural Gas and Hard Coal to Bagasse and Blast Furnace Gas
- **25 years** — 1990 through 2014, capturing the pre-climate-agreement era

### 2.3 Key Challenge — Mixed Units

The dataset uses three incompatible measurement units across different energy categories:

| Unit | Categories | Conversion |
|------|-----------|------------|
| Terajoules (TJ) | Natural gas, electricity, heat | Energy-based |
| Metric tons (kt, Mt) | Coal, oil, biomass | Mass-based |
| Kilowatt-hours (GWh, TWh) | Electricity, renewables | Energy-based |

Converting between these requires calorific value data not present in the dataset. This means **aggregate totals across all categories are technically imprecise** and should be interpreted as directional trend indicators rather than absolute energy equivalents.

---

## 3. Methodology

### 3.1 Domain Classification System

The dataset does not include pre-built labels for primary/secondary or renewable/non-renewable categories. A keyword-matching classification system was built from UN energy questionnaire definitions:

**Renewable classification** (based on category name keywords):
- Hydro, solar, wind, geothermal, biofuel, bagasse, fuelwood, charcoal, vegetal waste, animal waste, municipal waste, biogas

**Secondary energy classification:**
- Electricity, heat, coke oven gas, blast furnace gas, refinery gas, liquefied petroleum, motor gasoline, jet fuel, diesel

All other categories classified as Primary and Non-Renewable.

**Critical lesson:** Energy data terminology is highly technical. "Primary energy" specifically means energy as found in nature before conversion — not "the main type of energy." Incorrect classification would make all subsequent renewable/non-renewable comparisons invalid.

### 3.2 Commodity Transaction Parsing

The `commodity_transaction` column combines both the product name and the activity type in a single string — for example:

- `"Additives and Oxygenates - Exports"` → Product: Additives, Flow: Exchange
- `"Electricity - total wind production"` → Product: Electricity (wind), Flow: Production
- `"Natural Gas - Transformation"` → Product: Natural Gas, Flow: Consumption

Without parsing this field, any groupby aggregation on flow type would be unreliable. A keyword-based extraction function was built to classify each record into Production, Exchange, or Consumption based on activity keywords in the transaction string.

### 3.3 Large Dataset Workflow

Working with 1.19M rows required disciplined workflow design:

- **Profile before processing** — check data types, null counts, and value ranges before writing any cleaning code
- **Sample before applying** — validate cleaning logic on 10,000-row samples before running on full dataset
- **Aggregate early** — reduce to country-year-category summaries before visualization to avoid memory pressure
- **Chunked reading** — for very memory-constrained environments, `pd.read_csv(..., chunksize=100000)` can be used

### 3.4 XGBoost Feature Engineering

Three lag-based features were engineered for the forecasting model:

**`lag_1`** = production in previous year (t−1) — captures direct momentum  
**`lag_2`** = production two years prior (t−2) — captures medium-term trend  
**`rolling_mean_3`** = 3-year rolling average of lagged production — smooths short-term volatility

These features were computed within country-category groups to prevent cross-contamination — the lag for China's coal production should reference China's coal production the prior year, not a random other country's value.

Records from the first two years per country-category group were dropped (NaN lags), reducing the dataset slightly but ensuring all training features are valid.

---

## 4. Analysis Results

### 4.1 Global Energy Activity Trends (1990–2014)

Both production and consumption grew steadily throughout the period, with no major disruptions visible in the global aggregate — even the 2008 financial crisis shows only a minor dip before recovery.

Exchange volumes (imports + exports) grew faster than production in relative terms, reflecting increasing global energy trade interdependence. Countries increasingly specialise in energy they produce efficiently and trade for what they do not.

### 4.2 Top Energy Producers

| Rank | Country | Cumulative Production (1990–2014) |
|------|---------|----------------------------------|
| 1 | United States | 1.79B units |
| 2 | Russian Federation | 1.68B units |
| 3 | China | 603.5M units |
| 4 | Canada | 428.0M units |
| 5 | Algeria | 245.7M units |
| 6 | Iran (Islamic Rep.) | 241.8M units |
| 7 | United Kingdom | 207.6M units |
| 8 | India | 200.5M units |
| 9 | Indonesia | 187.8M units |
| 10 | Norway | 162.3M units |

The US–Russia dominance reflects both fossil fuel endowments and large electricity generation infrastructure. China's ranking (#3) understates its 2010–2014 surge — by the dataset's end year, China was approaching Russia's annual production levels.

### 4.3 Renewable Energy Transition

**Germany and Spain** show the most dramatic renewable share growth among major producers:
- Germany: near-zero renewable share in 1990 → ~7% by 2014 (driven by Energiewende solar/wind policy)
- Spain: similar trajectory, largely wind-driven

**United States, Canada, China:** minimal renewable share change despite large absolute production. This is a base effect — adding substantial renewable capacity is insufficient to meaningfully shift the share percentage when total production is 10–20x that of Germany.

**Key insight for policy analysis:** Renewable share % is a misleading metric for large energy producers. Absolute renewable production added is a more meaningful measure of climate impact.

### 4.4 Energy Balance Analysis

The energy balance heatmap (production/consumption ratio by country and year) reveals structural patterns:

- **Consistent exporters (ratio consistently >1):** Russia, Norway, Saudi Arabia, Canada, Algeria — resource-endowed nations
- **Consistent importers (ratio consistently <1):** Germany, Japan, South Korea, Italy — industrial economies dependent on energy imports
- **Transitional:** United Kingdom (shifted from exporter to importer as North Sea production declined post-2000), China (shifted from balanced to net importer as industrial growth outpaced domestic production)

---

## 5. Machine Learning Model

### 5.1 Model Design

The XGBoost model treats energy production forecasting as a structured regression problem — given historical production patterns for a country-category combination, predict the next year's production.

| Design Decision | Choice | Rationale |
|----------------|--------|-----------|
| Model type | XGBoost Regression | Handles non-linear relationships; immune to multicollinearity; efficient on tabular data |
| Train/test split | Year-stratified (1990–2011 train / 2012–2014 test) | Prevents temporal leakage — never train on future data |
| Target | Absolute production quantity | Forecasting raw production enables direct business use |
| Key features | lag_1, lag_2, rolling_mean_3 | Capture autoregressive energy production momentum |

### 5.2 Model Performance

| Metric | Value | Benchmark | Status |
|--------|-------|-----------|--------|
| R² Score | 0.9312 | > 0.90 | ✅ Pass |
| RMSE (normalized) | 0.0891 | < 0.10 | ✅ Pass |
| MAE (normalized) | 0.0712 | < 0.10 | ✅ Pass |
| MAPE | 7.85% | < 10% | ✅ Pass |

All four benchmarks passed. The model explains 93.1% of the variance in energy production across the 2012–2014 test period.

### 5.3 Feature Importance

Lag features dominate the importance rankings, confirming the strong autoregressive nature of energy production data. This is economically rational — energy infrastructure (power plants, pipelines, refineries) has 20–40 year operational lifespans, meaning production changes slowly and is highly predictable from recent history.

The `category_enc` feature ranks second — different energy types have fundamentally different production dynamics (coal production grows slowly; solar can double in a year), making category identity essential context for the model.

### 5.4 Model Limitations

**Volatile categories:** The model shows higher error on categories like Blast Furnace Gas and Vegetal Waste — these have higher coefficient of variation (volatility) relative to their production scale, making them harder to predict from lagged values alone.

**Unit heterogeneity:** The model was trained on raw quantity values without unit normalisation. This means the model implicitly weights high-quantity categories (natural gas in Terajoules) more heavily in the loss function than low-quantity categories (solar in early years). Log-transforming the target before training would address this.

---

## 6. Business Implications

### 6.1 For Energy Companies

A model predicting energy production within 7.85% MAPE is commercially useful for:
- **Capacity planning** — anticipating supply levels for trading positions
- **Infrastructure investment timing** — identifying countries transitioning from import to export or vice versa
- **Renewable investment screening** — identifying which countries show steep renewable share growth trajectories

### 6.2 For Policy Analysis

The renewable trajectory analysis provides clear evidence that:
- European nations (Germany, Spain, UK) lead in renewable share growth rate
- Major fossil fuel economies (US, Russia, China) have large absolute renewable additions but negligible share growth
- Policy interventions (Germany's Energiewende, Spain's wind subsidy programs) produce measurable results within 5–10 years — visible in the data

### 6.3 For Financial Services

Energy independence metrics derived from the balance ratio heatmap inform:
- **Sovereign credit risk** — energy-importing nations are exposed to commodity price shocks
- **Geopolitical risk** — energy export dependency (Russia→Europe pipeline relationships) is quantifiable from this data
- **ESG scoring** — renewable share trajectory data is a direct input to environmental scoring models

---

## 7. Lessons Learned

### 7.1 Parsing Compound Fields Before Any Analysis

The `commodity_transaction` field could not be aggregated without first splitting it into product and flow components. Any chart built before this parsing step would produce meaningless groupings — for example, "total production" would include exports labeled "- Exports" in the same bucket as actual production records. This is a data quality issue in the schema design, not in the values themselves.

### 7.2 Mixed Units Require Explicit Scope Limiting

Directly summing Terajoules + metric tons + kWh produces a mathematically valid but physically meaningless number. The project handled this by clearly labelling visualisations as "mixed units" and using the data for trend direction (is production growing?) rather than absolute comparisons (how many Joules of energy total?). In a production analytics system, unit conversion using calorific values would be required before cross-category comparison.

### 7.3 Temporal Data Leakage

Random train-test splitting on time-series data can produce a test set containing years 1992, 1998, 2001 while the training set contains 2013 and 2014. The model would then be evaluated on how well it "predicts" historical data when it has seen future data — an unrealistically favourable evaluation. Year-stratified splitting enforces the temporal ordering that makes a forecast meaningful.

### 7.4 Lag Features as the Core Time-Series Signal

The model's most important feature was `lag_1` — simply the previous year's production value. This reflects the fundamental physics and economics of energy infrastructure: you cannot build a nuclear plant in a year; natural gas production ramps slowly. Tomorrow's production is highly predictable from yesterday's production. This autoregressive property is the primary signal in any energy forecasting problem, and ignoring it in favour of more complex engineered features would significantly underperform.

---

## 8. Limitations and Future Work

### 8.1 Limitations

- Dataset ends 2014 — post-2015 renewable surge (solar cost collapse, Paris Agreement) not captured
- Mixed units prevent absolute cross-category comparison without calorific conversion data
- Country aggregates (e.g., "World", "OECD") in the dataset inflate some country-level metrics
- No economic or policy covariates — GDP, carbon prices, subsidy levels are strong predictors not included

### 8.2 Future Work

- Convert all quantities to common energy unit (Exajoules) using standard calorific conversion factors
- Add economic covariates (GDP per capita, oil price) to improve model accuracy
- Implement ARIMA and Prophet as baseline time-series comparators
- Build country-level renewable transition dashboards using Plotly for interactive stakeholder reporting
- Extend to post-2014 data using IEA World Energy Statistics for current-state analysis

---

## 9. Conclusion

This project successfully analyses 25 years of global energy flows across 243 countries, delivering both rich descriptive insights and a production-ready XGBoost forecasting model achieving R²=0.9312, MAPE=7.85% — all four benchmarks passed. The renewable transition analysis reveals a clear bifurcation: European policy-driven nations (Germany, Spain) show steep renewable share trajectories, while fossil-fuel-endowed major producers show minimal share change despite large absolute additions.

The project's most important methodological contributions are: the compound field parsing strategy for `commodity_transaction`, the contextual mixed-units handling, the temporal train-test split design, and the lag-feature-dominated forecasting approach that reflects the genuine physics of energy infrastructure. These principles are directly transferable to any time-series forecasting problem in commodities, utilities, or macroeconomic analytics.

---

*Report prepared as part of MS Business Analytics portfolio — Mercy University New York*
