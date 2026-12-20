# DESSERTATION-HARSHDEEP
A quantitative research project investigating the relationship between Energy Performance Certificates (EPCs) and residential property prices in Manchester (2021–2025), using 24,702 transactions, hedonic regression, statistical analysis, robustness testing, and out-of-sample predictive modelling in Python.


# Does Energy Efficiency Command a Price Premium?
### A Quantitative Analysis of EPC Characteristics and Residential Sales Prices in Manchester (2021–2025)

## Project Overview

This repository contains the datasets, Python source code, statistical analysis, regression models, visualisations and analytical outputs developed for a dissertation investigating the relationship between residential energy efficiency and property sale prices in Manchester, United Kingdom.

The research examines whether Energy Performance Certificate (EPC) scores are associated with residential property prices after controlling for structural, locational and temporal characteristics. It also evaluates whether incorporating energy-efficiency information improves the explanatory power and out-of-sample predictive performance of hedonic property pricing models.

The study follows a quantitative, observational research design using 24,702 residential property transactions recorded between 2021 and 2025.

## Research Objectives

- Investigate the relationship between energy efficiency and residential property sale prices.
- Examine the statistical characteristics of residential transactions and EPC ratings.
- Develop baseline and EPC-extended hedonic regression models.
- Estimate the conditional property price premium associated with higher energy-efficiency scores.
- Evaluate model reliability through regression diagnostics and robustness analysis.
- Assess the incremental predictive contribution of EPC information using chronological out-of-sample evaluation.

## Research Questions

**RQ1:** Is there a statistically significant relationship between EPC energy-efficiency scores and residential sale prices after controlling for structural, locational and temporal property characteristics?

**RQ2:** Does incorporating EPC-derived information improve the explanatory and out-of-sample predictive performance of a baseline residential property pricing model?

## Research Hypotheses

- **H1:** Higher EPC energy-efficiency scores are positively associated with residential sale prices after controlling for relevant property characteristics.
- **H2:** Incorporating EPC-derived characteristics improves the explanatory power and out-of-sample predictive accuracy of the baseline hedonic model.

## Data Sources and Licensing

The original datasets were downloaded between 14 and 15 November 2026. The complete 2021 Price Paid Data file used for end-to-end verification was downloaded on 18 December 2026.

### 1. HM Land Registry – Price Paid Data

Provides residential property transaction information, including:

- Residential sale prices
- Transaction dates
- Property types
- Postcodes
- Tenure classifications
- New-build status
- Administrative district

**Publisher:** HM Land Registry  
**Data period:** 2021–2025  
**Download period:** 14–15 November 2026; replacement 2021 file downloaded on 18 December 2026.
**Original records:** 5,145,851 (historical extraction summary)  
**Licence:** Open Government Licence v3.0, subject to additional third-party licensing restrictions.

**Official source:** https://www.gov.uk/government/statistical-data-sets/price-paid-data-yearly-file

### 2. Domestic Energy Performance Certificate Data

Provides residential energy-efficiency and structural property information, including:

- EPC numerical energy-efficiency scores
- EPC ratings from A to G
- Total floor area
- Construction age
- Number of habitable rooms
- Building form
- EPC lodgement dates

**Publisher:** Ministry of Housing, Communities and Local Government (MHCLG)  
**Data period:** 2011–2025  
**Download period:** 14–15 November 2026  
**Original records:** 271,252  
**Local authority:** Manchester (E08000003)  
**Licence:** Open Government Licence v3.0 for non-address data, subject to additional licensing restrictions on address-related information.

**Official source:** https://get-energy-performance-data.communities.gov.uk/

### Data Licensing and Availability

Raw address-level datasets and private matching records are not publicly redistributed due to applicable licensing and data-protection considerations. The original datasets are retained for verification, subject to applicable access and licensing requirements.


## Dataset Overview

| Characteristic | Details |
|---|---|
| Study area | Manchester Local Authority, UK |
| Transaction period | 2021–2025 |
| EPC collection period | 2011–2025 |
| Initial linked dataset | 24,704 transactions |
| Final analytical dataset | 24,702 transactions |
| Training dataset | 20,124 transactions |
| Testing dataset | 4,578 transactions |
| Mean residential sale price | £281,007 |
| Median residential sale price | £248,250 |
| Mean EPC score | 69.33 |
| Median EPC score | 70 |
| Mean floor area | 84.13 m² |
| Research design | Quantitative and observational |

The geographical scope is restricted to Manchester Local Authority rather than the wider Greater Manchester region.

## Research Methodology

The research follows a structured analytical workflow comprising the following stages:

### 1. Data Acquisition and Record Linkage

- Collection of residential transaction data and domestic EPC records.
- Standardisation of property addresses and postcodes.
- Matching residential transactions with corresponding EPC records.
- Selection of eligible EPC certificates lodged before or on the transaction date and within the preceding ten years.

### 2. Data Cleaning and Preprocessing

- Missing-value analysis.
- Investigation of identical records.
- Validation of property characteristics.
- Identification and treatment of implausible observations.
- Outlier screening using the interquartile range (IQR) method.
- Retention of plausible extreme observations.

### 3. Feature Engineering

- Natural logarithmic transformation of residential sale prices.
- Construction of temporal variables.
- Property characteristic preparation.
- Missing-value indicators.
- Preparation of structural, locational and temporal model variables.

### 4. Exploratory Data Analysis

- Descriptive statistical analysis.
- Distribution analysis of residential property prices.
- EPC rating and score comparisons.
- Property characteristic visualisation.
- Pearson correlation analysis.
- Examination of annual and monthly market trends.

### 5. Hedonic Regression Modelling

The research compares two principal ordinary least squares (OLS) regression specifications:

**Baseline Hedonic Model**

Includes structural, locational and temporal property characteristics without the EPC energy-efficiency score.

**EPC-Extended Hedonic Model**

Includes the baseline characteristics together with the continuous EPC energy-efficiency score to assess its incremental explanatory contribution.

An additional categorical EPC model evaluates differences across EPC bands, using band D as the reference category.

### 6. Regression Diagnostics and Robustness Analysis

The reliability and stability of the regression estimates are examined using:

- Koenker–Breusch–Pagan heteroskedasticity testing
- Jarque–Bera residual normality testing
- Variance Inflation Factors (VIF)
- HC1 heteroskedasticity-robust standard errors
- Residual analysis
- Leverage and Cook's distance
- Alternative missing-value treatments
- Complete-case analysis
- Extreme-price sensitivity analysis
- Influential-observation analysis
- Postcode-clustered standard errors
- Alternative model specifications

### 7. Predictive Modelling and Evaluation

A chronological train-test split is implemented to assess out-of-sample predictive performance and minimise information leakage.

| Dataset | Period | Transactions | Percentage |
|---|---|---:|---:|
| Training | 2021–2024 | 20,124 | 81.47% |
| Testing | 2025 | 4,578 | 18.53% |
| Total | 2021–2025 | 24,702 | 100% |

Data-dependent preprocessing parameters are estimated using training observations only.

Predicted logarithmic sale prices are converted into pounds sterling using Duan's smearing correction.

Model performance is evaluated using:

- Coefficient of Determination (R²)
- Adjusted R²
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- Median Absolute Error
- Akaike Information Criterion (AIC)
- Bayesian Information Criterion (BIC)

## Research Variables

| Variable | Analytical Role |
|---|---|
| Log residential sale price | Dependent variable |
| EPC numerical score | Primary independent variable |
| EPC rating | Categorical robustness variable |
| Total floor area | Structural control |
| Habitable rooms | Structural control |
| Property type | Structural control |
| Construction age | Structural control |
| Tenure | Structural control |
| New-build status | Structural control |
| Missing-room indicator | Missing-data control |
| Postcode sector | Locational control |
| Sale year and month | Explanatory temporal controls |
| Monthly time trend | Predictive temporal control |

## Key Research Findings

The research identifies a positive and statistically significant conditional association between residential energy efficiency and property sale prices.

| Statistical Measure | Result |
|---|---:|
| EPC regression coefficient | 0.001231 |
| HC1 robust standard error | 0.000205 |
| t-statistic | 5.9992 |
| p-value | 2.01 × 10⁻⁹ |
| Estimated price difference per 10 EPC points | 1.24% |
| 95% confidence interval for the price difference | 0.83%–1.65% |
| Incremental explanatory R² | 0.000440 |

A ten-point higher EPC score is associated with approximately 1.24% higher conditional geometric mean sale prices after controlling for structural, locational and temporal characteristics.

Robustness analysis identifies positive estimates across eleven alternative model specifications, ranging from approximately 1.06% to 1.58% per ten-point difference in EPC score.

## Explanatory Model Comparison

| Performance Metric | Baseline Model | EPC-Extended Model |
|---|---:|---:|
| Observations | 24,702 | 24,702 |
| R² | 0.756320 | 0.756760 |
| Adjusted R² | 0.754872 | 0.755304 |
| AIC | -1284.055 | -1326.668 |
| BIC | -91.203 | -125.701 |
| RMSE (log price) | 0.234364 | 0.234152 |
| MAE (log price) | 0.163656 | 0.163304 |

The inclusion of EPC information improves explanatory R² by 0.044 percentage points, indicating a statistically meaningful but relatively small additional explanatory contribution.

## Out-of-Sample Predictive Performance

| Evaluation Metric | Baseline Model | EPC-Extended Model |
|---|---:|---:|
| Log MAE | 0.163932 | 0.163266 |
| Log RMSE | 0.243603 | 0.243400 |
| Log R² | 0.725114 | 0.725572 |
| GBP MAE | £55,661.57 | £55,723.63 |
| GBP RMSE | £265,495.20 | £272,498.89 |
| GBP R² | -1.549701 | -1.685996 |
| Median absolute error | £31,897.58 | £31,699.54 |
| MAPE | 20.18% | 20.16% |

Although EPC information marginally improves logarithmic prediction metrics, it does not consistently improve predictive accuracy in monetary terms. Primary GBP-based error metrics deteriorate following the inclusion of the EPC score.

## Hypothesis Evaluation

| Hypothesis | Decision |
|---|---|
| H1: Positive EPC-price association | Supported |
| H2: Improved explanatory and predictive performance | Partially supported |

The findings suggest that energy efficiency provides supplementary property valuation information rather than serving as a dominant determinant of residential sale prices.

## Repository Structure

    DESSERTATION-HARSHDEEP/
    |
    |-- figures/
    |-- outputs/
    |-- tables/
    |
    |-- Manchester_Final_Research_Dataset_2021_2025.csv
    |-- cleaned_dataset.csv
    |-- feature_engineered_dataset.csv
    |-- working_dataset.csv
    |
    |-- code_file.py
    |-- README.md

## Repository File Description

| File or Directory | Description |
|---|---|
| `code_file.py` | Main Python script containing the analytical workflow. |
| `Manchester_Final_Research_Dataset_2021_2025.csv` | Original linked research dataset. |
| `cleaned_dataset.csv` | Dataset produced following data cleaning and validation. |
| `feature_engineered_dataset.csv` | Dataset containing engineered analytical features. |
| `working_dataset.csv` | Intermediate dataset used during the research workflow. |
| `figures/` | Research visualisations and statistical figures. |
| `tables/` | Statistical summaries and model evaluation tables. |
| `outputs/` | Generated analytical outputs and research results. |
| `README.md` | Project documentation and reproduction instructions. |

## Technologies and Libraries

The research is implemented using Python and the following analytical libraries:

- Pandas — data manipulation and preprocessing
- NumPy — numerical computations
- Matplotlib — statistical visualisation
- Seaborn — exploratory data visualisation
- SciPy — statistical analysis and hypothesis testing
- Statsmodels — econometric modelling and regression diagnostics
- Scikit-learn — predictive modelling and performance evaluation

## Installation and Execution

### Step 1: Clone the Repository

    git clone https://github.com/harshdeepsingh21548/DESSERTATION-HARSHDEEP.git

    cd DESSERTATION-HARSHDEEP

### Step 2: Install Python Dependencies

Ensure Python is installed on your system.

Install the analytical libraries:

    pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn

### Step 3: Execute the Analysis

From the repository root directory, run:

    python code_file.py

Ensure that the original linked dataset is available in the repository root directory before executing the script.

### Step 4: Review the Results

Review the generated analytical outputs, statistical tables and visualisations within the relevant output directories, including:

    outputs/
    outputs/figures/
    outputs/tables/

## Research Visualisations

The research includes visualisations covering:

- Missing-value distribution
- Numerical outlier screening
- Residential sale price distributions
- Median residential sale prices by EPC rating
- Pearson correlation matrices
- Adjusted EPC price differences with confidence intervals
- Robustness and sensitivity analysis
- Adjusted price differences across EPC categories
- Prediction error concentration

These visualisations support the interpretation and evaluation of the statistical findings presented in the dissertation.

## Research Reproducibility

This repository supports transparency and reproducibility by providing the linked analytical dataset, original data extraction scripts, original and audited record-linkage scripts, preprocessing procedures, statistical analysis code and research outputs.

The dataset construction scripts document geographical selection, residential transaction eligibility, address normalisation, EPC certificate validity checks and property-type compatibility.

All five annual Price Paid Data files and the domestic EPC source dataset have been validated. The complete extraction and record-linkage workflow was successfully reproduced, generating 27,344 eligible residential transactions and 24,704 matched records, with a matching rate of 90.35%. The regenerated research dataset is identical to the original linked dataset, as confirmed through SHA-256 verification.

## Research Limitations

- The study is observational and does not establish causal relationships.
- Findings are geographically restricted to Manchester Local Authority.
- Potential record-linkage errors and sample-selection bias may influence the findings.
- Unobserved property condition, refurbishment quality and neighbourhood characteristics may affect estimated relationships.
- Missing habitable-room information limits the completeness of certain property characteristics.
- Extreme prediction errors reduce the practical reliability of monetary property valuation estimates.
- Further external validation is required before operational application.

## Ethical Considerations and Data Usage

The research uses secondary administrative data obtained from official UK government sources. Full property addresses are excluded from the analytical dataset according to the dissertation's documented privacy approach.

Users must comply with the applicable data licensing, attribution and data protection requirements associated with the original data providers.

The research outputs are intended for academic and analytical purposes and should not be treated as independently validated professional property valuations.

## Conclusion

This research demonstrates that residential energy efficiency is positively associated with property sale prices in Manchester. However, its incremental explanatory contribution is relatively small, and its predictive benefits are inconsistent.

The findings highlight the importance of distinguishing statistical significance, economic relevance and practical predictive utility when incorporating energy-efficiency information into residential property valuation models.

## Author

**Harshdeep Singh**


The research acknowledges HM Land Registry and the UK Government's domestic Energy Performance Certificate database for providing the administrative data used in this study.
