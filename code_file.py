# %% [markdown]
# # Step 1: Data Cleaning and Preprocessing
#
# Audit the linked Manchester residential sales dataset, check data
# quality and apply the previously selected cleaning rules. Preserve
# source data and export audit tables, figures and the cleaned dataset.
# Retain identical rows without transaction identifiers and plausible
# extreme observations. Leave missing rooms unimputed until modelling.
# The floor-area and room-count rules are study-specific heuristics;
# their effects should be assessed in subsequent sensitivity analysis.

# %%

# 1. Import libraries and load the original dataset
import seaborn as sns
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

pd.set_option("display.max_columns", None)
base_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
source = base_dir / "Manchester_Final_Research_Dataset_2021_2025.csv"
out = base_dir / "outputs"
figures = out / "figures"
tables = out / "tables"
for folder in (figures, tables):
    folder.mkdir(parents=True, exist_ok=True)

df_original = pd.read_csv(source)
df = df_original.copy(deep=True)
print(f"Original dataset: {len(df):,} rows, {df.shape[1]} columns")


# 2. Audit data completeness and structure
quality = pd.DataFrame({
    "Data_Type": df.dtypes.astype(str),
    "Missing_Count": df.isna().sum(),
    "Missing_Percentage": df.isna().mean() * 100,
    "Unique_Values": df.nunique()
})

quality.to_csv(tables / "initial_data_quality.csv")

missing = quality.loc[quality["Missing_Count"] > 0, "Missing_Percentage"]
if not missing.empty:
    ax = missing.plot.bar(figsize=(8, 4), title="Missing Values by Variable")
    ax.set_ylabel("Missing values (%)")
    ax.set_xlabel("Variable")
    ax.bar_label(ax.containers[0], fmt="%.2f%%", padding=3)
    ax.set_ylim(0, max(1, missing.max() * 1.2))
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(figures / "01_missing_values.png", dpi=300, bbox_inches="tight")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close()

# 3. Investigate identical records without automatically removing them
identical = df.loc[df.duplicated(keep=False)].sort_values(["sale_year", "sale_month"])
print(f"Additional identical rows: {df.duplicated().sum():,}")
print(f"All rows in identical groups: {len(identical):,}")
identical.to_csv(tables / "duplicate_records_audit.csv", index=False)


# 4. Validate key values and consistency
construction_year = pd.to_numeric(df["construction_age_band"], errors="coerce")
expected_rating = pd.cut(df["epc_score"],
    bins=[-np.inf, 20, 38, 54, 68, 80, 91, np.inf],
    labels=list("GFEDCBA")).astype("string")
valid_price = df["sale_price_gbp"].gt(0)
expected_log = np.log(df["sale_price_gbp"].where(valid_price))
checks = {
    "Non-positive or missing sale price": ~valid_price,
    "Invalid sale year": ~df["sale_year"].between(2021, 2025),
    "Invalid sale month": ~df["sale_month"].between(1, 12),
    "Non-positive or missing floor area": ~df["total_floor_area_sqm"].gt(0),
    "Invalid EPC rating": ~df["epc_rating"].isin(list("ABCDEFG")),
    "EPC score-band mismatch": df["epc_rating"].ne(expected_rating).fillna(True),
    "Future numeric construction year": construction_year.gt(df["sale_year"]),
    "Future EPC lodgement year": df["epc_lodgement_year"].gt(df["sale_year"]),
    "Negative EPC age": df["epc_age_at_sale_days"].lt(0),
    "Incorrect log sale price": ~np.isclose(df["log_sale_price"], expected_log),
    "Very small floor area (review only)": df["total_floor_area_sqm"].le(15),
    "High room count (review only)": df["habitable_rooms"].gt(15)
}
validation = pd.DataFrame([
    {"Check": label, "Affected_Records": int(np.sum(mask))}
    for label, mask in checks.items()
])

validation.to_csv(tables / "data_validation_report.csv", index=False)

# 5. Screen numerical outliers using the IQR method (descriptive only)
numeric = ["sale_price_gbp", "epc_score", "total_floor_area_sqm",
           "habitable_rooms", "epc_age_at_sale_days"]
records = []
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for col, ax in zip(numeric, axes.flat):
    v = df[col].dropna()
    q1, q3 = v.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flagged = (v < lo) | (v > hi)
    records.append({"Variable": col, "Minimum": v.min(), "Maximum": v.max(),
                    "Q1": q1, "Q3": q3, "IQR": iqr, "Lower_Bound": lo,
                    "Upper_Bound": hi, "Outlier_Count": int(flagged.sum()),
                    "Outlier_Percentage": flagged.mean() * 100})
    try:
        ax.boxplot(v, orientation="horizontal")
    except TypeError:
        ax.boxplot(v, vert=False)
    if col == "sale_price_gbp":
        ax.xaxis.set_major_formatter(StrMethodFormatter("£{x:,.0f}"))
    ax.set_title(col.replace("_", " ").title())
axes.flat[-1].set_visible(False)
fig.suptitle("Numerical Outlier Screening")
fig.tight_layout()
fig.savefig(figures / "02_outlier_detection.png", dpi=300, bbox_inches="tight")
if plt.get_backend().lower() != "agg":
    plt.show()
plt.close(fig)
outliers = pd.DataFrame(records)

outliers.to_csv(tables / "outlier_report.csv", index=False)

# 6. Review suspicious observations
review_mask = (construction_year.gt(df["sale_year"]) |
               df["total_floor_area_sqm"].le(15) |
               df["habitable_rooms"].gt(15))
review = df.loc[review_mask].copy()

review.to_csv(tables / "observations_for_review.csv", index=False)

# 7. Apply documented cleaning decisions to a fresh working copy
# The original dataset remains unchanged.
df_clean = df_original.copy(deep=True)
for col in df_clean.select_dtypes(include=["object", "string"]).columns:
    df_clean[col] = df_clean[col].str.strip()

construction_year = pd.to_numeric(df_clean["construction_age_band"], errors="coerce")
invalid_construction = construction_year.gt(df_clean["sale_year"])
small_area = df_clean["total_floor_area_sqm"].le(15)
area_per_room = df_clean["total_floor_area_sqm"] / df_clean["habitable_rooms"].replace(0, np.nan)
invalid_rooms = df_clean["habitable_rooms"].gt(15) & area_per_room.lt(3) & ~small_area

# Keep original row indices in audit files for subsequent sensitivity analysis.
for mask, filename in [
    (invalid_construction, "invalid_construction_records.csv"),
    (small_area, "small_floor_area_records.csv"),
    (invalid_rooms, "invalid_room_count_records.csv"),
]:
    df_clean.loc[mask].to_csv(tables / filename, index_label="original_row_index")

# Future numeric years are invalid; exact construction year is unknown.
df_clean.loc[invalid_construction, "construction_age_band"] = "Unknown"
# Implausible room measurements are treated as missing, not guessed.
df_clean.loc[invalid_rooms, "habitable_rooms"] = np.nan
# Exclude very small floor areas from the primary analysis only.
df_clean = df_clean.loc[~small_area].copy()
df_clean["habitable_rooms_missing"] = df_clean["habitable_rooms"].isna().astype(int)
df_clean["log_sale_price"] = np.log(df_clean["sale_price_gbp"])

# 8. Validate the cleaned sample before proceeding to Step 2.
remaining_invalid_years = int((pd.to_numeric(df_clean["construction_age_band"], errors="coerce") > df_clean["sale_year"]).sum())
assert remaining_invalid_years == 0, "Invalid construction years remain."
assert (df_clean["sale_price_gbp"] > 0).all(), "Invalid sale price."
assert (df_clean["total_floor_area_sqm"] > 15).all(), "Flagged floor areas remain."
assert df_clean["sale_year"].between(2021, 2025).all()
assert df_clean["sale_month"].between(1, 12).all()
assert df_clean["epc_rating"].isin(list("ABCDEFG")).all()
assert df_clean["epc_rating"].eq(expected_rating.loc[df_clean.index]).all()
assert df_clean["epc_lodgement_year"].le(df_clean["sale_year"]).all()
assert df_clean["epc_age_at_sale_days"].ge(0).all()
assert np.isfinite(df_clean["log_sale_price"]).all()
assert len(df_clean) == len(df_original) - int(small_area.sum())
assert df_clean.loc[invalid_rooms[invalid_rooms].index, "habitable_rooms"].isna().all()

cleaning_log = pd.DataFrame([
    ["Invalid construction year", int(invalid_construction.sum()), "Set to Unknown"],
    ["Floor area <= 15 sqm", int(small_area.sum()), "Exclude from primary analysis; retain for sensitivity"],
    ["Room count > 15 and area per room < 3 sqm", int(invalid_rooms.sum()), "Set rooms to missing; retain transaction"],
    ["Additional identical rows", int(df_original.duplicated().sum()), "Retain; identity cannot be verified"],
    ["IQR outliers", int(0), "No exclusions based solely on IQR"],
], columns=["Rule", "Affected_or_excluded_records", "Action"])
cleaning_log.to_csv(tables / "cleaning_decisions.csv", index=False)
final_quality = pd.DataFrame({
    "Missing_Count": df_clean.isna().sum(),
    "Missing_Percentage": df_clean.isna().mean() * 100,
    "Data_Type": df_clean.dtypes.astype(str),
})
final_quality.to_csv(tables / "final_data_quality.csv")
cleaning_summary = pd.DataFrame({
    "Metric": ["Original records", "Final records", "Removed records",
               "Remaining invalid construction years", "Missing habitable rooms",
               "Final dataset columns"],
    "Value": [len(df_original), len(df_clean), len(df_original) - len(df_clean),
              remaining_invalid_years, int(df_clean["habitable_rooms"].isna().sum()),
              df_clean.shape[1]],
})
cleaning_summary.to_csv(tables / "final_cleaning_summary.csv", index=False)
cleaning_summary.to_csv(tables / "cleaning_summary.csv", index=False)
df_clean.to_csv(out / "cleaned_dataset.csv", index=False)
print("\nSTEP 1: DATA CLEANING COMPLETED")
print(cleaning_summary.to_string(index=False))
print("Cleaned dataset exported successfully.")

# %% [markdown]
# # Step 2: Feature Engineering
#
# This step transforms the cleaned Manchester residential
# property dataset into an analytical dataset suitable for
# hedonic regression and predictive modelling.
#
# Objectives:
# - Prepare the logarithmic dependent variable.
# - Standardise structural and categorical property features.
# - Generate temporal features for predictive modelling.
# - Prepare continuous and categorical EPC variables.
# - Define baseline, extended and robustness model predictors.
# - Prevent target leakage during predictive analysis.
# - Export the feature-engineered dataset.

# %%


# ============================================================
# STEP 2: FEATURE ENGINEERING
# ============================================================

# 1. Prepare analytical dataset

df_features = df_clean.copy(deep=True)

# Ensure previous cleaning has been completed

assert not (
    pd.to_numeric(
        df_features["construction_age_band"],
        errors="coerce"
    ) > df_features["sale_year"]
).any(), "Complete Step 1: invalid construction years remain."

assert (
    df_features["total_floor_area_sqm"] > 15
).all(), "Complete Step 1: flagged floor areas remain."


# 2. Dependent variable

df_features["log_sale_price"] = np.log(
    df_features["sale_price_gbp"]
)


# 3. Property type transformation

property_type_mapping = {
    "D": "Detached",
    "S": "Semi-Detached",
    "T": "Terraced",
    "F": "Flat"
}

df_features["property_type"] = (
    df_features["ppd_property_type"]
    .str.strip()
    .str.upper()
    .map(property_type_mapping)
)


# 4. Tenure transformation

tenure_mapping = {
    "F": "Freehold",
    "L": "Leasehold"
}

df_features["tenure"] = (
    df_features["ppd_tenure"]
    .str.strip()
    .str.upper()
    .map(tenure_mapping)
)


# 5. New-build indicator

df_features["new_build"] = (
    df_features["ppd_new_build"]
    .str.strip()
    .str.upper()
    .map({"Y": 1, "N": 0})
)


# 6. Construction age and geographical features

df_features["construction_age_band"] = (
    df_features["construction_age_band"]
    .fillna("Unknown")
    .astype(str)
    .str.strip()
)

df_features["postcode_sector"] = (
    df_features["postcode_sector"]
    .astype(str)
    .str.upper()
    .str.strip()
)


# 7. Temporal features

# January 2021 = 0
# December 2025 = 59

df_features["time_trend"] = (
    (df_features["sale_year"] - 2021) * 12
    + df_features["sale_month"] - 1
)

df_features["sale_quarter"] = (
    (df_features["sale_month"] - 1) // 3 + 1
)

df_features["sale_period"] = pd.to_datetime({
    "year": df_features["sale_year"],
    "month": df_features["sale_month"],
    "day": 1
})


# 8. EPC feature preparation

df_features["epc_score"] = pd.to_numeric(
    df_features["epc_score"],
    errors="raise"
)

df_features["epc_rating"] = (
    df_features["epc_rating"]
    .astype(str)
    .str.upper()
    .str.strip()
)

# Descriptive EPC efficiency categories

df_features["epc_efficiency_group"] = np.select(
    [
        df_features["epc_rating"].isin(["A", "B"]),
        df_features["epc_rating"].isin(["C", "D"]),
        df_features["epc_rating"].isin(["E", "F", "G"])
    ],
    [
        "High Efficiency",
        "Medium Efficiency",
        "Low Efficiency"
    ],
    default="Unknown"
)


# 9. Missing-value indicator

df_features["habitable_rooms_missing"] = (
    df_features["habitable_rooms"]
    .isna()
    .astype(int)
)

# Missing room counts are preserved.
# Predictive imputation will be fitted on training data only.


# 10. Additional descriptive features

df_features["price_per_sqm"] = (
    df_features["sale_price_gbp"]
    / df_features["total_floor_area_sqm"]
)

df_features["epc_age_at_sale_years"] = (
    df_features["epc_age_at_sale_days"] / 365.25
)

# Price per square metre is for descriptive analysis only.
# It must not be included as a predictive feature.


# ============================================================
# MODEL FEATURE SPECIFICATIONS
# ============================================================

target_variable = "log_sale_price"

numerical_controls = [
    "total_floor_area_sqm",
    "habitable_rooms",
    "habitable_rooms_missing",
    "new_build"
]

categorical_controls = [
    "property_type",
    "tenure",
    "construction_age_band",
    "postcode_sector"
]

explanatory_temporal_controls = [
    "sale_year",
    "sale_month"
]

predictive_temporal_controls = [
    "time_trend",
    "sale_month"
]


# Model 1: Baseline Hedonic OLS

baseline_features = (
    numerical_controls
    + categorical_controls
    + explanatory_temporal_controls
)


# Model 2: Extended Hedonic OLS

extended_features = (
    baseline_features + ["epc_score"]
)


# Model 3: Categorical EPC Robustness Model

categorical_epc_features = (
    baseline_features + ["epc_rating"]
)


# Model 4: Predictive Baseline

predictive_baseline_features = (
    numerical_controls
    + categorical_controls
    + predictive_temporal_controls
)


# Model 5: Predictive Extended

predictive_extended_features = (
    predictive_baseline_features + ["epc_score"]
)


# Categorical feature definitions

explanatory_categorical_features = (
    categorical_controls
    + ["sale_year", "sale_month"]
)

predictive_categorical_features = (
    categorical_controls
    + ["sale_month"]
)

categorical_epc_categorical_features = explanatory_categorical_features + ["epc_rating"]


# ============================================================
# FEATURE VALIDATION
# ============================================================

assert df_features["property_type"].notna().all()
assert df_features["tenure"].notna().all()
assert df_features["new_build"].isin([0, 1]).all()
assert df_features["epc_rating"].isin(list("ABCDEFG")).all()
assert df_features["time_trend"].between(0, 59).all()
assert np.isfinite(df_features["epc_score"]).all()
assert np.isfinite(df_features["log_sale_price"]).all()
assert np.isfinite(df_features["price_per_sqm"]).all()

assert len(df_features) == len(df_clean)

# Prevent target leakage

excluded_predictors = {
    "sale_price_gbp",
    "log_sale_price",
    "price_per_sqm"
}

model_feature_sets = [
    baseline_features,
    extended_features,
    categorical_epc_features,
    predictive_baseline_features,
    predictive_extended_features
]

for features in model_feature_sets:

    assert not excluded_predictors.intersection(features)
    assert set(features).issubset(df_features.columns)


# ============================================================
# FEATURE ENGINEERING SUMMARY
# ============================================================

feature_summary = pd.DataFrame({
    "Variable": df_features.columns,
    "Data_Type": df_features.dtypes.astype(str).values,
    "Missing_Values": df_features.isna().sum().values,
    "Unique_Values": df_features.nunique().values
})

model_names = [
    "Baseline Hedonic OLS",
    "Extended Hedonic OLS",
    "Categorical EPC OLS",
    "Predictive Baseline",
    "Predictive Extended"
]

model_summary = pd.DataFrame({
    "Model": model_names,
    "Number_of_Features": [
        len(features)
        for features in model_feature_sets
    ],
    "Predictors": [
        ", ".join(features)
        for features in model_feature_sets
    ]
})


# ============================================================
# EXPORT RESULTS
# ============================================================

df_features.to_csv(
    out / "feature_engineered_dataset.csv",
    index=False
)

feature_summary.to_csv(
    tables / "feature_engineering_summary.csv",
    index=False
)

model_summary.to_csv(
    tables / "model_feature_specifications.csv",
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("STEP 2: FEATURE ENGINEERING COMPLETED")
print("=" * 65)

print(f"Total observations: {len(df_features):,}")
print(f"Original columns: {df_clean.shape[1]}")
print(f"Final columns: {df_features.shape[1]}")

print(
    f"New features: "
    f"{df_features.shape[1] - df_clean.shape[1]}"
)

print(
    f"Missing habitable rooms: "
    f"{df_features['habitable_rooms'].isna().sum():,}"
)

print("\nModel Specifications:")

print(
    model_summary[
        ["Model", "Number_of_Features"]
    ].to_string(index=False)
)

print("\nAll feature validation checks passed.")
print("Feature-engineered dataset exported successfully.")
print("=" * 65)

# %% [markdown]
# # Step 3: Descriptive Statistical Analysis
#
# This stage examines the statistical characteristics of the
# cleaned Manchester residential property dataset.
#
# Objectives:
# - Calculate descriptive statistics for numerical variables.
# - Examine the distribution of categorical variables.
# - Compare residential sale prices across EPC ratings.
# - Analyse property prices by structural characteristics.
# - Examine annual and monthly market trends.
# - Assess sample composition and missing-value patterns.
# - Generate statistical tables for Chapter 4.
#
# Descriptive comparisons represent unadjusted associations
# and should not be interpreted as causal price premiums.

# %%

import pandas as pd
import numpy as np
from pathlib import Path

tables = Path("outputs/tables")
tables.mkdir(parents=True, exist_ok=True)

df_analysis = df_features.copy(deep=True)

# ============================================================
# 1. NUMERICAL DESCRIPTIVE STATISTICS
# ============================================================

numerical_variables = [
    "sale_price_gbp",
    "log_sale_price",
    "epc_score",
    "total_floor_area_sqm",
    "habitable_rooms",
    "price_per_sqm",
    "epc_age_at_sale_days"
]

numerical_statistics = df_analysis[
    numerical_variables
].describe(
    percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
).T

numerical_statistics["Median"] = (
    df_analysis[numerical_variables].median()
)

numerical_statistics["Skewness"] = (
    df_analysis[numerical_variables].skew()
)

numerical_statistics["Kurtosis"] = (
    df_analysis[numerical_variables].kurtosis()
)

numerical_statistics["Missing_Count"] = (
    df_analysis[numerical_variables].isna().sum()
)

numerical_statistics["Missing_Percentage"] = (
    df_analysis[numerical_variables].isna().mean() * 100
)

numerical_statistics = numerical_statistics.round(4)

numerical_statistics.to_csv(
    tables / "descriptive_numerical_statistics.csv"
)


# ============================================================
# 2. CATEGORICAL FREQUENCY ANALYSIS
# ============================================================

categorical_variables = [
    "epc_rating",
    "property_type",
    "tenure",
    "new_build",
    "construction_age_band",
    "postcode_sector",
    "epc_built_form",
    "epc_efficiency_group",
    "sale_year",
    "sale_month"
]

frequency_tables = []

for variable in categorical_variables:

    frequency = (
        df_analysis[variable]
        .value_counts(dropna=False)
        .rename_axis("Category")
        .reset_index(name="Frequency")
    )

    frequency["Percentage"] = (
        frequency["Frequency"]
        / len(df_analysis) * 100
    ).round(2)

    frequency.insert(0, "Variable", variable)

    frequency_tables.append(frequency)

categorical_statistics = pd.concat(
    frequency_tables,
    ignore_index=True
)

categorical_statistics.to_csv(
    tables / "categorical_frequency_statistics.csv",
    index=False
)


# ============================================================
# 3. EPC RATING AND SALE PRICE ANALYSIS
# ============================================================

epc_price_summary = (
    df_analysis.groupby("epc_rating")
    .agg(
        Transactions=("sale_price_gbp", "size"),
        Mean_Price_GBP=("sale_price_gbp", "mean"),
        Median_Price_GBP=("sale_price_gbp", "median"),
        Standard_Deviation=("sale_price_gbp", "std"),
        Minimum_Price=("sale_price_gbp", "min"),
        Maximum_Price=("sale_price_gbp", "max"),
        Mean_EPC_Score=("epc_score", "mean"),
        Mean_Floor_Area=("total_floor_area_sqm", "mean"),
        Median_Price_Per_SQM=("price_per_sqm", "median")
    )
    .reindex(list("ABCDEFG"))
)

epc_price_summary["Transaction_Percentage"] = (
    epc_price_summary["Transactions"]
    / len(df_analysis) * 100
)

epc_price_summary = epc_price_summary.round(2)

epc_price_summary.to_csv(
    tables / "epc_rating_price_summary.csv"
)


# ============================================================
# 4. UNADJUSTED PRICE DIFFERENCES RELATIVE TO EPC D
# ============================================================

reference_price = epc_price_summary.loc[
    "D", "Median_Price_GBP"
]

epc_price_comparison = (
    epc_price_summary[
        ["Transactions", "Median_Price_GBP"]
    ].copy()
)

epc_price_comparison["Median_Price_Difference_GBP"] = (
    epc_price_comparison["Median_Price_GBP"]
    - reference_price
)

epc_price_comparison["Median_Price_Difference_Percentage"] = (
    (
        epc_price_comparison["Median_Price_GBP"]
        / reference_price
    ) - 1
) * 100

epc_price_comparison = epc_price_comparison.round(2)

epc_price_comparison.to_csv(
    tables / "unadjusted_epc_price_comparison.csv"
)

# These differences are descriptive and do not control
# for other property characteristics.


# ============================================================
# 5. PROPERTY TYPE ANALYSIS
# ============================================================

property_type_summary = (
    df_analysis.groupby("property_type")
    .agg(
        Transactions=("sale_price_gbp", "size"),
        Mean_Price_GBP=("sale_price_gbp", "mean"),
        Median_Price_GBP=("sale_price_gbp", "median"),
        Standard_Deviation=("sale_price_gbp", "std"),
        Mean_EPC_Score=("epc_score", "mean"),
        Median_Floor_Area=("total_floor_area_sqm", "median"),
        Median_Price_Per_SQM=("price_per_sqm", "median")
    )
)

property_type_summary["Transaction_Percentage"] = (
    property_type_summary["Transactions"]
    / len(df_analysis) * 100
)

property_type_summary = property_type_summary.round(2)

property_type_summary.to_csv(
    tables / "property_type_summary.csv"
)


# ============================================================
# 6. TENURE ANALYSIS
# ============================================================

tenure_summary = (
    df_analysis.groupby("tenure")
    .agg(
        Transactions=("sale_price_gbp", "size"),
        Mean_Price_GBP=("sale_price_gbp", "mean"),
        Median_Price_GBP=("sale_price_gbp", "median"),
        Mean_EPC_Score=("epc_score", "mean"),
        Mean_Floor_Area=("total_floor_area_sqm", "mean")
    )
    .round(2)
)

tenure_summary.to_csv(
    tables / "tenure_summary.csv"
)


# ============================================================
# 7. NEW-BUILD PROPERTY ANALYSIS
# ============================================================

new_build_summary = (
    df_analysis.groupby("new_build")
    .agg(
        Transactions=("sale_price_gbp", "size"),
        Mean_Price_GBP=("sale_price_gbp", "mean"),
        Median_Price_GBP=("sale_price_gbp", "median"),
        Mean_EPC_Score=("epc_score", "mean"),
        Mean_Floor_Area=("total_floor_area_sqm", "mean")
    )
    .round(2)
)

new_build_summary = new_build_summary.rename(
    index={
        0: "Existing Property",
        1: "New-Build Property"
    }
)

new_build_summary.to_csv(
    tables / "new_build_summary.csv"
)


# ============================================================
# 8. CONSTRUCTION AGE ANALYSIS
# ============================================================

construction_age_summary = (
    df_analysis.groupby("construction_age_band")
    .agg(
        Transactions=("sale_price_gbp", "size"),
        Mean_Price_GBP=("sale_price_gbp", "mean"),
        Median_Price_GBP=("sale_price_gbp", "median"),
        Mean_EPC_Score=("epc_score", "mean"),
        Mean_Floor_Area=("total_floor_area_sqm", "mean")
    )
    .round(2)
)

construction_age_summary.to_csv(
    tables / "construction_age_summary.csv"
)


# ============================================================
# 9. ANNUAL MARKET ANALYSIS
# ============================================================

annual_summary = (
    df_analysis.groupby("sale_year")
    .agg(
        Transactions=("sale_price_gbp", "size"),
        Mean_Price_GBP=("sale_price_gbp", "mean"),
        Median_Price_GBP=("sale_price_gbp", "median"),
        Standard_Deviation=("sale_price_gbp", "std"),
        Mean_EPC_Score=("epc_score", "mean"),
        Mean_Floor_Area=("total_floor_area_sqm", "mean"),
        Median_Price_Per_SQM=("price_per_sqm", "median")
    )
    .sort_index()
)

annual_summary["Median_Price_Change_Percentage"] = (
    annual_summary["Median_Price_GBP"].pct_change() * 100
)

annual_summary["Transaction_Change_Percentage"] = (
    annual_summary["Transactions"].pct_change() * 100
)

annual_summary = annual_summary.round(2)

annual_summary.to_csv(
    tables / "annual_market_summary.csv"
)

# Annual price changes are unadjusted for changes
# in the composition of properties sold.


# ============================================================
# 10. MONTHLY MARKET ANALYSIS
# ============================================================

monthly_summary = (
    df_analysis.groupby("sale_period")
    .agg(
        Transactions=("sale_price_gbp", "size"),
        Mean_Price_GBP=("sale_price_gbp", "mean"),
        Median_Price_GBP=("sale_price_gbp", "median"),
        Mean_EPC_Score=("epc_score", "mean")
    )
    .sort_index()
    .round(2)
)

monthly_summary.to_csv(
    tables / "monthly_market_summary.csv"
)


# ============================================================
# 11. POSTCODE SECTOR ANALYSIS
# ============================================================

location_summary = (
    df_analysis.groupby("postcode_sector")
    .agg(
        Transactions=("sale_price_gbp", "size"),
        Mean_Price_GBP=("sale_price_gbp", "mean"),
        Median_Price_GBP=("sale_price_gbp", "median"),
        Mean_EPC_Score=("epc_score", "mean"),
        Median_Price_Per_SQM=("price_per_sqm", "median")
    )
    .sort_values("Transactions", ascending=False)
    .round(2)
)

location_summary.to_csv(
    tables / "postcode_sector_summary.csv"
)


# ============================================================
# 12. EPC RATING BY PROPERTY TYPE
# ============================================================

epc_property_frequency = pd.crosstab(
    df_analysis["property_type"],
    df_analysis["epc_rating"]
).reindex(
    columns=list("ABCDEFG"),
    fill_value=0
)

epc_property_percentage = pd.crosstab(
    df_analysis["property_type"],
    df_analysis["epc_rating"],
    normalize="index"
).reindex(
    columns=list("ABCDEFG"),
    fill_value=0
) * 100

epc_property_frequency.to_csv(
    tables / "epc_property_type_frequency.csv"
)

epc_property_percentage.round(2).to_csv(
    tables / "epc_property_type_percentage.csv"
)


# ============================================================
# 13. MISSING ROOM COUNTS BY PROPERTY TYPE
# ============================================================

missing_rooms_summary = (
    df_analysis.groupby("property_type")
    .agg(
        Total_Records=("sale_price_gbp", "size"),
        Missing_Room_Count=("habitable_rooms_missing", "sum"),
        Missing_Percentage=("habitable_rooms_missing", "mean")
    )
)

missing_rooms_summary["Missing_Percentage"] *= 100

missing_rooms_summary.round(2).to_csv(
    tables / "missing_rooms_by_property_type.csv"
)


# ============================================================
# 14. VALIDATE DESCRIPTIVE ANALYSIS
# ============================================================

assert len(df_analysis) == len(df_features)

assert (
    epc_price_summary["Transactions"].sum()
    == len(df_analysis)
)

assert (
    property_type_summary["Transactions"].sum()
    == len(df_analysis)
)

assert (
    annual_summary["Transactions"].sum()
    == len(df_analysis)
)

assert (
    monthly_summary["Transactions"].sum()
    == len(df_analysis)
)

assert (
    location_summary["Transactions"].sum()
    == len(df_analysis)
)


# ============================================================
# 15. FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("STEP 3: DESCRIPTIVE STATISTICAL ANALYSIS COMPLETED")
print("=" * 70)

print(f"\nTotal observations: {len(df_analysis):,}")

print("\nNUMERICAL DESCRIPTIVE STATISTICS")
print(
    numerical_statistics[
        ["count", "mean", "std", "Median", "min", "max"]
    ].to_string()
)

print("\nEPC RATING AND SALE PRICE SUMMARY")
print(
    epc_price_summary[
        [
            "Transactions",
            "Mean_Price_GBP",
            "Median_Price_GBP",
            "Mean_EPC_Score"
        ]
    ].to_string()
)

print("\nPROPERTY TYPE SUMMARY")
print(property_type_summary.to_string())

print("\nANNUAL MARKET SUMMARY")
print(annual_summary.to_string())

print("\nAll descriptive validation checks passed.")
print("Statistical tables exported successfully.")
print("=" * 70)

# %% [markdown]
# # Step 4: Exploratory Data Analysis (EDA)
#
# This stage investigates the distributions, patterns and
# relationships within the Manchester residential property
# dataset between 2021 and 2025.
#
# Objectives:
# - Examine original and logarithmic sale price distributions.
# - Investigate EPC score and rating distributions.
# - Compare property prices across EPC categories.
# - Explore relationships between energy efficiency, floor
#   area and residential sale prices.
# - Examine structural property characteristics.
# - Analyse annual and monthly market trends.
# - Generate publication-quality research visualisations.
#
# All relationships examined during this stage represent
# descriptive associations rather than causal effects.

# %%

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from matplotlib.ticker import FuncFormatter

# ============================================================
# STEP 4: EXPLORATORY DATA ANALYSIS
# ============================================================

figures = Path("outputs/figures")
figures.mkdir(parents=True, exist_ok=True)

df_eda = df_analysis.copy(deep=True)

# Publication-quality plotting configuration

sns.set_theme(style="whitegrid", context="notebook")

plt.rcParams.update({
    "figure.figsize": (11, 6),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25
})

primary_color = "#326B98"
secondary_color = "#198F85"

epc_order = list("ABCDEFG")

epc_colors = [
    "#00853E",
    "#35A64A",
    "#96BD44",
    "#E0C02E",
    "#E7A32B",
    "#E77528",
    "#CE3838"
]

epc_palette = dict(zip(epc_order, epc_colors))

property_order = [
    "Detached",
    "Semi-Detached",
    "Terraced",
    "Flat"
]

gbp_formatter = FuncFormatter(
    lambda value, position: f"£{value:,.0f}"
)

generated_figures = []


def save_eda_figure(fig, filename):
    fig.tight_layout()

    fig.savefig(
        figures / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    generated_figures.append(filename)

    plt.close(fig)


# ============================================================
# FIGURE 03: ORIGINAL SALE PRICE DISTRIBUTION
# ============================================================

fig, ax = plt.subplots()

sns.histplot(
    data=df_eda,
    x="sale_price_gbp",
    bins=60,
    kde=True,
    color=primary_color,
    ax=ax
)

ax.axvline(
    df_eda["sale_price_gbp"].mean(),
    color="#C0392B",
    linestyle="--",
    linewidth=2,
    label="Mean"
)

ax.axvline(
    df_eda["sale_price_gbp"].median(),
    color="#198F85",
    linestyle="--",
    linewidth=2,
    label="Median"
)

ax.set_title("Distribution of Residential Sale Prices")
ax.set_xlabel("Residential Sale Price (GBP)")
ax.set_ylabel("Number of Transactions")
ax.xaxis.set_major_formatter(gbp_formatter)
ax.tick_params(axis="x", rotation=25)
ax.legend()

save_eda_figure(
    fig,
    "03_sale_price_distribution.png"
)


# ============================================================
# FIGURE 04: LOG SALE PRICE DISTRIBUTION
# ============================================================

fig, ax = plt.subplots()

sns.histplot(
    data=df_eda,
    x="log_sale_price",
    bins=50,
    kde=True,
    color=secondary_color,
    ax=ax
)

ax.axvline(
    df_eda["log_sale_price"].mean(),
    color="#C0392B",
    linestyle="--",
    linewidth=2,
    label="Mean"
)

ax.set_title("Distribution of Log-Transformed Sale Prices")
ax.set_xlabel("Natural Log of Sale Price")
ax.set_ylabel("Number of Transactions")
ax.legend()

save_eda_figure(
    fig,
    "04_log_sale_price_distribution.png"
)


# ============================================================
# FIGURE 05: EPC SCORE DISTRIBUTION
# ============================================================

fig, ax = plt.subplots()

sns.histplot(
    data=df_eda,
    x="epc_score",
    bins=35,
    kde=True,
    color=primary_color,
    ax=ax
)

ax.axvline(
    df_eda["epc_score"].mean(),
    color="#C0392B",
    linestyle="--",
    linewidth=2,
    label="Mean EPC Score"
)

ax.set_title("Distribution of EPC Energy Efficiency Scores")
ax.set_xlabel("EPC Energy Efficiency Score")
ax.set_ylabel("Number of Transactions")
ax.legend()

save_eda_figure(
    fig,
    "05_epc_score_distribution.png"
)


# ============================================================
# FIGURE 06: EPC RATING DISTRIBUTION
# ============================================================

epc_counts = (
    df_eda["epc_rating"]
    .value_counts()
    .reindex(epc_order, fill_value=0)
)

fig, ax = plt.subplots()

bars = ax.bar(
    epc_counts.index,
    epc_counts.values,
    color=epc_colors,
    edgecolor="white"
)

for bar, count in zip(bars, epc_counts.values):

    percentage = count / len(df_eda) * 100

    ax.annotate(
        f"{count:,}\n({percentage:.1f}%)",
        (
            bar.get_x() + bar.get_width() / 2,
            bar.get_height()
        ),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        fontsize=10
    )

ax.set_ylim(0, epc_counts.max() * 1.18)

ax.set_title("Residential Transactions by EPC Rating")
ax.set_xlabel("EPC Rating")
ax.set_ylabel("Number of Transactions")

save_eda_figure(
    fig,
    "06_epc_rating_distribution.png"
)


# ============================================================
# FIGURE 07: SALE PRICE BY EPC RATING
# ============================================================

fig, ax = plt.subplots(figsize=(12, 7))

sns.boxplot(
    data=df_eda,
    x="epc_rating",
    y="sale_price_gbp",
    hue="epc_rating",
    order=epc_order,
    palette=epc_palette,
    legend=False,
    showfliers=True,
    flierprops={
        "markersize": 2,
        "alpha": 0.25
    },
    ax=ax
)

ax.set_yscale("log")
ax.yaxis.set_major_formatter(gbp_formatter)

ax.set_title("Residential Sale Prices by EPC Rating")
ax.set_xlabel("EPC Rating")
ax.set_ylabel("Sale Price (GBP, Logarithmic Scale)")

save_eda_figure(
    fig,
    "07_sale_price_by_epc_rating.png"
)


# ============================================================
# FIGURE 08: MEDIAN SALE PRICE BY EPC RATING
# ============================================================

median_epc_prices = (
    df_eda.groupby("epc_rating")["sale_price_gbp"]
    .median()
    .reindex(epc_order)
)

fig, ax = plt.subplots()

bars = ax.bar(
    median_epc_prices.index,
    median_epc_prices.values,
    color=epc_colors,
    edgecolor="white"
)

ax.bar_label(
    bars,
    labels=[
        f"£{value:,.0f}"
        for value in median_epc_prices.values
    ],
    padding=5,
    fontsize=10
)

ax.axhline(
    median_epc_prices.loc["D"],
    color="#444444",
    linestyle="--",
    linewidth=1.5,
    label="EPC D Reference Median"
)

ax.set_ylim(0, median_epc_prices.max() * 1.20)

ax.set_title("Median Residential Sale Price by EPC Rating")
ax.set_xlabel("EPC Rating")
ax.set_ylabel("Median Sale Price (GBP)")
ax.yaxis.set_major_formatter(gbp_formatter)
ax.legend()

save_eda_figure(
    fig,
    "08_median_price_by_epc_rating.png"
)


# ============================================================
# FIGURE 09: EPC SCORE VS SALE PRICE
# ============================================================

fig, ax = plt.subplots(figsize=(12, 7))

sns.regplot(
    data=df_eda,
    x="epc_score",
    y="log_sale_price",
    scatter_kws={
        "alpha": 0.08,
        "s": 10,
        "color": primary_color
    },
    line_kws={
        "color": "#C0392B",
        "linewidth": 2
    },
    ci=None,
    ax=ax
)

ax.set_title("Relationship Between EPC Score and Log Sale Price")
ax.set_xlabel("EPC Energy Efficiency Score")
ax.set_ylabel("Natural Log of Sale Price")

save_eda_figure(
    fig,
    "09_epc_score_vs_sale_price.png"
)

# The fitted line is an unadjusted descriptive relationship.


# ============================================================
# FIGURE 10: FLOOR AREA VS SALE PRICE
# ============================================================

fig, ax = plt.subplots(figsize=(12, 7))

sns.scatterplot(
    data=df_eda,
    x="total_floor_area_sqm",
    y="sale_price_gbp",
    alpha=0.15,
    s=15,
    color=primary_color,
    edgecolor=None,
    ax=ax
)

ax.set_yscale("log")
ax.yaxis.set_major_formatter(gbp_formatter)

ax.set_title("Relationship Between Floor Area and Sale Price")
ax.set_xlabel("Total Floor Area (m²)")
ax.set_ylabel("Sale Price (GBP, Logarithmic Scale)")

save_eda_figure(
    fig,
    "10_floor_area_vs_sale_price.png"
)


# ============================================================
# FIGURE 11: PROPERTY TYPE DISTRIBUTION
# ============================================================

property_counts = (
    df_eda["property_type"]
    .value_counts()
    .reindex(property_order)
)

fig, ax = plt.subplots()

bars = ax.bar(
    property_counts.index,
    property_counts.values,
    color=primary_color
)

ax.bar_label(
    bars,
    labels=[
        f"{count:,}\n({count / len(df_eda) * 100:.1f}%)"
        for count in property_counts.values
    ],
    padding=5
)

ax.set_ylim(0, property_counts.max() * 1.18)

ax.set_title("Distribution of Residential Property Types")
ax.set_xlabel("Property Type")
ax.set_ylabel("Number of Transactions")

save_eda_figure(
    fig,
    "11_property_type_distribution.png"
)


# ============================================================
# FIGURE 12: TENURE DISTRIBUTION
# ============================================================

tenure_counts = df_eda["tenure"].value_counts()

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.bar(
    tenure_counts.index,
    tenure_counts.values,
    color=[primary_color, secondary_color]
)

ax.bar_label(
    bars,
    labels=[
        f"{count:,}\n({count / len(df_eda) * 100:.1f}%)"
        for count in tenure_counts.values
    ],
    padding=5
)

ax.set_ylim(0, tenure_counts.max() * 1.18)

ax.set_title("Distribution of Residential Property Tenure")
ax.set_xlabel("Tenure")
ax.set_ylabel("Number of Transactions")

save_eda_figure(
    fig,
    "12_tenure_distribution.png"
)


# ============================================================
# FIGURE 13: EPC RATING COMPOSITION BY PROPERTY TYPE
# ============================================================

epc_composition = pd.crosstab(
    df_eda["property_type"],
    df_eda["epc_rating"],
    normalize="index"
) * 100

epc_composition = epc_composition.reindex(
    index=property_order,
    columns=epc_order,
    fill_value=0
)

fig, ax = plt.subplots(figsize=(12, 7))

epc_composition.plot(
    kind="bar",
    stacked=True,
    color=epc_colors,
    width=0.65,
    ax=ax
)

ax.set_title("EPC Rating Composition Across Property Types")
ax.set_xlabel("Property Type")
ax.set_ylabel("Percentage of Transactions (%)")
ax.set_ylim(0, 100)
ax.tick_params(axis="x", rotation=0)

ax.legend(
    title="EPC Rating",
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=7
)

save_eda_figure(
    fig,
    "13_epc_composition_by_property_type.png"
)


# ============================================================
# FIGURE 14: ANNUAL RESIDENTIAL TRANSACTIONS
# ============================================================

annual_transactions = (
    df_eda.groupby("sale_year")
    .size()
    .sort_index()
)

fig, ax = plt.subplots()

bars = ax.bar(
    annual_transactions.index.astype(str),
    annual_transactions.values,
    color=primary_color
)

ax.bar_label(
    bars,
    labels=[
        f"{count:,}"
        for count in annual_transactions.values
    ],
    padding=5
)

ax.set_ylim(0, annual_transactions.max() * 1.15)

ax.set_title("Annual Residential Transactions in Manchester")
ax.set_xlabel("Sale Year")
ax.set_ylabel("Number of Transactions")

save_eda_figure(
    fig,
    "14_annual_transactions.png"
)


# ============================================================
# FIGURE 15: ANNUAL MEAN AND MEDIAN SALE PRICES
# ============================================================

annual_prices = (
    df_eda.groupby("sale_year")["sale_price_gbp"]
    .agg(["mean", "median"])
    .sort_index()
)

fig, ax = plt.subplots()

ax.plot(
    annual_prices.index,
    annual_prices["mean"],
    marker="o",
    linewidth=2.5,
    color=primary_color,
    label="Mean Sale Price"
)

ax.plot(
    annual_prices.index,
    annual_prices["median"],
    marker="s",
    linewidth=2.5,
    color=secondary_color,
    label="Median Sale Price"
)

ax.set_title("Annual Residential Sale Price Trends")
ax.set_xlabel("Sale Year")
ax.set_ylabel("Sale Price (GBP)")
ax.set_xticks(annual_prices.index)
ax.yaxis.set_major_formatter(gbp_formatter)
ax.legend()

save_eda_figure(
    fig,
    "15_annual_sale_price_trends.png"
)


# ============================================================
# FIGURE 16: MONTHLY MEDIAN SALE PRICE TRENDS
# ============================================================

monthly_prices = (
    df_eda.groupby("sale_period")["sale_price_gbp"]
    .median()
    .sort_index()
)

monthly_prices = monthly_prices.reindex(
    pd.date_range(
        "2021-01-01",
        "2025-12-01",
        freq="MS"
    )
)

rolling_median = monthly_prices.rolling(
    window=3,
    min_periods=3
).median()

fig, ax = plt.subplots(figsize=(13, 6))

ax.plot(
    monthly_prices.index,
    monthly_prices.values,
    color=primary_color,
    alpha=0.55,
    linewidth=1.5,
    label="Monthly Median Price"
)

ax.plot(
    rolling_median.index,
    rolling_median.values,
    color=secondary_color,
    linewidth=2.5,
    label="Three-Month Rolling Median"
)

ax.set_title("Monthly Residential Sale Price Trends")
ax.set_xlabel("Transaction Period")
ax.set_ylabel("Median Sale Price (GBP)")
ax.yaxis.set_major_formatter(gbp_formatter)
ax.legend()

save_eda_figure(
    fig,
    "16_monthly_sale_price_trends.png"
)


# ============================================================
# FIGURE 17: EPC SCORE BY PROPERTY TYPE
# ============================================================

fig, ax = plt.subplots(figsize=(12, 7))

sns.boxplot(
    data=df_eda,
    x="property_type",
    y="epc_score",
    order=property_order,
    color=primary_color,
    flierprops={
        "markersize": 3,
        "alpha": 0.3
    },
    ax=ax
)

ax.set_title("Energy Efficiency Scores Across Property Types")
ax.set_xlabel("Property Type")
ax.set_ylabel("EPC Energy Efficiency Score")

save_eda_figure(
    fig,
    "17_epc_score_by_property_type.png"
)


# ============================================================
# EXPORT FIGURE MANIFEST
# ============================================================

figure_manifest = pd.DataFrame({
    "Figure_Number": range(
        3, 3 + len(generated_figures)
    ),
    "Filename": generated_figures
})

figure_manifest.to_csv(
    "outputs/tables/eda_figure_manifest.csv",
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

assert len(df_eda) == len(df_analysis)
assert len(generated_figures) == 15

assert all(
    (figures / filename).exists()
    for filename in generated_figures
)

print("\n" + "=" * 70)
print("STEP 4: EXPLORATORY DATA ANALYSIS COMPLETED")
print("=" * 70)

print(f"Total observations analysed: {len(df_eda):,}")
print(f"EDA figures generated: {len(generated_figures)}")
print("Figure resolution: 300 DPI")
print(f"Records removed: {len(df_analysis) - len(df_eda)}")
print(f"Output directory: {figures}")

print("\nAll visualisations exported successfully.")
print("=" * 70)

# %% [markdown]
# # Step 5: Pearson Correlation Analysis
#
# This stage examines the strength and direction of linear
# relationships between numerical variables in the Manchester
# residential property dataset.
#
# Objectives:
# - Calculate Pearson correlation coefficients.
# - Assess statistical significance using p-values.
# - Calculate 95% confidence intervals.
# - Identify potential multicollinearity among predictors.
# - Examine the relationship between EPC scores and sale prices.
# - Generate correlation matrices and publication-quality figures.
#
# Correlation represents an unadjusted statistical association
# and does not establish causality. Missing observations are
# handled using pairwise complete observations.

# %%

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import pearsonr
from pathlib import Path
from itertools import combinations

# ============================================================
# STEP 5: PEARSON CORRELATION ANALYSIS
# ============================================================

tables = Path("outputs/tables")
figures = Path("outputs/figures")

tables.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)

df_corr = df_analysis.copy(deep=True)

sns.set_theme(style="whitegrid")

# ============================================================
# 1. SELECT NUMERICAL VARIABLES
# ============================================================

correlation_variables = [
    "sale_price_gbp",
    "log_sale_price",
    "epc_score",
    "total_floor_area_sqm",
    "habitable_rooms",
    "epc_age_at_sale_days",
    "new_build",
    "time_trend"
]

correlation_data = df_corr[
    correlation_variables
].copy()

# ============================================================
# 2. PEARSON CORRELATION MATRIX
# ============================================================

correlation_matrix = correlation_data.corr(
    method="pearson"
)

correlation_matrix.round(4).to_csv(
    tables / "pearson_correlation_matrix.csv"
)

# ============================================================
# 3. P-VALUES AND SAMPLE SIZE MATRICES
# ============================================================

p_value_matrix = pd.DataFrame(
    np.nan,
    index=correlation_variables,
    columns=correlation_variables
)

sample_size_matrix = pd.DataFrame(
    0,
    index=correlation_variables,
    columns=correlation_variables
)

for variable in correlation_variables:

    sample_size_matrix.loc[
        variable, variable
    ] = correlation_data[variable].notna().sum()

# ============================================================
# 4. CORRELATION SIGNIFICANCE TESTING
# ============================================================

correlation_results = []

for variable_1, variable_2 in combinations(
    correlation_variables, 2
):

    pair = correlation_data[
        [variable_1, variable_2]
    ].dropna()

    sample_size = len(pair)

    if (
        sample_size < 4
        or pair[variable_1].nunique() < 2
        or pair[variable_2].nunique() < 2
    ):
        continue

    result = pearsonr(
        pair[variable_1],
        pair[variable_2]
    )

    coefficient = result.statistic
    p_value = result.pvalue

    confidence_interval = result.confidence_interval(
        confidence_level=0.95
    )

    p_value_matrix.loc[
        variable_1, variable_2
    ] = p_value

    p_value_matrix.loc[
        variable_2, variable_1
    ] = p_value

    sample_size_matrix.loc[
        variable_1, variable_2
    ] = sample_size

    sample_size_matrix.loc[
        variable_2, variable_1
    ] = sample_size

    absolute_r = abs(coefficient)

    if absolute_r < 0.10:
        strength = "Negligible"
    elif absolute_r < 0.30:
        strength = "Weak"
    elif absolute_r < 0.50:
        strength = "Moderate"
    elif absolute_r < 0.70:
        strength = "Strong"
    else:
        strength = "Very Strong"

    direction = (
        "Positive" if coefficient > 0
        else "Negative" if coefficient < 0
        else "None"
    )

    correlation_results.append({
        "Variable_1": variable_1,
        "Variable_2": variable_2,
        "Sample_Size": sample_size,
        "Pearson_r": coefficient,
        "P_Value": p_value,
        "CI_Lower_95": confidence_interval.low,
        "CI_Upper_95": confidence_interval.high,
        "Direction": direction,
        "Strength": strength,
        "Significant_At_005": p_value < 0.05
    })

correlation_results_df = pd.DataFrame(
    correlation_results
)

correlation_results_df.to_csv(
    tables / "pearson_correlation_results.csv",
    index=False
)

p_value_matrix.to_csv(
    tables / "correlation_p_values.csv"
)

sample_size_matrix.to_csv(
    tables / "correlation_sample_sizes.csv"
)

# ============================================================
# 5. MULTIPLE TESTING CORRECTION
# ============================================================

from statsmodels.stats.multitest import multipletests

correlation_results_df["Adjusted_P_Value"] = (
    multipletests(
        correlation_results_df["P_Value"],
        method="holm"
    )[1]
)

correlation_results_df["Significant_After_Adjustment"] = (
    correlation_results_df["Adjusted_P_Value"] < 0.05
)

correlation_results_df.to_csv(
    tables / "correlation_significance_adjusted.csv",
    index=False
)

# ============================================================
# 6. EPC SCORE AND SALE PRICE RELATIONSHIP
# ============================================================

epc_price_pair = df_corr[
    ["epc_score", "sale_price_gbp"]
].dropna()

epc_log_price_pair = df_corr[
    ["epc_score", "log_sale_price"]
].dropna()

epc_price_result = pearsonr(
    epc_price_pair["epc_score"],
    epc_price_pair["sale_price_gbp"]
)

epc_log_price_result = pearsonr(
    epc_log_price_pair["epc_score"],
    epc_log_price_pair["log_sale_price"]
)

epc_price_ci = epc_price_result.confidence_interval()
epc_log_price_ci = epc_log_price_result.confidence_interval()

epc_correlation_summary = pd.DataFrame({
    "Relationship": [
        "EPC Score vs Sale Price",
        "EPC Score vs Log Sale Price"
    ],
    "Sample_Size": [
        len(epc_price_pair),
        len(epc_log_price_pair)
    ],
    "Pearson_r": [
        epc_price_result.statistic,
        epc_log_price_result.statistic
    ],
    "P_Value": [
        epc_price_result.pvalue,
        epc_log_price_result.pvalue
    ],
    "CI_Lower_95": [
        epc_price_ci.low,
        epc_log_price_ci.low
    ],
    "CI_Upper_95": [
        epc_price_ci.high,
        epc_log_price_ci.high
    ]
})

epc_correlation_summary.to_csv(
    tables / "epc_price_correlation_summary.csv",
    index=False
)

# ============================================================
# 7. POTENTIAL MULTICOLLINEARITY SCREENING
# ============================================================

predictor_variables = [
    "epc_score",
    "total_floor_area_sqm",
    "habitable_rooms",
    "new_build",
    "time_trend"
]

predictor_correlation = df_corr[
    predictor_variables
].corr()

predictor_correlation.to_csv(
    tables / "predictor_correlation_matrix.csv"
)

high_correlation_pairs = []

for variable_1, variable_2 in combinations(
    predictor_variables, 2
):

    coefficient = predictor_correlation.loc[
        variable_1, variable_2
    ]

    if abs(coefficient) >= 0.70:

        high_correlation_pairs.append({
            "Predictor_1": variable_1,
            "Predictor_2": variable_2,
            "Pearson_r": coefficient
        })

high_correlation_report = pd.DataFrame(
    high_correlation_pairs,
    columns=[
        "Predictor_1",
        "Predictor_2",
        "Pearson_r"
    ]
)

high_correlation_report.to_csv(
    tables / "potential_multicollinearity.csv",
    index=False
)

# Correlation screening does not replace VIF analysis.
# VIF will be evaluated during regression diagnostics.

# ============================================================
# 8. FIGURE 18: PEARSON CORRELATION HEATMAP
# ============================================================

display_labels = {
    "sale_price_gbp": "Sale Price",
    "log_sale_price": "Log Sale Price",
    "epc_score": "EPC Score",
    "total_floor_area_sqm": "Floor Area",
    "habitable_rooms": "Habitable Rooms",
    "epc_age_at_sale_days": "EPC Age",
    "new_build": "New Build",
    "time_trend": "Time Trend"
}

labelled_matrix = correlation_matrix.rename(
    index=display_labels,
    columns=display_labels
)

fig, ax = plt.subplots(figsize=(12, 10))

sns.heatmap(
    labelled_matrix,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5,
    cbar_kws={
        "label": "Pearson Correlation Coefficient"
    },
    ax=ax
)

ax.set_title(
    "Pearson Correlation Matrix",
    fontsize=16,
    fontweight="bold",
    pad=15
)

ax.tick_params(axis="x", rotation=45)
ax.tick_params(axis="y", rotation=0)

fig.tight_layout()

fig.savefig(
    figures / "18_pearson_correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

# ============================================================
# 9. FIGURE 19: PREDICTOR CORRELATION HEATMAP
# ============================================================

labelled_predictors = predictor_correlation.rename(
    index=display_labels,
    columns=display_labels
)

fig, ax = plt.subplots(figsize=(9, 7))

sns.heatmap(
    labelled_predictors,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    square=True,
    cbar_kws={
        "label": "Pearson Correlation Coefficient"
    },
    ax=ax
)

ax.set_title(
    "Correlation Between Numerical Model Predictors",
    fontsize=14,
    fontweight="bold",
    pad=15
)

ax.tick_params(axis="x", rotation=35)
ax.tick_params(axis="y", rotation=0)

fig.tight_layout()

fig.savefig(
    figures / "19_predictor_correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

# ============================================================
# 10. FIGURE 20: CORRELATIONS WITH LOG SALE PRICE
# ============================================================

target_correlations = (
    correlation_matrix["log_sale_price"]
    .drop(["sale_price_gbp", "log_sale_price"])
    .sort_values()
)

target_correlations = target_correlations.rename(
    index=display_labels
)

fig, ax = plt.subplots(figsize=(10, 6))

bar_colors = [
    "#198F85" if value >= 0 else "#C0392B"
    for value in target_correlations.values
]

bars = ax.barh(
    target_correlations.index,
    target_correlations.values,
    color=bar_colors
)

for bar, value in zip(
    bars, target_correlations.values
):

    ax.annotate(
        f"{value:.3f}",
        (
            value,
            bar.get_y() + bar.get_height() / 2
        ),
        xytext=(5 if value >= 0 else -5, 0),
        textcoords="offset points",
        va="center",
        ha="left" if value >= 0 else "right"
    )

ax.axvline(
    0,
    color="black",
    linewidth=1
)

ax.set_xlim(-1, 1)

ax.set_title(
    "Numerical Variables Associated with Log Sale Price",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Pearson Correlation Coefficient")
ax.set_ylabel("Variable")

fig.tight_layout()

fig.savefig(
    figures / "20_correlations_with_log_sale_price.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

# ============================================================
# 11. VALIDATION
# ============================================================

assert len(df_corr) == len(df_analysis)

assert np.allclose(
    correlation_matrix.values,
    correlation_matrix.values.T,
    equal_nan=True
)

assert (
    correlation_results_df["Pearson_r"]
    .between(-1, 1)
    .all()
)

assert (
    correlation_results_df["P_Value"]
    .between(0, 1)
    .all()
)

# ============================================================
# 12. FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("STEP 5: PEARSON CORRELATION ANALYSIS COMPLETED")
print("=" * 70)

print(f"Total observations: {len(df_corr):,}")
print(f"Numerical variables analysed: {len(correlation_variables)}")
print(f"Correlation tests: {len(correlation_results_df)}")

print("\nPEARSON CORRELATION MATRIX")

print(
    correlation_matrix.round(3).to_string()
)

print("\nEPC AND SALE PRICE CORRELATION")

print(
    epc_correlation_summary.to_string(index=False)
)

print("\nPOTENTIAL MULTICOLLINEARITY")

if high_correlation_report.empty:

    print(
        "No numerical predictor pairs exceeded "
        "the absolute correlation threshold of 0.70."
    )

else:

    print(
        high_correlation_report.to_string(index=False)
    )

print("\nCorrelation figures generated: 3")
print("Statistical tables exported successfully.")
print("All correlation validation checks passed.")
print("=" * 70)



# %% [markdown]
# # Step 6: Baseline Hedonic OLS Regression
#
# This stage estimates a baseline hedonic pricing model
# to explain residential sale prices using structural,
# locational and temporal property characteristics.
#
# Objectives:
# - Estimate the baseline Ordinary Least Squares model.
# - Control for property characteristics and location.
# - Include sale-year and sale-month fixed effects.
# - Handle missing habitable-room information.
# - Estimate heteroskedasticity-robust standard errors.
# - Calculate regression coefficients and confidence intervals.
# - Establish benchmark explanatory performance.
# - Export regression results for subsequent model comparison.
#
# EPC energy-efficiency scores and ratings are intentionally
# excluded from the baseline specification.
#
# Estimated coefficients represent conditional associations
# rather than causal effects.

# %%

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from pathlib import Path

# ============================================================
# STEP 6: BASELINE HEDONIC OLS REGRESSION
# ============================================================

tables = Path("outputs/tables")
models = Path("outputs/models")

tables.mkdir(parents=True, exist_ok=True)
models.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. PREPARE COMMON EXPLANATORY DATASET
# ============================================================

df_regression = df_features.copy(deep=True)

# Full-sample median for explanatory modelling only.
# Predictive models will calculate their median separately
# using the 2021-2024 training dataset.

explanatory_room_median = (
    df_regression["habitable_rooms"].median()
)

df_regression["rooms_model"] = (
    df_regression["habitable_rooms"]
    .fillna(explanatory_room_median)
)

df_regression["habitable_rooms_missing"] = (
    df_regression["habitable_rooms"]
    .isna()
    .astype(int)
)

# Ensure that the baseline and EPC-extended models
# can use the same set of observations.

required_regression_columns = [
    "log_sale_price",
    "total_floor_area_sqm",
    "rooms_model",
    "habitable_rooms_missing",
    "new_build",
    "property_type",
    "tenure",
    "construction_age_band",
    "postcode_sector",
    "sale_year",
    "sale_month",
    "epc_score",
    "epc_rating"
]

assert df_regression[
    required_regression_columns
].notna().all().all()

# ============================================================
# 2. REFERENCE CATEGORIES
# ============================================================

# Reference property type: Terraced
# Reference tenure: Freehold
# Reference sale year: 2021
# Reference sale month: January
#
# Other categorical references are determined by Patsy.

reference_categories = pd.DataFrame({
    "Variable": [
        "property_type",
        "tenure",
        "sale_year",
        "sale_month"
    ],
    "Reference_Category": [
        "Terraced",
        "Freehold",
        "2021",
        "January"
    ]
})

reference_categories.to_csv(
    tables / "baseline_reference_categories.csv",
    index=False
)

# ============================================================
# 3. BASELINE HEDONIC MODEL SPECIFICATION
# ============================================================

baseline_formula = (
    'log_sale_price ~ '
    'total_floor_area_sqm + '
    'rooms_model + '
    'habitable_rooms_missing + '
    'new_build + '
    'C(property_type, Treatment(reference="Terraced")) + '
    'C(tenure, Treatment(reference="Freehold")) + '
    'C(construction_age_band) + '
    'C(postcode_sector) + '
    'C(sale_year) + '
    'C(sale_month)'
)

# ============================================================
# 4. FIT ORDINARY LEAST SQUARES MODEL
# ============================================================

robust_covariance_type = "HC1"

baseline_model = smf.ols(
    formula=baseline_formula,
    data=df_regression,
    missing="raise"
).fit(
    cov_type=robust_covariance_type,
    use_t=True
)

# ============================================================
# 5. MODEL VALIDATION
# ============================================================

assert baseline_model.nobs == len(df_regression)

assert np.isfinite(
    baseline_model.params
).all()

assert np.isfinite(
    baseline_model.bse
).all()

assert baseline_model.model.rank == (
    baseline_model.model.exog.shape[1]
), "Rank-deficient regression design."

assert "epc_score" not in baseline_model.model.exog_names

# ============================================================
# 6. REGRESSION COEFFICIENTS
# ============================================================

baseline_confidence_intervals = (
    baseline_model.conf_int(alpha=0.05)
)

baseline_coefficients = pd.DataFrame({
    "Variable": baseline_model.params.index,
    "Coefficient": baseline_model.params.values,
    "Robust_Standard_Error": baseline_model.bse.values,
    "T_Statistic": baseline_model.tvalues.values,
    "P_Value": baseline_model.pvalues.values,
    "CI_Lower_95": (
        baseline_confidence_intervals.iloc[:, 0].values
    ),
    "CI_Upper_95": (
        baseline_confidence_intervals.iloc[:, 1].values
    )
})

baseline_coefficients["Statistically_Significant"] = (
    baseline_coefficients["P_Value"] < 0.05
)

baseline_coefficients["Significance"] = np.select(
    [
        baseline_coefficients["P_Value"] < 0.001,
        baseline_coefficients["P_Value"] < 0.01,
        baseline_coefficients["P_Value"] < 0.05
    ],
    ["***", "**", "*"],
    default=""
)

baseline_coefficients.to_csv(
    tables / "baseline_ols_coefficients.csv",
    index=False
)

# ============================================================
# 7. MODEL PERFORMANCE STATISTICS
# ============================================================

baseline_residuals = np.asarray(
    baseline_model.resid
)

baseline_fitted = np.asarray(
    baseline_model.fittedvalues
)

baseline_rmse = np.sqrt(
    np.mean(baseline_residuals ** 2)
)

baseline_mae = np.mean(
    np.abs(baseline_residuals)
)

baseline_metrics = pd.DataFrame([{
    "Model": "Baseline Hedonic OLS",
    "Observations": int(baseline_model.nobs),
    "R_Squared": baseline_model.rsquared,
    "Adjusted_R_Squared": baseline_model.rsquared_adj,
    "AIC": baseline_model.aic,
    "BIC": baseline_model.bic,
    "F_Statistic": baseline_model.fvalue,
    "F_P_Value": baseline_model.f_pvalue,
    "Log_Likelihood": baseline_model.llf,
    "In_Sample_RMSE_Log": baseline_rmse,
    "In_Sample_MAE_Log": baseline_mae,
    "Degrees_of_Freedom_Model": baseline_model.df_model,
    "Degrees_of_Freedom_Residual": baseline_model.df_resid,
    "Estimated_Parameters": len(baseline_model.params),
    "Covariance_Type": baseline_model.cov_type,
    "EPC_Included": False
}])

baseline_metrics.to_csv(
    tables / "baseline_ols_model_performance.csv",
    index=False
)

# ============================================================
# 8. STRUCTURAL PROPERTY CHARACTERISTICS
# ============================================================

structural_mask = (
    baseline_coefficients["Variable"].isin([
        "total_floor_area_sqm",
        "rooms_model",
        "habitable_rooms_missing",
        "new_build"
    ])
    |
    baseline_coefficients["Variable"].str.startswith(
        "C(property_type"
    )
    |
    baseline_coefficients["Variable"].str.startswith(
        "C(tenure"
    )
)

baseline_structural_coefficients = (
    baseline_coefficients.loc[structural_mask].copy()
)

# Exact percentage difference for a one-unit change
# or comparison with a categorical reference group.

baseline_structural_coefficients[
    "Price_Difference_Percentage"
] = (
    100 * np.expm1(
        baseline_structural_coefficients["Coefficient"]
    )
)

baseline_structural_coefficients[
    "Price_Difference_CI_Lower_95"
] = (
    100 * np.expm1(
        baseline_structural_coefficients["CI_Lower_95"]
    )
)

baseline_structural_coefficients[
    "Price_Difference_CI_Upper_95"
] = (
    100 * np.expm1(
        baseline_structural_coefficients["CI_Upper_95"]
    )
)

baseline_structural_coefficients.to_csv(
    tables / "baseline_structural_coefficients.csv",
    index=False
)

# ============================================================
# 9. SAVE FITTED VALUES AND RESIDUALS
# ============================================================

baseline_prediction_results = pd.DataFrame({
    "Row_Index": df_regression.index,
    "Actual_Log_Price": (
        df_regression["log_sale_price"].values
    ),
    "Fitted_Log_Price": baseline_fitted,
    "Residual": baseline_residuals
})

baseline_prediction_results.to_csv(
    tables / "baseline_fitted_values_residuals.csv",
    index=False
)

# These are in-sample fitted values, not predictions
# from the independent 2025 test dataset.

# ============================================================
# 10. RECORD PREPROCESSING PARAMETERS
# ============================================================

baseline_preprocessing = pd.DataFrame({
    "Parameter": [
        "Room_Imputation_Method",
        "Room_Imputation_Median",
        "Imputed_Room_Count",
        "Missing_Room_Indicator",
        "Explanatory_Study_Period",
        "Robust_Covariance_Type"
    ],
    "Value": [
        "Median",
        explanatory_room_median,
        df_regression["habitable_rooms_missing"].sum(),
        "Included",
        "2021-2025",
        robust_covariance_type
    ]
})

baseline_preprocessing.to_csv(
    tables / "baseline_preprocessing_parameters.csv",
    index=False
)

# ============================================================
# 11. SAVE COMPLETE MODEL SUMMARY
# ============================================================

(models / "baseline_ols_summary.txt").write_text(
    baseline_model.summary().as_text(),
    encoding="utf-8"
)

(models / "baseline_formula.txt").write_text(
    baseline_formula,
    encoding="utf-8"
)

baseline_model.save(
    str(models / "baseline_ols_model.pkl")
)

# ============================================================
# 12. FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("STEP 6: BASELINE HEDONIC OLS REGRESSION COMPLETED")
print("=" * 70)

print(f"Observations: {int(baseline_model.nobs):,}")
print(f"Median rooms used for imputation: {explanatory_room_median}")
print(f"R-squared: {baseline_model.rsquared:.6f}")
print(f"Adjusted R-squared: {baseline_model.rsquared_adj:.6f}")
print(f"AIC: {baseline_model.aic:.4f}")
print(f"BIC: {baseline_model.bic:.4f}")
print(f"F-statistic: {baseline_model.fvalue:.4f}")
print(f"F-test p-value: {baseline_model.f_pvalue:.6e}")
print(f"RMSE (log price): {baseline_rmse:.6f}")
print(f"MAE (log price): {baseline_mae:.6f}")
print(f"Estimated parameters: {len(baseline_model.params)}")
print(f"Robust standard errors: {baseline_model.cov_type}")

print("\nSTRUCTURAL PROPERTY COEFFICIENTS")

print(
    baseline_structural_coefficients[
        [
            "Variable",
            "Coefficient",
            "Robust_Standard_Error",
            "P_Value",
            "Price_Difference_Percentage"
        ]
    ].round(6).to_string(index=False)
)

print("\nLocation fixed effects: Included")
print("Sale-year fixed effects: Included")
print("Sale-month fixed effects: Included")
print("EPC energy-efficiency variables: Excluded")

print("\nAll baseline model validation checks passed.")
print("Regression results exported successfully.")
print("=" * 70)


# %% [markdown]
# # Step 7: Extended Hedonic OLS Regression
#
# This stage extends the baseline hedonic pricing model
# by introducing the continuous EPC energy efficiency score.
#
# Objectives:
# - Estimate the adjusted association between EPC scores
#   and residential sale prices.
# - Retain structural, locational and temporal controls.
# - Estimate heteroskedasticity-robust standard errors.
# - Calculate the associated price difference for one-point
#   and ten-point increases in EPC scores.
# - Compare baseline and extended explanatory performance.
# - Export regression coefficients and statistical results.
#
# Both models use the same analytical sample and preprocessing.
# Estimated EPC price differences represent conditional
# associations rather than causal effects.

# %%

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

from pathlib import Path

# ============================================================
# STEP 7: EXTENDED HEDONIC OLS REGRESSION
# ============================================================

tables = Path("outputs/tables")
models = Path("outputs/models")
figures = Path("outputs/figures")

for folder in [tables, models, figures]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. EXTENDED MODEL SPECIFICATION
# ============================================================

extended_formula = baseline_formula + " + epc_score"

extended_model = smf.ols(
    formula=extended_formula,
    data=df_regression,
    missing="raise"
).fit(
    cov_type=robust_covariance_type,
    use_t=True
)


# ============================================================
# 2. MODEL VALIDATION
# ============================================================

assert extended_model.nobs == baseline_model.nobs

assert extended_model.model.rank == (
    extended_model.model.exog.shape[1]
)

assert np.isfinite(extended_model.params).all()
assert np.isfinite(extended_model.bse).all()

assert "epc_score" in extended_model.params.index

assert np.array_equal(
    baseline_model.model.endog,
    extended_model.model.endog
)

assert baseline_model.model.data.row_labels.equals(
    extended_model.model.data.row_labels
)

assert (
    extended_model.rsquared
    >= baseline_model.rsquared - 1e-10
)


# ============================================================
# 3. REGRESSION COEFFICIENTS
# ============================================================

extended_confidence_intervals = (
    extended_model.conf_int(alpha=0.05)
)

extended_coefficients = pd.DataFrame({
    "Variable": extended_model.params.index,
    "Coefficient": extended_model.params.values,
    "Robust_Standard_Error": extended_model.bse.values,
    "T_Statistic": extended_model.tvalues.values,
    "P_Value": extended_model.pvalues.values,
    "CI_Lower_95": (
        extended_confidence_intervals.iloc[:, 0].values
    ),
    "CI_Upper_95": (
        extended_confidence_intervals.iloc[:, 1].values
    )
})

extended_coefficients["Significance"] = np.select(
    [
        extended_coefficients["P_Value"] < 0.001,
        extended_coefficients["P_Value"] < 0.01,
        extended_coefficients["P_Value"] < 0.05
    ],
    ["***", "**", "*"],
    default=""
)

extended_coefficients.to_csv(
    tables / "extended_ols_coefficients.csv",
    index=False
)


# ============================================================
# 4. EPC COEFFICIENT ANALYSIS
# ============================================================

epc_beta = extended_model.params["epc_score"]

epc_standard_error = extended_model.bse["epc_score"]

epc_t_statistic = extended_model.tvalues["epc_score"]

epc_p_value = extended_model.pvalues["epc_score"]

epc_ci_lower, epc_ci_upper = (
    extended_model.conf_int(alpha=0.05)
    .loc["epc_score"]
)

epc_coefficient_summary = pd.DataFrame([{
    "Variable": "EPC Score",
    "Coefficient": epc_beta,
    "Robust_Standard_Error": epc_standard_error,
    "T_Statistic": epc_t_statistic,
    "P_Value": epc_p_value,
    "CI_Lower_95": epc_ci_lower,
    "CI_Upper_95": epc_ci_upper,
    "Covariance_Type": extended_model.cov_type,
    "Statistically_Significant": epc_p_value < 0.05
}])

epc_coefficient_summary.to_csv(
    tables / "epc_coefficient_summary.csv",
    index=False
)


# ============================================================
# 5. EPC PRICE PREMIUM ESTIMATION
# ============================================================

# Exact percentage transformation:
# 100 * (exp(beta * EPC_change) - 1)

epc_premium_records = []

for score_change in [1, 5, 10, 20]:

    epc_premium_records.append({
        "EPC_Point_Increase": score_change,

        "Estimated_Price_Difference_Percentage":
            100 * np.expm1(score_change * epc_beta),

        "CI_Lower_95":
            100 * np.expm1(score_change * epc_ci_lower),

        "CI_Upper_95":
            100 * np.expm1(score_change * epc_ci_upper),

        "P_Value": epc_p_value
    })

epc_premium_summary = pd.DataFrame(
    epc_premium_records
)

epc_premium_summary.to_csv(
    tables / "epc_price_premium_estimates.csv",
    index=False
)


# ============================================================
# 6. EXTENDED MODEL PERFORMANCE
# ============================================================

extended_residuals = np.asarray(
    extended_model.resid
)

extended_fitted = np.asarray(
    extended_model.fittedvalues
)

extended_rmse = np.sqrt(
    np.mean(extended_residuals ** 2)
)

extended_mae = np.mean(
    np.abs(extended_residuals)
)

extended_metrics = pd.DataFrame([{
    "Model": "Extended Hedonic OLS",
    "Observations": int(extended_model.nobs),
    "R_Squared": extended_model.rsquared,
    "Adjusted_R_Squared": extended_model.rsquared_adj,
    "AIC": extended_model.aic,
    "BIC": extended_model.bic,
    "Log_Likelihood": extended_model.llf,
    "In_Sample_RMSE_Log": extended_rmse,
    "In_Sample_MAE_Log": extended_mae,
    "Degrees_of_Freedom_Model": extended_model.df_model,
    "Degrees_of_Freedom_Residual": extended_model.df_resid,
    "Estimated_Parameters": len(extended_model.params),
    "Covariance_Type": extended_model.cov_type,
    "EPC_Included": True
}])

extended_metrics.to_csv(
    tables / "extended_ols_model_performance.csv",
    index=False
)


# ============================================================
# 7. BASELINE VS EXTENDED MODEL COMPARISON
# ============================================================

model_comparison = pd.DataFrame({
    "Metric": [
        "Observations",
        "R_Squared",
        "Adjusted_R_Squared",
        "AIC",
        "BIC",
        "RMSE_Log_Price",
        "MAE_Log_Price",
        "Estimated_Parameters"
    ],

    "Baseline_Model": [
        baseline_model.nobs,
        baseline_model.rsquared,
        baseline_model.rsquared_adj,
        baseline_model.aic,
        baseline_model.bic,
        baseline_rmse,
        baseline_mae,
        len(baseline_model.params)
    ],

    "Extended_Model": [
        extended_model.nobs,
        extended_model.rsquared,
        extended_model.rsquared_adj,
        extended_model.aic,
        extended_model.bic,
        extended_rmse,
        extended_mae,
        len(extended_model.params)
    ]
})

model_comparison["Difference"] = (
    model_comparison["Extended_Model"]
    - model_comparison["Baseline_Model"]
)

model_comparison.to_csv(
    tables / "baseline_vs_extended_comparison.csv",
    index=False
)


# ============================================================
# 8. INCREMENTAL EXPLANATORY POWER
# ============================================================

incremental_r_squared = (
    extended_model.rsquared
    - baseline_model.rsquared
)

incremental_adjusted_r_squared = (
    extended_model.rsquared_adj
    - baseline_model.rsquared_adj
)

partial_r_squared = (
    (baseline_model.ssr - extended_model.ssr)
    / baseline_model.ssr
)

rmse_reduction_percentage = (
    (baseline_rmse - extended_rmse)
    / baseline_rmse * 100
)

incremental_performance = pd.DataFrame({
    "Metric": [
        "Incremental_R_Squared",
        "Incremental_Adjusted_R_Squared",
        "Partial_R_Squared",
        "In_Sample_RMSE_Reduction_Percentage"
    ],
    "Value": [
        incremental_r_squared,
        incremental_adjusted_r_squared,
        partial_r_squared,
        rmse_reduction_percentage
    ]
})

incremental_performance.to_csv(
    tables / "incremental_explanatory_performance.csv",
    index=False
)


# ============================================================
# 9. STRUCTURAL COEFFICIENT COMPARISON
# ============================================================

structural_variables = [
    "total_floor_area_sqm",
    "rooms_model",
    "habitable_rooms_missing",
    "new_build"
]

structural_comparison = pd.DataFrame({
    "Variable": structural_variables,

    "Baseline_Coefficient":
        baseline_model.params[structural_variables].values,

    "Extended_Coefficient":
        extended_model.params[structural_variables].values
})

structural_comparison["Coefficient_Change"] = (
    structural_comparison["Extended_Coefficient"]
    - structural_comparison["Baseline_Coefficient"]
)

structural_comparison.to_csv(
    tables / "structural_coefficient_comparison.csv",
    index=False
)


# ============================================================
# 10. SAVE FITTED VALUES AND RESIDUALS
# ============================================================

extended_prediction_results = pd.DataFrame({
    "Row_Index": df_regression.index,

    "Actual_Log_Price":
        df_regression["log_sale_price"].values,

    "Fitted_Log_Price": extended_fitted,

    "Residual": extended_residuals
})

extended_prediction_results.to_csv(
    tables / "extended_fitted_values_residuals.csv",
    index=False
)

# These are explanatory in-sample fitted values.


# ============================================================
# FIGURE 21: EPC PRICE PREMIUM ESTIMATES
# ============================================================

premium_values = epc_premium_summary[
    "Estimated_Price_Difference_Percentage"
].to_numpy()

lower_errors = (
    premium_values
    - epc_premium_summary["CI_Lower_95"].to_numpy()
)

upper_errors = (
    epc_premium_summary["CI_Upper_95"].to_numpy()
    - premium_values
)

fig, ax = plt.subplots(figsize=(10, 6))

positions = np.arange(len(epc_premium_summary))

ax.errorbar(
    premium_values,
    positions,
    xerr=[lower_errors, upper_errors],
    fmt="o",
    color="#326B98",
    ecolor="#326B98",
    markersize=8,
    capsize=5,
    linewidth=2
)

ax.axvline(
    0,
    color="#555555",
    linestyle="--",
    linewidth=1.5
)

ax.set_yticks(positions)

ax.set_yticklabels([
    f"{value}-point EPC increase"
    for value in epc_premium_summary[
        "EPC_Point_Increase"
    ]
])

ax.set_title(
    "Adjusted EPC Price Differences with 95% Confidence Intervals"
)

ax.set_xlabel("Estimated Price Difference (%)")
ax.set_ylabel("EPC Score Change")

fig.tight_layout()

fig.savefig(
    figures / "21_epc_price_premium_estimates.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# FIGURE 22: MODEL EXPLANATORY PERFORMANCE
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(2)
width = 0.32

baseline_bars = ax.bar(
    x - width / 2,
    [
        baseline_model.rsquared,
        baseline_model.rsquared_adj
    ],
    width,
    label="Baseline Model",
    color="#326B98"
)

extended_bars = ax.bar(
    x + width / 2,
    [
        extended_model.rsquared,
        extended_model.rsquared_adj
    ],
    width,
    label="Extended Model",
    color="#198F85"
)

ax.bar_label(
    baseline_bars,
    fmt="%.5f",
    padding=5
)

ax.bar_label(
    extended_bars,
    fmt="%.5f",
    padding=5
)

ax.set_xticks(x)

ax.set_xticklabels([
    "R-squared",
    "Adjusted R-squared"
])

ax.set_ylim(0, 1)

ax.set_title(
    "Baseline and EPC-Extended Model Explanatory Performance"
)

ax.set_ylabel("Coefficient of Determination")

ax.legend()

fig.tight_layout()

fig.savefig(
    figures / "22_baseline_extended_model_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# 11. SAVE MODEL
# ============================================================

(models / "extended_formula.txt").write_text(
    extended_formula,
    encoding="utf-8"
)

(models / "extended_ols_summary.txt").write_text(
    extended_coefficients.to_string(index=False)
    + "\n\nMODEL PERFORMANCE\n"
    + extended_metrics.to_string(index=False),
    encoding="utf-8"
)

extended_model.save(
    str(models / "extended_ols_model.pkl")
)

# The global robust F-test is not recalculated here because
# sparse categorical groups require further diagnostics.


# ============================================================
# 12. FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("STEP 7: EXTENDED HEDONIC OLS REGRESSION COMPLETED")
print("=" * 70)

print(f"Observations: {int(extended_model.nobs):,}")
print(f"Estimated parameters: {len(extended_model.params)}")

print("\nEPC COEFFICIENT RESULTS")

print(f"EPC coefficient: {epc_beta:.8f}")
print(f"Robust standard error: {epc_standard_error:.8f}")
print(f"T-statistic: {epc_t_statistic:.6f}")
print(f"P-value: {epc_p_value:.6e}")

print(
    f"95% confidence interval: "
    f"[{epc_ci_lower:.8f}, {epc_ci_upper:.8f}]"
)

print("\nEPC PRICE PREMIUM ESTIMATES")

print(
    epc_premium_summary.round(6).to_string(index=False)
)

print("\nBASELINE VS EXTENDED MODEL")

print(
    model_comparison.round(6).to_string(index=False)
)

print("\nINCREMENTAL EXPLANATORY PERFORMANCE")

print(f"Incremental R-squared: {incremental_r_squared:.8f}")

print(
    f"Incremental adjusted R-squared: "
    f"{incremental_adjusted_r_squared:.8f}"
)

print(f"Partial R-squared: {partial_r_squared:.8f}")

print(
    f"In-sample RMSE reduction: "
    f"{rmse_reduction_percentage:.6f}%"
)

print("\nRobust standard errors:", extended_model.cov_type)

print("All extended model validation checks passed.")
print("Regression tables and figures exported successfully.")
print("=" * 70)


# %% [markdown]
# # Step 8: Hypothesis Testing
#
# This stage evaluates the research hypotheses using the
# baseline and EPC-extended hedonic regression models.
#
# Objectives:
# - Test the adjusted association between EPC scores
#   and residential sale prices.
# - Perform a heteroskedasticity-robust Wald test.
# - Evaluate statistical significance at the 5% level.
# - Calculate economic effect sizes and confidence intervals.
# - Assess incremental explanatory performance.
# - Distinguish statistical significance from practical value.
# - Document preliminary research hypothesis decisions.
#
# The predictive component of H2 will be evaluated separately
# using the independent 2025 test dataset.
#
# Regression estimates represent conditional associations
# and should not be interpreted as causal effects.

# %%

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import t, f
from pathlib import Path

# ============================================================
# STEP 8: HYPOTHESIS TESTING
# ============================================================

tables = Path("outputs/tables")
figures = Path("outputs/figures")

tables.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)

alpha = 0.05


# ============================================================
# 1. VALIDATE NESTED MODEL SPECIFICATIONS
# ============================================================

assert baseline_model.nobs == extended_model.nobs

assert np.array_equal(
    baseline_model.model.endog,
    extended_model.model.endog
)

assert set(baseline_model.params.index).issubset(
    extended_model.params.index
)

assert len(extended_model.params) == (
    len(baseline_model.params) + 1
)

assert "epc_score" not in baseline_model.params.index
assert "epc_score" in extended_model.params.index

assert baseline_model.cov_type == extended_model.cov_type


# ============================================================
# 2. EXTRACT EPC COEFFICIENT STATISTICS
# ============================================================

beta = float(
    extended_model.params["epc_score"]
)

standard_error = float(
    extended_model.bse["epc_score"]
)

t_statistic = float(
    extended_model.tvalues["epc_score"]
)

p_value_two_sided = float(
    extended_model.pvalues["epc_score"]
)

degrees_of_freedom = float(
    extended_model.df_resid
)

ci_lower, ci_upper = (
    extended_model.conf_int(alpha=alpha)
    .loc["epc_score"]
)

# Directional hypothesis: positive EPC association

p_value_one_sided = float(
    t.sf(t_statistic, degrees_of_freedom)
)


# ============================================================
# 3. HYPOTHESIS 1 EVALUATION
# ============================================================

# Use the conservative two-sided significance criterion
# together with the expected positive coefficient direction.

h1_supported = (
    beta > 0
    and p_value_two_sided < alpha
)

h1_decision = (
    "Supported by current model"
    if h1_supported
    else "Not supported by current model"
)

h1_results = pd.DataFrame([{
    "Hypothesis": "H1",
    "Independent_Variable": "EPC Score",
    "Dependent_Variable": "Log Sale Price",
    "Coefficient": beta,
    "Robust_Standard_Error": standard_error,
    "T_Statistic": t_statistic,
    "P_Value_Two_Sided": p_value_two_sided,
    "P_Value_One_Sided": p_value_one_sided,
    "CI_Lower_95": ci_lower,
    "CI_Upper_95": ci_upper,
    "Significance_Level": alpha,
    "Covariance_Type": extended_model.cov_type,
    "Decision": h1_decision
}])

h1_results.to_csv(
    tables / "hypothesis_h1_results.csv",
    index=False
)


# ============================================================
# 4. HETEROSKEDASTICITY-ROBUST WALD TEST
# ============================================================

# For a single linear restriction:
#
# H0: EPC coefficient = 0
#
# The robust Wald F statistic equals the squared robust
# t statistic. This avoids the full-model joint restriction
# covariance warning associated with sparse categories.

wald_test = extended_model.wald_test(
    "epc_score = 0",
    use_f=True,
    scalar=True
)

wald_f_statistic = float(
    np.asarray(wald_test.statistic).item()
)

wald_p_value = float(
    np.asarray(wald_test.pvalue).item()
)

wald_df_numerator = 1

wald_df_denominator = degrees_of_freedom

# Independently verify the single-restriction result.

expected_wald_f = t_statistic ** 2

expected_wald_p = float(
    f.sf(
        expected_wald_f,
        wald_df_numerator,
        wald_df_denominator
    )
)

assert np.isclose(
    wald_f_statistic,
    expected_wald_f
)

assert np.isclose(
    wald_p_value,
    expected_wald_p,
    rtol=1e-6,
    atol=1e-15
)

wald_significant = wald_p_value < alpha

wald_results = pd.DataFrame([{
    "Test": "HC1 Robust Wald F-Test",
    "Null_Hypothesis": "EPC coefficient equals zero",
    "F_Statistic": wald_f_statistic,
    "Numerator_DF": wald_df_numerator,
    "Denominator_DF": wald_df_denominator,
    "P_Value": wald_p_value,
    "Significance_Level": alpha,
    "Decision": (
        "Reject H0"
        if wald_significant
        else "Fail to reject H0"
    )
}])

wald_results.to_csv(
    tables / "robust_wald_test_results.csv",
    index=False
)


# ============================================================
# 5. ECONOMIC EFFECT SIZE
# ============================================================

effect_size_records = []

for score_change in [1, 5, 10, 20]:

    effect_percentage = (
        100 * np.expm1(beta * score_change)
    )

    lower_percentage = (
        100 * np.expm1(ci_lower * score_change)
    )

    upper_percentage = (
        100 * np.expm1(ci_upper * score_change)
    )

    effect_size_records.append({
        "EPC_Point_Increase": score_change,
        "Adjusted_Price_Difference_Percentage":
            effect_percentage,
        "CI_Lower_95": lower_percentage,
        "CI_Upper_95": upper_percentage
    })

effect_size_results = pd.DataFrame(
    effect_size_records
)

effect_size_results.to_csv(
    tables / "hypothesis_economic_effect_sizes.csv",
    index=False
)


# ============================================================
# 6. ILLUSTRATIVE BUSINESS IMPLICATIONS
# ============================================================

median_property_price = float(
    df_features["sale_price_gbp"].median()
)

mean_property_price = float(
    df_features["sale_price_gbp"].mean()
)

ten_point_effect = float(
    100 * np.expm1(10 * beta)
)

ten_point_lower = float(
    100 * np.expm1(10 * ci_lower)
)

ten_point_upper = float(
    100 * np.expm1(10 * ci_upper)
)

business_records = []

reference_prices = {
    "Median Sample Property": median_property_price,
    "Mean Sample Property": mean_property_price
}

for property_label, price in reference_prices.items():

    business_records.append({
        "Illustrative_Property": property_label,
        "Reference_Price_GBP": price,
        "EPC_Point_Increase": 10,
        "Estimated_Difference_Percentage":
            ten_point_effect,
        "Illustrative_Price_Difference_GBP":
            price * ten_point_effect / 100,
        "Illustrative_CI_Lower_GBP":
            price * ten_point_lower / 100,
        "Illustrative_CI_Upper_GBP":
            price * ten_point_upper / 100
    })

business_implications = pd.DataFrame(
    business_records
)

business_implications.to_csv(
    tables / "illustrative_business_implications.csv",
    index=False
)

# These monetary examples illustrate the estimated
# association. They are not individual property valuations,
# guaranteed returns or causal renovation benefits.


# ============================================================
# 7. HYPOTHESIS 2: EXPLANATORY PERFORMANCE
# ============================================================

delta_r_squared = (
    extended_model.rsquared
    - baseline_model.rsquared
)

delta_adjusted_r_squared = (
    extended_model.rsquared_adj
    - baseline_model.rsquared_adj
)

delta_aic = (
    extended_model.aic
    - baseline_model.aic
)

delta_bic = (
    extended_model.bic
    - baseline_model.bic
)

rmse_reduction = (
    (baseline_rmse - extended_rmse)
    / baseline_rmse * 100
)

partial_r_squared = (
    (baseline_model.ssr - extended_model.ssr)
    / baseline_model.ssr
)

explanatory_improvement = (
    delta_adjusted_r_squared > 0
    and wald_significant
)

h2_explanatory_decision = (
    "Explanatory component supported"
    if explanatory_improvement
    else "Explanatory component not supported"
)

h2_results = pd.DataFrame([{
    "Hypothesis": "H2",
    "Baseline_R_Squared": baseline_model.rsquared,
    "Extended_R_Squared": extended_model.rsquared,
    "Incremental_R_Squared": delta_r_squared,
    "R_Squared_Improvement_Percentage_Points":
        delta_r_squared * 100,
    "Incremental_Adjusted_R_Squared":
        delta_adjusted_r_squared,
    "Partial_R_Squared": partial_r_squared,
    "AIC_Change": delta_aic,
    "BIC_Change": delta_bic,
    "In_Sample_RMSE_Reduction_Percentage":
        rmse_reduction,
    "Robust_Wald_P_Value": wald_p_value,
    "Explanatory_Decision": h2_explanatory_decision,
    "Predictive_Decision": "Pending 2025 holdout evaluation",
    "Overall_Decision": "Pending"
}])

h2_results.to_csv(
    tables / "hypothesis_h2_results.csv",
    index=False
)


# ============================================================
# 8. HYPOTHESIS DECISION SUMMARY
# ============================================================

hypothesis_summary = pd.DataFrame([
    {
        "Hypothesis": "H1",
        "Description":
            "Positive adjusted EPC-price association",
        "Test": "HC1 robust coefficient test",
        "P_Value": p_value_two_sided,
        "Decision": h1_decision,
        "Status": "Subject to robustness checks"
    },
    {
        "Hypothesis": "H2 - Explanatory",
        "Description":
            "EPC improves explanatory performance",
        "Test": "Robust Wald test and model fit comparison",
        "P_Value": wald_p_value,
        "Decision": h2_explanatory_decision,
        "Status": "Explanatory assessment completed"
    },
    {
        "Hypothesis": "H2 - Predictive",
        "Description":
            "EPC improves out-of-sample prediction",
        "Test": "Independent 2025 holdout evaluation",
        "P_Value": np.nan,
        "Decision": "Pending",
        "Status": "Predictive analysis required"
    }
])

hypothesis_summary.to_csv(
    tables / "research_hypothesis_summary.csv",
    index=False
)


# ============================================================
# FIGURE 23: EPC COEFFICIENT AND CONFIDENCE INTERVAL
# ============================================================

fig, ax = plt.subplots(figsize=(10, 4))

ax.errorbar(
    beta,
    0,
    xerr=[
        [beta - ci_lower],
        [ci_upper - beta]
    ],
    fmt="o",
    color="#326B98",
    ecolor="#326B98",
    markersize=10,
    capsize=7,
    linewidth=2
)

ax.axvline(
    0,
    color="#C0392B",
    linestyle="--",
    linewidth=1.5,
    label="Null Hypothesis"
)

ax.set_yticks([0])
ax.set_yticklabels(["EPC Score"])

ax.set_xlim(
    min(0, ci_lower) - 0.0002,
    max(0, ci_upper) + 0.0003
)

ax.set_title(
    "Adjusted EPC Regression Coefficient and 95% CI"
)

ax.set_xlabel(
    "Estimated Coefficient on Log Sale Price"
)

ax.annotate(
    f"Coefficient = {beta:.6f}\n"
    f"p = {p_value_two_sided:.2e}",
    xy=(beta, 0),
    xytext=(0, 28),
    textcoords="offset points",
    ha="center"
)

ax.set_ylim(-0.5, 0.5)

ax.legend(loc="lower right")

fig.tight_layout()

fig.savefig(
    figures / "23_epc_hypothesis_test.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# FIGURE 24: ILLUSTRATIVE EPC PRICE DIFFERENCE
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

score_changes = np.arange(0, 21)

estimated_effects = (
    100 * np.expm1(beta * score_changes)
)

lower_effects = (
    100 * np.expm1(ci_lower * score_changes)
)

upper_effects = (
    100 * np.expm1(ci_upper * score_changes)
)

ax.plot(
    score_changes,
    estimated_effects,
    color="#198F85",
    linewidth=2.5,
    label="Estimated Price Difference"
)

ax.fill_between(
    score_changes,
    lower_effects,
    upper_effects,
    color="#198F85",
    alpha=0.18,
    label="95% Confidence Interval"
)

ax.scatter(
    10,
    ten_point_effect,
    color="#326B98",
    s=70,
    zorder=3
)

ax.annotate(
    f"10 points: {ten_point_effect:.2f}%",
    xy=(10, ten_point_effect),
    xytext=(15, -25),
    textcoords="offset points"
)

ax.axhline(
    0,
    color="#555555",
    linestyle="--",
    linewidth=1
)

ax.set_title(
    "Model-Implied Price Differences Across EPC Score Changes"
)

ax.set_xlabel("EPC Score Increase")
ax.set_ylabel("Adjusted Price Difference (%)")

ax.legend()

fig.tight_layout()

fig.savefig(
    figures / "24_epc_economic_effect.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# 9. FINAL VALIDATION
# ============================================================

assert 0 <= p_value_two_sided <= 1
assert 0 <= p_value_one_sided <= 1
assert 0 <= wald_p_value <= 1

assert ci_lower <= beta <= ci_upper

assert delta_r_squared >= -1e-10

assert np.isfinite(
    effect_size_results.select_dtypes(
        include=np.number
    ).to_numpy()
).all()


# ============================================================
# 10. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("STEP 8: HYPOTHESIS TESTING COMPLETED")
print("=" * 70)

print("\nHYPOTHESIS 1 RESULTS")

print(f"EPC coefficient: {beta:.8f}")
print(f"Robust standard error: {standard_error:.8f}")
print(f"T-statistic: {t_statistic:.6f}")
print(f"Two-sided p-value: {p_value_two_sided:.6e}")
print(f"One-sided p-value: {p_value_one_sided:.6e}")
print(f"Decision: {h1_decision}")

print("\nROBUST WALD TEST")

print(f"F-statistic: {wald_f_statistic:.6f}")
print(f"P-value: {wald_p_value:.6e}")

print(
    "Decision:",
    "Reject H0"
    if wald_significant
    else "Fail to reject H0"
)

print("\nECONOMIC EFFECT SIZE")

print(
    f"10-point EPC price difference: "
    f"{ten_point_effect:.6f}%"
)

print(
    f"95% confidence interval: "
    f"[{ten_point_lower:.6f}%, "
    f"{ten_point_upper:.6f}%]"
)

print("\nILLUSTRATIVE BUSINESS IMPLICATIONS")

print(
    business_implications.round(2)
    .to_string(index=False)
)

print("\nHYPOTHESIS 2 RESULTS")

print(f"Incremental R-squared: {delta_r_squared:.8f}")

print(
    f"R-squared improvement: "
    f"{delta_r_squared * 100:.6f} percentage points"
)

print(f"AIC change: {delta_aic:.6f}")
print(f"BIC change: {delta_bic:.6f}")

print(
    f"In-sample RMSE reduction: "
    f"{rmse_reduction:.6f}%"
)

print(f"Explanatory decision: {h2_explanatory_decision}")
print("Predictive decision: Pending")

print("\nAll hypothesis validation checks passed.")
print("Hypothesis testing tables and figures exported.")
print("=" * 70)


# %% [markdown]
# # Step 9: Regression Diagnostics
#
# This stage evaluates the statistical reliability of the
# baseline and EPC-extended hedonic regression models.
#
# Objectives:
# - Assess multicollinearity using VIF.
# - Test heteroskedasticity using the Breusch-Pagan test.
# - Examine residual normality using the Jarque-Bera test.
# - Identify influential observations using Cook's distance.
# - Investigate high-leverage observations.
# - Examine regression design and covariance matrix ranks.
# - Investigate sparse categorical groups.
# - Generate diagnostic figures and statistical tables.
#
# Diagnostic thresholds are used for screening rather than
# automatic observation or predictor removal. Robustness
# analysis will assess the impact of identified limitations.

# %%

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import probplot
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera

# ============================================================
# STEP 9: REGRESSION DIAGNOSTICS
# ============================================================

tables = Path("outputs/tables")
figures = Path("outputs/figures")

tables.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)

diagnostic_models = {
    "Baseline": baseline_model,
    "Extended": extended_model
}

diagnostic_records = []
vif_records = []
influence_records = []
rank_records = []

# ============================================================
# 1. MODEL DIAGNOSTICS
# ============================================================

for model_name, model in diagnostic_models.items():

    X = np.asarray(model.model.exog, dtype=float)
    residuals = np.asarray(model.resid, dtype=float)
    fitted = np.asarray(model.fittedvalues, dtype=float)

    n, p = X.shape

    variable_names = model.model.exog_names

    row_indices = np.asarray(
        model.model.data.row_labels
    )

    # --------------------------------------------------------
    # 2. REGRESSION DESIGN AND COVARIANCE RANK
    # --------------------------------------------------------

    design_rank = int(model.model.rank)

    covariance = np.asarray(
        model.cov_params(),
        dtype=float
    )

    covariance_rank = np.linalg.matrix_rank(
        covariance
    )

    non_intercept = [
        i for i, name in enumerate(variable_names)
        if name != "Intercept"
    ]

    constraint_covariance = covariance[
        np.ix_(non_intercept, non_intercept)
    ]

    constraint_rank = np.linalg.matrix_rank(
        constraint_covariance
    )

    rank_records.append({
        "Model": model_name,
        "Parameters": p,
        "Design_Matrix_Rank": design_rank,
        "Full_Rank_Design": design_rank == p,
        "Covariance_Matrix_Rank": covariance_rank,
        "Joint_Constraints": len(non_intercept),
        "Constraint_Covariance_Rank": constraint_rank,
        "Covariance_Rank_Deficiency":
            covariance_rank < p
    })

    # --------------------------------------------------------
    # 3. VARIANCE INFLATION FACTOR
    # --------------------------------------------------------

    # For a full-rank OLS design with an intercept:
    # VIF = diagonal of inverse(X'X) multiplied by
    # the centred sum of squares of each predictor.
    #
    # This avoids repeatedly fitting auxiliary regressions.

    if design_rank != p:
        raise ValueError(
            f"{model_name} design is rank deficient."
        )

    if "Intercept" not in variable_names:
        raise ValueError(
            "This VIF calculation requires an intercept."
        )

    centred_X = X - X.mean(axis=0)

    centred_sum_squares = np.sum(
        centred_X ** 2,
        axis=0
    )

    normalized_covariance = np.asarray(
        model.normalized_cov_params
    )

    vif_values = (
        np.diag(normalized_covariance)
        * centred_sum_squares
    )

    for variable, vif in zip(
        variable_names,
        vif_values
    ):

        if variable == "Intercept":
            continue

        if vif >= 10:
            classification = "High"
        elif vif >= 5:
            classification = "Moderate"
        else:
            classification = "Low"

        vif_records.append({
            "Model": model_name,
            "Variable": variable,
            "VIF": float(vif),
            "Classification": classification
        })

    # --------------------------------------------------------
    # 4. BREUSCH-PAGAN HETEROSKEDASTICITY TEST
    # --------------------------------------------------------

    bp_lm, bp_p, bp_f, bp_f_p = het_breuschpagan(
        residuals,
        X,
        robust=True
    )

    diagnostic_records.append({
        "Model": model_name,
        "Test": "Koenker-Breusch-Pagan",
        "Statistic": bp_lm,
        "P_Value": bp_p,
        "Decision": (
            "Heteroskedasticity detected"
            if bp_p < 0.05
            else "Insufficient evidence of heteroskedasticity"
        )
    })

    # --------------------------------------------------------
    # 5. JARQUE-BERA NORMALITY TEST
    # --------------------------------------------------------

    jb_stat, jb_p, skewness, kurtosis = jarque_bera(
        residuals
    )

    diagnostic_records.append({
        "Model": model_name,
        "Test": "Jarque-Bera",
        "Statistic": jb_stat,
        "P_Value": jb_p,
        "Decision": (
            "Reject residual normality"
            if jb_p < 0.05
            else "Fail to reject residual normality"
        )
    })

    # --------------------------------------------------------
    # 6. LEVERAGE CALCULATION
    # --------------------------------------------------------

    # Efficient diagonal calculation of the hat matrix:
    # H = X @ pseudoinverse(X)
    #
    # Avoid constructing the complete n-by-n matrix.

    leverage = np.einsum(
        "ij,ji->i",
        X,
        model.model.pinv_wexog
    )

    leverage = np.clip(leverage, 0, 1)

    leverage_threshold = 2 * p / n

    near_unit_leverage = (
        (1 - leverage) <= 1e-8
    )

    valid_influence = ~near_unit_leverage

    # --------------------------------------------------------
    # 7. STUDENTIZED RESIDUALS AND COOK'S DISTANCE
    # --------------------------------------------------------

    mse = float(model.mse_resid)

    studentized_residuals = np.full(n, np.nan)

    cooks_distance = np.full(n, np.nan)

    studentized_residuals[valid_influence] = (
        residuals[valid_influence]
        / np.sqrt(
            mse * (1 - leverage[valid_influence])
        )
    )

    cooks_distance[valid_influence] = (
        residuals[valid_influence] ** 2
        * leverage[valid_influence]
        / (
            p * mse
            * (1 - leverage[valid_influence]) ** 2
        )
    )

    cooks_threshold = 4 / n

    high_leverage = (
        leverage > leverage_threshold
    )

    influential = (
        cooks_distance > cooks_threshold
    )

    large_residual = (
        np.abs(studentized_residuals) > 3
    )

    influence_table = pd.DataFrame({
        "Model": model_name,
        "Row_Index": row_indices,
        "Actual_Log_Price": np.asarray(
            model.model.endog
        ),
        "Fitted_Log_Price": fitted,
        "Residual": residuals,
        "Studentized_Residual":
            studentized_residuals,
        "Leverage": leverage,
        "Cooks_Distance": cooks_distance,
        "High_Leverage": high_leverage,
        "Influential_Observation": influential,
        "Large_Residual": large_residual,
        "Near_Unit_Leverage": near_unit_leverage,
        "Influence_Evaluable": valid_influence
    })

    influence_table["Flagged_For_Review"] = (
        high_leverage
        | influential
        | large_residual
        | near_unit_leverage
    )

    influence_records.append(influence_table)

    # --------------------------------------------------------
    # 8. MODEL DIAGNOSTIC SUMMARY
    # --------------------------------------------------------

    diagnostic_summary = pd.DataFrame([{
        "Model": model_name,
        "Observations": n,
        "Parameters": p,
        "Residual_Mean": residuals.mean(),
        "Residual_SD": residuals.std(ddof=1),
        "Residual_Skewness": skewness,
        "Residual_Kurtosis": kurtosis,
        "BP_LM_Statistic": bp_lm,
        "BP_LM_P_Value": bp_p,
        "BP_F_Statistic": bp_f,
        "BP_F_P_Value": bp_f_p,
        "Jarque_Bera_Statistic": jb_stat,
        "Jarque_Bera_P_Value": jb_p,
        "Leverage_Threshold": leverage_threshold,
        "High_Leverage_Count":
            int(high_leverage.sum()),
        "Near_Unit_Leverage_Count":
            int(near_unit_leverage.sum()),
        "Maximum_Leverage": leverage.max(),
        "Cooks_Distance_Threshold": cooks_threshold,
        "Influential_Observation_Count":
            int(influential.sum()),
        "Large_Residual_Count":
            int(large_residual.sum()),
        "Undefined_Influence_Count":
            int((~valid_influence).sum()),
        "Covariance_Type": model.cov_type
    }])

    diagnostic_summary.to_csv(
        tables / f"{model_name.lower()}_diagnostic_summary.csv",
        index=False
    )

    # ========================================================
    # 9. REGRESSION DIAGNOSTIC VISUALISATIONS
    # ========================================================

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 11)
    )

    # A. Residuals versus fitted values

    axes[0, 0].scatter(
        fitted,
        residuals,
        alpha=0.15,
        s=10,
        color="#326B98"
    )

    axes[0, 0].axhline(
        0,
        color="#C0392B",
        linestyle="--"
    )

    axes[0, 0].set_title(
        "Residuals vs Fitted Values"
    )

    axes[0, 0].set_xlabel("Fitted Log Sale Price")
    axes[0, 0].set_ylabel("Residual")

    # B. Normal Q-Q plot

    (theoretical, ordered), (
        slope, intercept, correlation
    ) = probplot(
        residuals,
        dist="norm"
    )

    axes[0, 1].scatter(
        theoretical,
        ordered,
        s=8,
        alpha=0.35,
        color="#326B98"
    )

    axes[0, 1].plot(
        theoretical,
        slope * theoretical + intercept,
        color="#C0392B",
        linewidth=2
    )

    axes[0, 1].set_title("Normal Q-Q Plot")
    axes[0, 1].set_xlabel("Theoretical Quantiles")
    axes[0, 1].set_ylabel("Observed Residual Quantiles")

    # C. Cook's distance

    positions = np.arange(n)

    positive_cook = (
        valid_influence
        & (cooks_distance > 0)
    )

    axes[1, 0].scatter(
        positions[positive_cook],
        cooks_distance[positive_cook],
        s=8,
        alpha=0.35,
        color="#326B98"
    )

    axes[1, 0].axhline(
        cooks_threshold,
        color="#C0392B",
        linestyle="--",
        label="4/n screening threshold"
    )

    axes[1, 0].set_yscale("log")

    axes[1, 0].set_title("Cook's Distance")
    axes[1, 0].set_xlabel("Observation Position")

    axes[1, 0].set_ylabel(
        "Cook's Distance (Log Scale)"
    )

    axes[1, 0].legend()

    # D. Leverage

    axes[1, 1].scatter(
        positions,
        leverage,
        s=8,
        alpha=0.35,
        color="#198F85"
    )

    axes[1, 1].scatter(
        positions[near_unit_leverage],
        leverage[near_unit_leverage],
        s=40,
        color="#C0392B",
        label="Near-unit leverage"
    )

    axes[1, 1].axhline(
        leverage_threshold,
        color="#C0392B",
        linestyle="--",
        label="2p/n screening threshold"
    )

    axes[1, 1].set_title("Observation Leverage")
    axes[1, 1].set_xlabel("Observation Position")
    axes[1, 1].set_ylabel("Leverage")
    axes[1, 1].legend()

    fig.suptitle(
        f"{model_name} Hedonic OLS Regression Diagnostics",
        fontsize=18,
        fontweight="bold"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    figure_number = (
        "25" if model_name == "Baseline" else "26"
    )

    fig.savefig(
        figures / (
            f"{figure_number}_"
            f"{model_name.lower()}_regression_diagnostics.png"
        ),
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


# ============================================================
# 10. EXPORT COMBINED DIAGNOSTIC RESULTS
# ============================================================

diagnostic_tests = pd.DataFrame(
    diagnostic_records
)

vif_results = pd.DataFrame(
    vif_records
)

influence_results = pd.concat(
    influence_records,
    ignore_index=True
)

rank_results = pd.DataFrame(
    rank_records
)

diagnostic_tests.to_csv(
    tables / "regression_diagnostic_tests.csv",
    index=False
)

vif_results.to_csv(
    tables / "regression_vif_results.csv",
    index=False
)

influence_results.to_csv(
    tables / "regression_influence_results.csv",
    index=False
)

rank_results.to_csv(
    tables / "regression_covariance_rank.csv",
    index=False
)

# Export flagged observations separately

flagged_observations = influence_results.loc[
    influence_results["Flagged_For_Review"]
].copy()

flagged_observations.to_csv(
    tables / "flagged_regression_observations.csv",
    index=False
)

# Export near-unit leverage observations separately

near_unit_observations = influence_results.loc[
    influence_results["Near_Unit_Leverage"]
].copy()

near_unit_observations.to_csv(
    tables / "near_unit_leverage_observations.csv",
    index=False
)


# ============================================================
# 11. SPARSE CATEGORICAL GROUP INVESTIGATION
# ============================================================

sparse_group_records = []

categorical_diagnostic_variables = [
    "property_type",
    "tenure",
    "construction_age_band",
    "postcode_sector",
    "sale_year",
    "sale_month"
]

for variable in categorical_diagnostic_variables:

    counts = df_regression[
        variable
    ].value_counts(dropna=False)

    sparse_counts = counts[counts < 5]

    for category, count in sparse_counts.items():

        sparse_group_records.append({
            "Variable": variable,
            "Category": category,
            "Observations": int(count),
            "Singleton_Category": count == 1
        })

sparse_category_results = pd.DataFrame(
    sparse_group_records,
    columns=[
        "Variable",
        "Category",
        "Observations",
        "Singleton_Category"
    ]
)

sparse_category_results.to_csv(
    tables / "sparse_categorical_groups.csv",
    index=False
)


# ============================================================
# 12. MISSING ROOM COUNTS AND CONSTRUCTION AGE
# ============================================================

age_missingness = (
    df_regression.groupby("construction_age_band")
    .agg(
        Total_Observations=("log_sale_price", "size"),
        Missing_Room_Count=(
            "habitable_rooms_missing", "sum"
        ),
        Missing_Room_Proportion=(
            "habitable_rooms_missing", "mean"
        )
    )
)

age_missingness["Missing_Room_Percentage"] = (
    age_missingness["Missing_Room_Proportion"] * 100
)

age_missingness.to_csv(
    tables / "construction_age_room_missingness.csv"
)


# ============================================================
# FIGURE 27: STRUCTURAL PREDICTOR VIF VALUES
# ============================================================

main_predictors = [
    "total_floor_area_sqm",
    "rooms_model",
    "habitable_rooms_missing",
    "new_build",
    "epc_score"
]

main_vif = vif_results.loc[
    vif_results["Variable"].isin(main_predictors)
].copy()

main_vif.to_csv(
    tables / "main_predictor_vif_results.csv",
    index=False
)

extended_vif = main_vif.loc[
    main_vif["Model"] == "Extended"
].sort_values("VIF")

vif_labels = {
    "total_floor_area_sqm": "Floor Area",
    "rooms_model": "Habitable Rooms",
    "habitable_rooms_missing": "Missing Room Indicator",
    "new_build": "New Build",
    "epc_score": "EPC Score"
}

fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.barh(
    extended_vif["Variable"].map(vif_labels),
    extended_vif["VIF"],
    color=[
        "#C0392B" if value >= 10
        else "#E5A33D" if value >= 5
        else "#326B98"
        for value in extended_vif["VIF"]
    ]
)

ax.set_xscale("log")
ax.set_xlim(
    1,
    max(12, extended_vif["VIF"].max() * 1.5)
)

ax.axvline(
    5,
    color="#E5A33D",
    linestyle="--",
    label="VIF = 5"
)

ax.axvline(
    10,
    color="#C0392B",
    linestyle="--",
    label="VIF = 10"
)

ax.bar_label(
    bars,
    labels=[
        f"{value:.2f}"
        for value in extended_vif["VIF"]
    ],
    padding=5
)

ax.set_title(
    "Multicollinearity of Main Extended Model Predictors"
)

ax.set_xlabel(
    "Variance Inflation Factor (Logarithmic Scale)"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    figures / "27_main_predictor_vif.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# 13. VALIDATION
# ============================================================

assert len(influence_results) == (
    baseline_model.nobs + extended_model.nobs
)

assert influence_results["Leverage"].between(
    0, 1
).all()

assert (
    influence_results["Cooks_Distance"]
    .dropna()
    .ge(0)
    .all()
)

assert np.isfinite(
    vif_results["VIF"]
).all()

assert rank_results["Full_Rank_Design"].all()


# ============================================================
# 14. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("STEP 9: REGRESSION DIAGNOSTICS COMPLETED")
print("=" * 70)

print("\nREGRESSION DIAGNOSTIC TESTS")

print(
    diagnostic_tests.to_string(index=False)
)

print("\nMAIN PREDICTOR VIF RESULTS")

print(
    main_vif.round(4).to_string(index=False)
)

print("\nREGRESSION DESIGN AND COVARIANCE RANK")

print(
    rank_results.to_string(index=False)
)

print("\nSPARSE CATEGORICAL GROUPS")

print(
    sparse_category_results.to_string(index=False)
)

print("\nINFLUENCE ANALYSIS")

for model_name in diagnostic_models:

    result = influence_results.loc[
        influence_results["Model"] == model_name
    ]

    print(f"\n{model_name} Model:")

    print(
        "High-leverage observations:",
        result["High_Leverage"].sum()
    )

    print(
        "Influential observations:",
        result["Influential_Observation"].sum()
    )

    print(
        "Large studentized residuals:",
        result["Large_Residual"].sum()
    )

    print(
        "Near-unit leverage observations:",
        result["Near_Unit_Leverage"].sum()
    )

print("\nDiagnostic figures generated: 3")
print("Records automatically removed: 0")
print("Predictors automatically removed: 0")

print("\nAll diagnostic validation checks passed.")
print("Diagnostic tables and figures exported.")
print("=" * 70)


# %% [markdown]
# # Step 10: Robustness and Sensitivity Analysis
#
# This stage evaluates the stability of the estimated EPC-price
# association under alternative regression specifications.
#
# Objectives:
# - Investigate missing-room multicollinearity.
# - Examine alternative missing-data treatments.
# - Address sparse categorical groups.
# - Evaluate identical-record and outlier sensitivity.
# - Examine alternative floor-area specifications.
# - Assess postcode-clustered standard errors.
# - Estimate categorical EPC price differences.
# - Compare coefficients and 95% confidence intervals.
#
# The primary analytical dataset remains unchanged.
# Sensitivity results are reported without selecting models
# solely on the basis of statistical significance.

# %%

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

from pathlib import Path
from statsmodels.stats.multitest import multipletests

tables = Path("outputs/tables")
figures = Path("outputs/figures")

for folder in (tables, figures):
    folder.mkdir(parents=True, exist_ok=True)

robust_data = df_regression.copy(deep=True)

results = []


# ============================================================
# 1. ROBUSTNESS MODEL FUNCTIONS
# ============================================================

def fit_sensitivity(formula, data, clustered=False):

    model = smf.ols(
        formula=formula,
        data=data,
        missing="raise"
    )

    if clustered:

        return model.fit(
            cov_type="cluster",
            cov_kwds={
                "groups": data["postcode_sector"],
                "use_correction": True,
                "df_correction": True
            },
            use_t=True
        )

    return model.fit(
        cov_type="HC1",
        use_t=True
    )


def record_sensitivity(label, model):

    beta = model.params["epc_score"]

    lo, hi = (
        model.conf_int()
        .loc["epc_score"]
    )

    names = model.model.exog_names
    X = model.model.exog

    full_rank = model.model.rank == X.shape[1]

    vif = (
        np.diag(
            np.asarray(model.normalized_cov_params)
        )
        * np.sum(
            (X - X.mean(axis=0)) ** 2,
            axis=0
        )
    )

    leverage = np.einsum(
        "ij,ji->i",
        X,
        model.model.pinv_wexog
    )

    results.append({
        "Model": label,
        "N": int(model.nobs),
        "Coefficient": beta,
        "Robust_SE": model.bse["epc_score"],
        "P_Value": model.pvalues["epc_score"],

        "Premium_10_Points_Pct":
            100 * np.expm1(10 * beta),

        "CI_Lower_95":
            100 * np.expm1(10 * lo),

        "CI_Upper_95":
            100 * np.expm1(10 * hi),

        "R2": model.rsquared,
        "Adjusted_R2": model.rsquared_adj,
        "AIC": model.aic,
        "BIC": model.bic,

        "EPC_VIF":
            vif[names.index("epc_score")]
            if full_rank else np.nan,

        "Missing_Room_VIF":
            vif[names.index("habitable_rooms_missing")]
            if full_rank
            and "habitable_rooms_missing" in names
            else np.nan,

        "Parameters": X.shape[1],

        "Design_Rank":
            model.model.rank,

        "Covariance_Rank":
            np.linalg.matrix_rank(
                np.asarray(model.cov_params())
            ),

        "Near_Unit_Leverage":
            int(np.sum(1 - leverage <= 1e-8)),

        "Covariance": model.cov_type,

        "Full_Rank_Design": full_rank
    })


# ============================================================
# 2. REFERENCE MODEL
# ============================================================

record_sensitivity(
    "R0 Original extended",
    extended_model
)


# ============================================================
# 3. MISSING-ROOM SENSITIVITY SPECIFICATIONS
# ============================================================

no_indicator = extended_formula.replace(
    " + habitable_rooms_missing",
    ""
)

no_rooms = no_indicator.replace(
    " + rooms_model",
    ""
)

assert "habitable_rooms_missing" not in no_indicator
assert "rooms_model" not in no_rooms

complete_cases = robust_data.dropna(
    subset=["habitable_rooms"]
).copy()


# ============================================================
# 4. SPARSE CATEGORICAL GROUP TREATMENT
# ============================================================

pooled = robust_data.copy()

pooling_log = []

for column in [
    "construction_age_band",
    "postcode_sector"
]:

    counts = pooled[column].value_counts()

    rare_categories = counts[
        counts < 5
    ]

    for category, count in rare_categories.items():

        pooling_log.append({
            "Variable": column,
            "Category": category,
            "Count": count,
            "Replacement": "Other_sparse"
        })

    pooled[column] = (
        pooled[column]
        .astype(str)
        .where(
            ~pooled[column].isin(
                rare_categories.index
            ),
            "Other_sparse"
        )
    )

pooling_report = pd.DataFrame(pooling_log)

pooling_report.to_csv(
    tables / "robustness_sparse_category_mapping.csv",
    index=False
)


# ============================================================
# 5. IDENTICAL-RECORD SENSITIVITY
# ============================================================

original_columns = list(
    df_original.columns
)

unique_data = robust_data.drop_duplicates(
    subset=original_columns
).copy()

# Identical cleaned rows are excluded only in this
# sensitivity model, not in the primary analysis.


# ============================================================
# 6. EXTREME SALE PRICE SENSITIVITY
# ============================================================

q01, q99 = (
    robust_data["sale_price_gbp"]
    .quantile([0.01, 0.99])
)

trimmed = robust_data.loc[
    robust_data["sale_price_gbp"]
    .between(q01, q99)
].copy()


# ============================================================
# 7. INFLUENTIAL OBSERVATION SENSITIVITY
# ============================================================

flagged_indices = influence_results.loc[
    (
        influence_results["Model"]
        == "Extended"
    )
    &
    influence_results["Influential_Observation"],
    "Row_Index"
]

less_influential = robust_data.loc[
    ~robust_data.index.isin(flagged_indices)
].copy()

assert (
    len(robust_data) - len(less_influential)
    == flagged_indices.nunique()
)

# Excluding influential observations makes the original
# missing-room specification rank deficient.
#
# Therefore, R7 uses the no-indicator specification.
# Its appropriate comparison model is R1.


# ============================================================
# 8. DEFINE ALL SENSITIVITY MODELS
# ============================================================

specifications = [

    (
        "R1 No missing indicator",
        no_indicator,
        robust_data,
        False
    ),

    (
        "R2 No room variables",
        no_rooms,
        robust_data,
        False
    ),

    (
        "R3 Complete cases",
        no_indicator,
        complete_cases,
        False
    ),

    (
        "R4 Pooled sparse categories",
        extended_formula,
        pooled,
        False
    ),

    (
        "R4b Pooled + no indicator",
        no_indicator,
        pooled,
        False
    ),

    (
        "R5 Identical rows excluded",
        extended_formula,
        unique_data,
        False
    ),

    (
        "R6 Price tails excluded",
        extended_formula,
        trimmed,
        False
    ),

    (
        "R7 High Cook distance excluded",
        no_indicator,
        less_influential,
        False
    ),

    (
        "R8 Log floor area",
        extended_formula.replace(
            "total_floor_area_sqm",
            "np.log(total_floor_area_sqm)"
        ),
        robust_data,
        False
    ),

    (
        "R9 Postcode clustered SE",
        extended_formula,
        robust_data,
        True
    )
]


# ============================================================
# 9. FIT SENSITIVITY MODELS
# ============================================================

for label, formula, sample, clustered in specifications:

    fitted_model = fit_sensitivity(
        formula,
        sample,
        clustered
    )

    record_sensitivity(
        label,
        fitted_model
    )

robustness_results = pd.DataFrame(results)

assert robustness_results[
    "Full_Rank_Design"
].all(), "Review rank-deficient sensitivity specification."

robustness_results[
    "Premium_Change_vs_R0_Pct_Points"
] = (
    robustness_results["Premium_10_Points_Pct"]
    - robustness_results.loc[
        0, "Premium_10_Points_Pct"
    ]
)

robustness_results["Positive_Significant"] = (
    (robustness_results["Coefficient"] > 0)
    &
    (robustness_results["P_Value"] < 0.05)
)

robustness_results.to_csv(
    tables / "robustness_model_comparison.csv",
    index=False
)


# ============================================================
# 10. CATEGORICAL EPC ROBUSTNESS MODEL
# ============================================================

categorical_formula = (
    baseline_formula
    + ' + C(epc_rating, Treatment(reference="D"))'
)

categorical_model = fit_sensitivity(
    categorical_formula,
    robust_data
)

assert (
    categorical_model.nobs
    == extended_model.nobs
)

assert (
    categorical_model.model.rank
    == len(categorical_model.params)
)

prefix = 'C(epc_rating, Treatment(reference="D"))'

category_records = []

for band in "ABCDEFG":

    term = f"{prefix}[T.{band}]"

    if band == "D":

        beta = 0.0
        lo = 0.0
        hi = 0.0
        p_value = np.nan

    else:

        beta = categorical_model.params[term]

        lo, hi = (
            categorical_model.conf_int()
            .loc[term]
        )

        p_value = categorical_model.pvalues[term]

    category_records.append({

        "EPC_Rating": band,

        "N": int(
            (robust_data["epc_rating"] == band)
            .sum()
        ),

        "Coefficient": beta,

        "Premium_vs_D_Pct":
            100 * np.expm1(beta),

        "CI_Lower_95":
            100 * np.expm1(lo),

        "CI_Upper_95":
            100 * np.expm1(hi),

        "P_Value": p_value
    })

categorical_epc_results = pd.DataFrame(
    category_records
)


# ============================================================
# 11. MULTIPLE COMPARISON CORRECTION
# ============================================================

non_reference = (
    categorical_epc_results["EPC_Rating"] != "D"
)

categorical_epc_results.loc[
    non_reference,
    "Holm_P_Value"
] = multipletests(
    categorical_epc_results.loc[
        non_reference,
        "P_Value"
    ],
    method="holm"
)[1]

categorical_epc_results.to_csv(
    tables / "categorical_epc_robustness.csv",
    index=False
)


# ============================================================
# 12. CATEGORICAL EPC JOINT WALD TEST
# ============================================================

terms = [
    f"{prefix}[T.{band}]"
    for band in "ABCEFG"
]

R = np.zeros(
    (
        len(terms),
        len(categorical_model.params)
    )
)

for i, term in enumerate(terms):

    R[
        i,
        categorical_model.params.index.get_loc(term)
    ] = 1

cov_restrictions = (
    R
    @ np.asarray(categorical_model.cov_params())
    @ R.T
)

joint_rank = np.linalg.matrix_rank(
    cov_restrictions
)

joint_f = np.nan
joint_p = np.nan

if joint_rank == len(terms):

    joint_test = categorical_model.wald_test(
        R,
        use_f=True,
        scalar=True
    )

    joint_f = float(
        np.asarray(joint_test.statistic).item()
    )

    joint_p = float(
        np.asarray(joint_test.pvalue).item()
    )

categorical_model_fit = pd.DataFrame([{

    "Observations": int(categorical_model.nobs),
    "R2": categorical_model.rsquared,
    "Adjusted_R2": categorical_model.rsquared_adj,
    "AIC": categorical_model.aic,
    "BIC": categorical_model.bic,
    "Joint_Test_Rank": joint_rank,
    "Joint_Wald_F": joint_f,
    "Joint_P_Value": joint_p

}])

categorical_model_fit.to_csv(
    tables / "categorical_epc_model_fit.csv",
    index=False
)


# ============================================================
# 13. ROBUSTNESS VISUALISATION FUNCTION
# ============================================================

def robustness_plot(
    data,
    label_col,
    effect_col,
    title,
    filename,
    xlabel
):

    estimates = data[effect_col].to_numpy()

    positions = np.arange(len(data))

    lower_errors = np.maximum(
        0,
        estimates
        - data["CI_Lower_95"].to_numpy()
    )

    upper_errors = np.maximum(
        0,
        data["CI_Upper_95"].to_numpy()
        - estimates
    )

    fig, ax = plt.subplots(
        figsize=(
            11,
            max(5, len(data) * 0.55 + 1.5)
        )
    )

    ax.errorbar(
        estimates,
        positions,
        xerr=[
            lower_errors,
            upper_errors
        ],
        fmt="o",
        capsize=4,
        color="#326B98"
    )

    ax.axvline(
        0,
        color="grey",
        linestyle="--"
    )

    ax.set_yticks(
        positions,
        data[label_col]
    )

    ax.invert_yaxis()

    ax.set_title(title)

    ax.set_xlabel(xlabel)

    fig.tight_layout()

    fig.savefig(
        figures / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


# ============================================================
# FIGURE 28: CONTINUOUS EPC SENSITIVITY
# ============================================================

robustness_plot(

    robustness_results,

    "Model",

    "Premium_10_Points_Pct",

    "EPC Association Across Sensitivity Models",

    "28_epc_robustness_comparison.png",

    "Price Difference per 10 EPC Points (%)"
)


# ============================================================
# FIGURE 29: CATEGORICAL EPC ROBUSTNESS
# ============================================================

robustness_plot(

    categorical_epc_results,

    "EPC_Rating",

    "Premium_vs_D_Pct",

    "Adjusted EPC Rating Differences (D Reference)",

    "29_categorical_epc_premiums.png",

    "Price Difference Relative to EPC D (%)"
)


# ============================================================
# 14. FINAL VALIDATION
# ============================================================

assert len(df_regression) == len(robust_data)

assert len(robustness_results) == 11

assert len(categorical_epc_results) == 7

assert robustness_results["P_Value"].between(
    0, 1
).all()

assert np.isfinite(
    robustness_results["Coefficient"]
).all()

assert (
    robustness_results["CI_Lower_95"]
    <= robustness_results["Premium_10_Points_Pct"]
).all()

assert (
    robustness_results["CI_Upper_95"]
    >= robustness_results["Premium_10_Points_Pct"]
).all()


# ============================================================
# 15. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("STEP 10: ROBUSTNESS AND SENSITIVITY ANALYSIS COMPLETED")
print("=" * 75)

print("\nCONTINUOUS EPC SENSITIVITY RESULTS")

print(
    robustness_results[
        [
            "Model",
            "N",
            "Premium_10_Points_Pct",
            "CI_Lower_95",
            "CI_Upper_95",
            "P_Value",
            "Covariance_Rank",
            "Parameters"
        ]
    ].to_string(
        index=False,
        float_format=lambda v: f"{v:.6g}"
    )
)

print("\nCATEGORICAL EPC RESULTS")

print(
    categorical_epc_results.to_string(
        index=False,
        float_format=lambda v: f"{v:.6g}"
    )
)

print("\nCATEGORICAL MODEL FIT")

print(
    categorical_model_fit.to_string(
        index=False
    )
)

print("\nSPARSE CATEGORY TREATMENT")

print(
    pooling_report.to_string(
        index=False
    )
)

print(
    "\nPositive and significant continuous EPC models:",
    robustness_results["Positive_Significant"].sum(),
    "/",
    len(robustness_results)
)

print(
    f"Categorical joint Wald p-value: {joint_p:.6g}"
)

print("\nPrimary dataset unchanged.")
print("Robustness figures generated: 2")
print("All robustness validation checks passed.")
print("Robustness results exported successfully.")
print("=" * 75)


# %% [markdown]
# # Step 11: Time-Based Train/Test Split
#
# This stage prepares independent training and testing
# datasets for the predictive modelling component.
#
# Objectives:
# - Apply a chronological train/test split.
# - Use 2021-2024 transactions for model training.
# - Reserve 2025 transactions for out-of-sample evaluation.
# - Calculate missing-value imputation parameters using
#   training observations only.
# - Fit categorical encoding using training data only.
# - Handle sparse and previously unseen categories.
# - Prevent target leakage.
# - Prepare comparable baseline and EPC-extended datasets.
# - Export preprocessing parameters for reproducibility.
#
# The testing dataset is not used to estimate preprocessing
# parameters or train predictive models.

# %%

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# ============================================================
# STEP 11: TIME-BASED TRAIN/TEST SPLIT
# ============================================================

tables = Path("outputs/tables")
figures = Path("outputs/figures")
models = Path("outputs/models")
prediction_dir = Path("outputs/predictive_data")

for folder in [
    tables,
    figures,
    models,
    prediction_dir
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. PREPARE PREDICTIVE DATASET
# ============================================================

df_prediction = df_features.copy(deep=True)

assert df_prediction.index.is_unique

assert df_prediction["sale_year"].between(
    2021, 2025
).all()


# ============================================================
# 2. DEFINE PREDICTIVE FEATURES
# ============================================================

predictive_numeric_columns = [
    "total_floor_area_sqm",
    "habitable_rooms",
    "habitable_rooms_missing",
    "new_build",
    "time_trend"
]

predictive_category_columns = [
    "property_type",
    "tenure",
    "construction_age_band",
    "postcode_sector",
    "sale_month"
]

predictive_baseline_columns = (
    predictive_numeric_columns
    + predictive_category_columns
)

predictive_extended_columns = (
    predictive_baseline_columns
    + ["epc_score"]
)

predictive_target = "log_sale_price"

forbidden_features = {
    "sale_price_gbp",
    "log_sale_price",
    "price_per_sqm"
}

assert not forbidden_features.intersection(
    predictive_extended_columns
)


# ============================================================
# 3. CHRONOLOGICAL DATASET SPLIT
# ============================================================

train_df = df_prediction.loc[
    df_prediction["sale_year"].between(
        2021, 2024
    )
].copy()

test_df = df_prediction.loc[
    df_prediction["sale_year"] == 2025
].copy()

assert len(train_df) + len(test_df) == len(
    df_prediction
)

assert train_df.index.intersection(
    test_df.index
).empty

assert (
    train_df["sale_year"].max()
    < test_df["sale_year"].min()
)

assert (
    train_df["time_trend"].max()
    < test_df["time_trend"].min()
)


# ============================================================
# 4. TRAINING AND TESTING TARGETS
# ============================================================

y_train = train_df[
    predictive_target
].astype(float).copy()

y_test = test_df[
    predictive_target
].astype(float).copy()

y_train_gbp = train_df[
    "sale_price_gbp"
].astype(float).copy()

y_test_gbp = test_df[
    "sale_price_gbp"
].astype(float).copy()


# ============================================================
# 5. TRAINING-ONLY MEDIAN IMPUTATION
# ============================================================

predictive_room_median = float(
    train_df["habitable_rooms"].median()
)

assert np.isfinite(predictive_room_median)

train_processed = train_df.copy()
test_processed = test_df.copy()

imputation_records = []

for dataset_name, dataset in [
    ("Training", train_processed),
    ("Testing", test_processed)
]:

    missing_count = int(
        dataset["habitable_rooms"].isna().sum()
    )

    dataset["habitable_rooms_missing"] = (
        dataset["habitable_rooms"]
        .isna()
        .astype(int)
    )

    dataset["habitable_rooms"] = (
        dataset["habitable_rooms"]
        .fillna(predictive_room_median)
    )

    imputation_records.append({
        "Dataset": dataset_name,
        "Observations": len(dataset),
        "Imputed_Records": missing_count,
        "Training_Median": predictive_room_median,
        "Imputation_Method": "Training median",
        "Remaining_Missing": int(
            dataset["habitable_rooms"].isna().sum()
        )
    })

imputation_summary = pd.DataFrame(
    imputation_records
)

imputation_summary.to_csv(
    tables / "predictive_imputation_summary.csv",
    index=False
)


# ============================================================
# 6. TRAINING-ONLY CATEGORICAL PREPROCESSING
# ============================================================

# Categories with fewer than five training observations
# are pooled for construction age and postcode sector.
#
# Previously unseen test categories are mapped to the
# most frequent encoded training category.
#
# No category frequencies are estimated using test data.

minimum_category_count = 5

sparse_pool_label = "__OTHER_SPARSE__"

pooling_columns = [
    "construction_age_band",
    "postcode_sector"
]

encoding_schema = {}

encoding_audit_records = []

category_mapping_records = []

train_encoded_blocks = []
test_encoded_blocks = []

for column in predictive_category_columns:

    assert train_processed[column].notna().all()
    assert test_processed[column].notna().all()

    train_values = (
        train_processed[column].astype(str)
    )

    test_values = (
        test_processed[column].astype(str)
    )

    train_counts = train_values.value_counts()

    assert sparse_pool_label not in train_counts.index

    if column in pooling_columns:

        rare_categories = train_counts.loc[
            train_counts < minimum_category_count
        ].index.tolist()

    else:

        rare_categories = []

    # Pool rare categories using training frequencies.

    train_mapped = train_values.replace(
        rare_categories,
        sparse_pool_label
    )

    mapped_counts = train_mapped.value_counts()

    # Select a deterministic reference category
    # using training data only.

    reference_category = sorted(
        mapped_counts.items(),
        key=lambda item: (
            -item[1],
            item[0]
        )
    )[0][0]

    known_categories = [
        reference_category
    ] + sorted(
        set(train_mapped)
        - {reference_category}
    )

    # Identify previously unseen test categories.

    unseen_mask = ~test_values.isin(
        train_counts.index
    )

    unseen_counts = test_values.loc[
        unseen_mask
    ].value_counts()

    for category, count in unseen_counts.items():

        category_mapping_records.append({
            "Variable": column,
            "Original_Category": category,
            "Dataset": "Testing",
            "Observations": int(count),
            "Mapped_Category": reference_category,
            "Reason": "Unseen training category"
        })

    # Apply the training-derived mapping.

    test_mapped = test_values.where(
        ~unseen_mask,
        reference_category
    )

    test_mapped = test_mapped.replace(
        rare_categories,
        sparse_pool_label
    )

    for category in rare_categories:

        category_mapping_records.append({
            "Variable": column,
            "Original_Category": category,
            "Dataset": "Training",
            "Observations": int(
                train_counts.loc[category]
            ),
            "Mapped_Category": sparse_pool_label,
            "Reason": "Sparse training category"
        })

    encoding_schema[column] = {
        "Original_Training_Categories":
            train_counts.index.tolist(),

        "Rare_Categories":
            rare_categories,

        "Encoded_Categories":
            known_categories,

        "Reference_Category":
            reference_category,

        "Unseen_Category_Fallback":
            reference_category
    }

    # Freeze the categorical vocabulary.

    train_categorical = pd.Categorical(
        train_mapped,
        categories=known_categories
    )

    test_categorical = pd.Categorical(
        test_mapped,
        categories=known_categories
    )

    assert not pd.isna(
        train_categorical
    ).any()

    assert not pd.isna(
        test_categorical
    ).any()

    # Drop the reference category to avoid
    # the dummy-variable trap.

    train_dummies = pd.get_dummies(
        train_categorical,
        prefix=column,
        prefix_sep="__",
        drop_first=True,
        dtype=float
    )

    test_dummies = pd.get_dummies(
        test_categorical,
        prefix=column,
        prefix_sep="__",
        drop_first=True,
        dtype=float
    )

    train_dummies.index = train_processed.index
    test_dummies.index = test_processed.index

    assert train_dummies.columns.equals(
        test_dummies.columns
    )

    train_encoded_blocks.append(train_dummies)
    test_encoded_blocks.append(test_dummies)

    encoding_audit_records.append({
        "Variable": column,
        "Original_Training_Categories":
            len(train_counts),

        "Pooled_Training_Categories":
            len(rare_categories),

        "Encoded_Categories":
            len(known_categories),

        "Dummy_Features":
            train_dummies.shape[1],

        "Unseen_Test_Categories":
            len(unseen_counts),

        "Unseen_Test_Records":
            int(unseen_mask.sum()),

        "Reference_Category":
            reference_category
    })


# ============================================================
# 7. EXPORT CATEGORICAL ENCODING AUDIT
# ============================================================

encoding_audit = pd.DataFrame(
    encoding_audit_records
)

encoding_audit.to_csv(
    tables / "predictive_encoding_summary.csv",
    index=False
)

category_mapping_report = pd.DataFrame(
    category_mapping_records,
    columns=[
        "Variable",
        "Original_Category",
        "Dataset",
        "Observations",
        "Mapped_Category",
        "Reason"
    ]
)

category_mapping_report.to_csv(
    tables / "predictive_category_mapping.csv",
    index=False
)


# ============================================================
# 8. CREATE BASELINE FEATURE MATRICES
# ============================================================

X_train_baseline = pd.concat(
    [
        train_processed[
            predictive_numeric_columns
        ].astype(float)
    ]
    + train_encoded_blocks,
    axis=1
)

X_test_baseline = pd.concat(
    [
        test_processed[
            predictive_numeric_columns
        ].astype(float)
    ]
    + test_encoded_blocks,
    axis=1
)


# ============================================================
# 9. CREATE EPC-EXTENDED FEATURE MATRICES
# ============================================================

X_train_extended = (
    X_train_baseline.copy(deep=True)
)

X_test_extended = (
    X_test_baseline.copy(deep=True)
)

X_train_extended["epc_score"] = (
    train_processed["epc_score"]
    .astype(float)
)

X_test_extended["epc_score"] = (
    test_processed["epc_score"]
    .astype(float)
)


# ============================================================
# 10. VALIDATE FEATURE MATRICES
# ============================================================

feature_matrices = {
    "X_train_baseline": X_train_baseline,
    "X_test_baseline": X_test_baseline,
    "X_train_extended": X_train_extended,
    "X_test_extended": X_test_extended
}

for matrix_name, matrix in feature_matrices.items():

    assert matrix.columns.is_unique

    assert matrix.notna().all().all(), (
        f"Missing values in {matrix_name}"
    )

    assert np.isfinite(
        matrix.to_numpy(dtype=float)
    ).all(), (
        f"Non-finite values in {matrix_name}"
    )

    assert not forbidden_features.intersection(
        matrix.columns
    )

assert X_train_baseline.columns.equals(
    X_test_baseline.columns
)

assert X_train_extended.columns.equals(
    X_test_extended.columns
)

assert X_train_baseline.index.equals(
    y_train.index
)

assert X_test_baseline.index.equals(
    y_test.index
)

assert X_train_extended.index.equals(
    y_train.index
)

assert X_test_extended.index.equals(
    y_test.index
)

assert X_train_extended.drop(
    columns="epc_score"
).equals(
    X_train_baseline
)

assert X_test_extended.drop(
    columns="epc_score"
).equals(
    X_test_baseline
)

assert X_train_extended.shape[1] == (
    X_train_baseline.shape[1] + 1
)

assert X_train_baseline.nunique().gt(1).all()

assert "epc_score" not in (
    X_train_baseline.columns
)

assert np.isfinite(y_train).all()
assert np.isfinite(y_test).all()


# ============================================================
# 11. SAVE TRAINING AND TESTING DATASETS
# ============================================================

train_df.to_csv(
    prediction_dir / "training_dataset.csv",
    index=True,
    index_label="Row_Index"
)

test_df.to_csv(
    prediction_dir / "testing_dataset.csv",
    index=True,
    index_label="Row_Index"
)

for matrix_name, matrix in feature_matrices.items():

    matrix.to_csv(
        prediction_dir / f"{matrix_name}.csv",
        index=True,
        index_label="Row_Index"
    )

y_train.rename(
    "log_sale_price"
).to_csv(
    prediction_dir / "y_train.csv",
    index_label="Row_Index"
)

y_test.rename(
    "log_sale_price"
).to_csv(
    prediction_dir / "y_test.csv",
    index_label="Row_Index"
)

y_train_gbp.rename(
    "sale_price_gbp"
).to_csv(
    prediction_dir / "y_train_gbp.csv",
    index_label="Row_Index"
)

y_test_gbp.rename(
    "sale_price_gbp"
).to_csv(
    prediction_dir / "y_test_gbp.csv",
    index_label="Row_Index"
)


# ============================================================
# 12. SAVE PREPROCESSING CONFIGURATION
# ============================================================

predictive_preprocessing_config = {
    "Training_Years": [2021, 2022, 2023, 2024],
    "Testing_Years": [2025],

    "Target": predictive_target,

    "Room_Imputation_Method":
        "Training median",

    "Room_Imputation_Value":
        predictive_room_median,

    "Sparse_Category_Threshold":
        minimum_category_count,

    "Numeric_Columns":
        predictive_numeric_columns,

    "Categorical_Columns":
        predictive_category_columns,

    "Categorical_Encoding":
        encoding_schema,

    "Baseline_Feature_Names":
        X_train_baseline.columns.tolist(),

    "Extended_Feature_Names":
        X_train_extended.columns.tolist()
}

with open(
    models / "predictive_preprocessing.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        predictive_preprocessing_config,
        file,
        indent=4
    )


# ============================================================
# 13. TRAIN/TEST SPLIT SUMMARY
# ============================================================

split_summary = pd.DataFrame([
    {
        "Dataset": "Training",
        "Start_Year": 2021,
        "End_Year": 2024,
        "Observations": len(train_df),
        "Percentage":
            len(train_df)
            / len(df_prediction) * 100
    },
    {
        "Dataset": "Testing",
        "Start_Year": 2025,
        "End_Year": 2025,
        "Observations": len(test_df),
        "Percentage":
            len(test_df)
            / len(df_prediction) * 100
    }
])

split_summary.to_csv(
    tables / "train_test_split_summary.csv",
    index=False
)


# ============================================================
# 14. FEATURE MATRIX SUMMARY
# ============================================================

feature_matrix_summary = pd.DataFrame([
    {
        "Dataset": name,
        "Observations": matrix.shape[0],
        "Features": matrix.shape[1],
        "Missing_Values": int(
            matrix.isna().sum().sum()
        )
    }

    for name, matrix in feature_matrices.items()
])

feature_matrix_summary.to_csv(
    tables / "predictive_feature_matrix_summary.csv",
    index=False
)


# ============================================================
# FIGURE 30: CHRONOLOGICAL TRAIN/TEST SPLIT
# ============================================================

split_counts = (
    df_prediction.groupby("sale_year")
    .size()
    .sort_index()
)

split_colors = [
    "#326B98" if year < 2025
    else "#198F85"

    for year in split_counts.index
]

fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.bar(
    split_counts.index.astype(str),
    split_counts.values,
    color=split_colors,
    width=0.65
)

ax.bar_label(
    bars,
    labels=[
        f"{value:,}"
        for value in split_counts.values
    ],
    padding=5
)

ax.axvline(
    3.5,
    color="#C0392B",
    linestyle="--",
    linewidth=2
)

ax.text(
    1.5,
    split_counts.max() * 1.13,
    "Training: 2021-2024",
    ha="center",
    fontweight="bold",
    color="#326B98"
)

ax.text(
    4,
    split_counts.max() * 1.13,
    "Test: 2025",
    ha="center",
    fontweight="bold",
    color="#198F85"
)

ax.set_ylim(
    0,
    split_counts.max() * 1.25
)

ax.set_title(
    "Chronological Training and Testing Dataset Split"
)

ax.set_xlabel("Transaction Year")
ax.set_ylabel("Number of Transactions")

fig.tight_layout()

fig.savefig(
    figures / "30_chronological_train_test_split.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# FIGURE 31: MISSING-ROOM IMPUTATION
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

missing_counts = np.array([
    train_df["habitable_rooms"].isna().sum(),
    test_df["habitable_rooms"].isna().sum()
])

total_counts = np.array([
    len(train_df),
    len(test_df)
])

available_counts = (
    total_counts - missing_counts
)

labels = [
    "Training",
    "Testing"
]

available_percentages = (
    available_counts / total_counts * 100
)

missing_percentages = (
    missing_counts / total_counts * 100
)

available_bars = ax.bar(
    labels,
    available_percentages,
    color="#326B98",
    label="Originally available"
)

missing_bars = ax.bar(
    labels,
    missing_percentages,
    bottom=available_percentages,
    color="#E5A33D",
    label="Imputed using training median"
)

ax.bar_label(
    available_bars,
    labels=[
        f"{count:,}\n({pct:.1f}%)"

        for count, pct in zip(
            available_counts,
            available_percentages
        )
    ],
    label_type="center"
)

ax.bar_label(
    missing_bars,
    labels=[
        f"{count:,}\n({pct:.1f}%)"

        for count, pct in zip(
            missing_counts,
            missing_percentages
        )
    ],
    label_type="center"
)

ax.set_ylim(0, 115)

ax.set_title(
    "Training and Testing Habitable-Room Imputation"
)

ax.set_ylabel("Percentage of Observations (%)")

ax.legend(loc="upper center")

fig.tight_layout()

fig.savefig(
    figures / "31_predictive_room_imputation.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# 15. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("STEP 11: TIME-BASED TRAIN/TEST SPLIT COMPLETED")
print("=" * 75)

print("\nTRAIN/TEST SPLIT")

print(
    split_summary.round(4)
    .to_string(index=False)
)

print("\nMISSING VALUE IMPUTATION")

print(
    imputation_summary.to_string(index=False)
)

print("\nCATEGORICAL ENCODING")

print(
    encoding_audit.to_string(index=False)
)

print("\nFEATURE MATRIX DIMENSIONS")

print(
    feature_matrix_summary.to_string(index=False)
)

print("\nUNSEEN CATEGORY MAPPING")

print(
    category_mapping_report.loc[
        category_mapping_report["Dataset"]
        == "Testing"
    ].to_string(index=False)
)

print("\nChronological split: Verified")
print("Overlapping row indices: 0")
print("Training-only preprocessing: Verified")
print("Target-derived predictors: Excluded")
print("Missing predictor values: 0")
print("Predictive preparation figures generated: 2")
print("Predictive models trained: 0")

print("\nAll predictive data validation checks passed.")
print("Predictive datasets exported successfully.")
print("=" * 75)


# %% [markdown]
# # Step 12: Predictive Modelling
#
# This stage develops baseline and EPC-extended linear
# regression models using residential transactions from
# 2021 to 2024.
#
# Objectives:
# - Train the baseline predictive regression model.
# - Train the extended model including EPC scores.
# - Maintain identical training and testing observations.
# - Calculate training-derived Duan smearing factors.
# - Generate log-price and GBP predictions for 2025.
# - Save trained models and regression coefficients.
# - Export predictions for independent model evaluation.
#
# The 2025 testing dataset is not used for model fitting,
# preprocessing estimation or smearing factor calculation.

# %%

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# STEP 12: PREDICTIVE MODELLING
# ============================================================

tables = Path("outputs/tables")
models = Path("outputs/models")
figures = Path("outputs/figures")
prediction_dir = Path("outputs/predictive_data")

for folder in [
    tables,
    models,
    figures,
    prediction_dir
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. VALIDATE INPUT DATA
# ============================================================

assert X_train_baseline.index.equals(y_train.index)
assert X_test_baseline.index.equals(y_test.index)

assert X_train_extended.index.equals(y_train.index)
assert X_test_extended.index.equals(y_test.index)

assert X_train_baseline.columns.equals(
    X_test_baseline.columns
)

assert X_train_extended.columns.equals(
    X_test_extended.columns
)

assert X_train_extended.drop(
    columns="epc_score"
).equals(X_train_baseline)

assert X_test_extended.drop(
    columns="epc_score"
).equals(X_test_baseline)

assert train_df.index.intersection(
    test_df.index
).empty

assert train_df["sale_year"].max() == 2024
assert test_df["sale_year"].min() == 2025

assert np.isfinite(y_train).all()
assert np.isfinite(y_train_gbp).all()


# ============================================================
# 2. DEFINE PREDICTIVE MODELS
# ============================================================

predictive_models = {
    "Baseline": {
        "model": LinearRegression(
            fit_intercept=True
        ),
        "X_train": X_train_baseline,
        "X_test": X_test_baseline
    },

    "Extended": {
        "model": LinearRegression(
            fit_intercept=True
        ),
        "X_train": X_train_extended,
        "X_test": X_test_extended
    }
}

training_records = []
coefficient_records = []
smearing_records = []
prediction_audit_records = []

predictive_outputs = {}

train_predictions = pd.DataFrame({
    "Row_Index": train_df.index,
    "Sale_Year": train_df["sale_year"].to_numpy(),
    "Actual_Log_Price": y_train.to_numpy(),
    "Actual_Price_GBP": y_train_gbp.to_numpy()
})

test_predictions = pd.DataFrame({
    "Row_Index": test_df.index,
    "Sale_Year": test_df["sale_year"].to_numpy(),
    "Sale_Month": test_df["sale_month"].to_numpy(),
    "Actual_Log_Price": y_test.to_numpy(),
    "Actual_Price_GBP": y_test_gbp.to_numpy(),
    "EPC_Score": test_df["epc_score"].to_numpy(),
    "EPC_Rating": test_df["epc_rating"].to_numpy(),
    "Property_Type": test_df["property_type"].to_numpy(),
    "Postcode_Sector": test_df["postcode_sector"].to_numpy()
})


# ============================================================
# 3. TRAIN BASELINE AND EXTENDED MODELS
# ============================================================

for model_name, specification in predictive_models.items():

    model = specification["model"]

    X_train = specification["X_train"]

    X_test = specification["X_test"]

    # Training data only.

    model.fit(
        X_train,
        y_train
    )

    assert model.n_features_in_ == X_train.shape[1]

    assert model.rank_ == X_train.shape[1], (
        f"{model_name} predictive design is rank deficient."
    )

    assert np.isfinite(model.coef_).all()

    assert np.isfinite(model.intercept_)

    # --------------------------------------------------------
    # 4. TRAINING LOG-PRICE PREDICTIONS
    # --------------------------------------------------------

    predicted_train_log = model.predict(
        X_train
    )

    training_residuals = (
        y_train.to_numpy()
        - predicted_train_log
    )

    # --------------------------------------------------------
    # 5. TRAINING-DERIVED DUAN SMEARING FACTOR
    # --------------------------------------------------------

    smearing_factor = float(
        np.mean(
            np.exp(training_residuals)
        )
    )

    assert np.isfinite(smearing_factor)

    assert smearing_factor > 0

    predicted_train_gbp = (
        np.exp(predicted_train_log)
        * smearing_factor
    )

    # --------------------------------------------------------
    # 6. GENERATE 2025 TEST PREDICTIONS
    # --------------------------------------------------------

    predicted_test_log = model.predict(
        X_test
    )

    predicted_test_gbp_naive = np.exp(
        predicted_test_log
    )

    predicted_test_gbp = (
        predicted_test_gbp_naive
        * smearing_factor
    )

    assert len(predicted_test_log) == len(y_test)

    assert np.isfinite(predicted_test_log).all()

    assert np.isfinite(predicted_test_gbp).all()

    assert (predicted_test_gbp > 0).all()

    # --------------------------------------------------------
    # 7. RECORD TRAINING PERFORMANCE
    # --------------------------------------------------------

    training_records.append({

        "Model": model_name,

        "Training_Observations":
            len(X_train),

        "Testing_Observations":
            len(X_test),

        "Encoded_Features":
            X_train.shape[1],

        "Design_Rank":
            model.rank_,

        "Training_R2_Log":
            r2_score(
                y_train,
                predicted_train_log
            ),

        "Training_RMSE_Log":
            np.sqrt(
                mean_squared_error(
                    y_train,
                    predicted_train_log
                )
            ),

        "Training_MAE_Log":
            mean_absolute_error(
                y_train,
                predicted_train_log
            ),

        "Training_R2_GBP":
            r2_score(
                y_train_gbp,
                predicted_train_gbp
            ),

        "Training_RMSE_GBP":
            np.sqrt(
                mean_squared_error(
                    y_train_gbp,
                    predicted_train_gbp
                )
            ),

        "Training_MAE_GBP":
            mean_absolute_error(
                y_train_gbp,
                predicted_train_gbp
            ),

        "Smearing_Factor":
            smearing_factor,

        "EPC_Included":
            model_name == "Extended"

    })

    # --------------------------------------------------------
    # 8. SAVE MODEL COEFFICIENTS
    # --------------------------------------------------------

    coefficient_records.append({
        "Model": model_name,
        "Variable": "Intercept",
        "Coefficient": model.intercept_
    })

    for variable, coefficient in zip(
        X_train.columns,
        model.coef_
    ):

        coefficient_records.append({
            "Model": model_name,
            "Variable": variable,
            "Coefficient": coefficient
        })

    # --------------------------------------------------------
    # 9. RECORD SMEARING PARAMETERS
    # --------------------------------------------------------

    smearing_records.append({

        "Model": model_name,

        "Training_Observations":
            len(training_residuals),

        "Mean_Training_Residual":
            np.mean(training_residuals),

        "Training_Residual_SD":
            np.std(training_residuals, ddof=1),

        "Smearing_Factor":
            smearing_factor,

        "Adjustment_Percentage":
            (smearing_factor - 1) * 100,

        "Estimated_From":
            "2021-2024 training residuals"

    })

    # --------------------------------------------------------
    # 10. STORE TRAINING AND TEST PREDICTIONS
    # --------------------------------------------------------

    train_predictions[
        f"{model_name}_Predicted_Log"
    ] = predicted_train_log

    train_predictions[
        f"{model_name}_Predicted_GBP"
    ] = predicted_train_gbp

    train_predictions[
        f"{model_name}_Residual_Log"
    ] = training_residuals

    test_predictions[
        f"{model_name}_Predicted_Log"
    ] = predicted_test_log

    test_predictions[
        f"{model_name}_Predicted_GBP_Naive"
    ] = predicted_test_gbp_naive

    test_predictions[
        f"{model_name}_Predicted_GBP"
    ] = predicted_test_gbp

    # --------------------------------------------------------
    # 11. PREDICTION RANGE AUDIT
    # --------------------------------------------------------

    training_minimum = float(y_train_gbp.min())

    training_maximum = float(y_train_gbp.max())

    prediction_audit_records.append({

        "Model": model_name,

        "Minimum_Prediction_GBP":
            predicted_test_gbp.min(),

        "Median_Prediction_GBP":
            np.median(predicted_test_gbp),

        "Maximum_Prediction_GBP":
            predicted_test_gbp.max(),

        "Below_Training_Minimum":
            int(
                (predicted_test_gbp < training_minimum)
                .sum()
            ),

        "Above_Training_Maximum":
            int(
                (predicted_test_gbp > training_maximum)
                .sum()
            )

    })

    # No predictions are clipped or removed.

    # --------------------------------------------------------
    # 12. SAVE TRAINED MODEL AND PREPROCESSING
    # --------------------------------------------------------

    model_bundle = {
        "model": model,

        "model_name":
            model_name,

        "feature_names":
            X_train.columns.tolist(),

        "smearing_factor":
            smearing_factor,

        "training_years":
            [2021, 2022, 2023, 2024],

        "target":
            "log_sale_price",

        "preprocessing":
            predictive_preprocessing_config
    }

    joblib.dump(
        model_bundle,
        models / (
            f"predictive_{model_name.lower()}_model.joblib"
        )
    )

    predictive_outputs[model_name] = {
        "model": model,
        "smearing_factor": smearing_factor,
        "training_log_predictions": predicted_train_log,
        "training_gbp_predictions": predicted_train_gbp,
        "training_residuals": training_residuals,
        "testing_log_predictions": predicted_test_log,
        "testing_gbp_predictions": predicted_test_gbp
    }


# ============================================================
# 13. EXPORT PREDICTIVE MODEL RESULTS
# ============================================================

predictive_training_results = pd.DataFrame(
    training_records
)

predictive_coefficients = pd.DataFrame(
    coefficient_records
)

smearing_summary = pd.DataFrame(
    smearing_records
)

prediction_range_audit = pd.DataFrame(
    prediction_audit_records
)

predictive_training_results.to_csv(
    tables / "predictive_training_performance.csv",
    index=False
)

predictive_coefficients.to_csv(
    tables / "predictive_model_coefficients.csv",
    index=False
)

smearing_summary.to_csv(
    tables / "duan_smearing_factors.csv",
    index=False
)

prediction_range_audit.to_csv(
    tables / "predictive_range_audit.csv",
    index=False
)

train_predictions.to_csv(
    prediction_dir / "training_predictions.csv",
    index=False
)

test_predictions.to_csv(
    prediction_dir / "testing_predictions_2025.csv",
    index=False
)


# ============================================================
# 14. EXTENDED MODEL EPC COEFFICIENT
# ============================================================

predictive_epc_coefficient = float(
    predictive_coefficients.loc[
        (
            predictive_coefficients["Model"]
            == "Extended"
        )
        &
        (
            predictive_coefficients["Variable"]
            == "epc_score"
        ),
        "Coefficient"
    ].iloc[0]
)

predictive_epc_summary = pd.DataFrame([{

    "Training_Period": "2021-2024",

    "EPC_Coefficient":
        predictive_epc_coefficient,

    "Implied_10_Point_Price_Difference_Pct":
        100 * np.expm1(
            10 * predictive_epc_coefficient
        )

}])

predictive_epc_summary.to_csv(
    tables / "predictive_epc_coefficient.csv",
    index=False
)

# This coefficient is derived from a predictive model.
# Formal statistical inference is reported separately
# using the explanatory models from Steps 6-10.


# ============================================================
# FIGURE 32: TRAINING MODEL PERFORMANCE
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    predictive_training_results["Model"],
    predictive_training_results["Training_R2_Log"],
    color=["#326B98", "#198F85"],
    width=0.5
)

ax.bar_label(
    bars,
    fmt="%.6f",
    padding=6
)

ax.set_ylim(0, 1)

ax.set_title(
    "In-Sample Predictive Model Training Performance"
)

ax.set_xlabel("Predictive Model")
ax.set_ylabel("Training R-squared (Log Price)")

fig.tight_layout()

fig.savefig(
    figures / "32_predictive_training_performance.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# FIGURE 33: DUAN SMEARING CORRECTION
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    smearing_summary["Model"],
    smearing_summary["Adjustment_Percentage"],
    color=["#326B98", "#198F85"],
    width=0.5
)

ax.bar_label(
    bars,
    labels=[
        f"{value:.4f}%"
        for value in smearing_summary[
            "Adjustment_Percentage"
        ]
    ],
    padding=5
)

ax.set_ylim(
    0,
    max(
        1,
        smearing_summary[
            "Adjustment_Percentage"
        ].max() * 1.25
    )
)

ax.set_title(
    "Training-Derived Duan Smearing Adjustment"
)

ax.set_xlabel("Predictive Model")

ax.set_ylabel(
    "Adjustment to Exponentiated Predictions (%)"
)

fig.tight_layout()

fig.savefig(
    figures / "33_duan_smearing_adjustment.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# 15. FINAL VALIDATION
# ============================================================

assert len(predictive_outputs) == 2

assert len(train_predictions) == len(train_df)

assert len(test_predictions) == len(test_df)

assert test_predictions["Row_Index"].is_unique

assert len(predictive_training_results) == 2

assert np.isfinite(
    test_predictions.select_dtypes(
        include=np.number
    ).to_numpy()
).all()

assert (
    predictive_training_results.loc[
        predictive_training_results["Model"]
        == "Extended",
        "Training_R2_Log"
    ].iloc[0]

    >=

    predictive_training_results.loc[
        predictive_training_results["Model"]
        == "Baseline",
        "Training_R2_Log"
    ].iloc[0] - 1e-10
)

assert (
    models / "predictive_baseline_model.joblib"
).exists()

assert (
    models / "predictive_extended_model.joblib"
).exists()


# ============================================================
# 16. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("STEP 12: PREDICTIVE MODELLING COMPLETED")
print("=" * 75)

print("\nTRAINING PERFORMANCE")

print(
    predictive_training_results.to_string(
        index=False,
        float_format=lambda v: f"{v:.6f}"
    )
)

print("\nDUAN SMEARING FACTORS")

print(
    smearing_summary.round(8)
    .to_string(index=False)
)

print("\nPREDICTIVE EPC COEFFICIENT")

print(
    predictive_epc_summary.round(8)
    .to_string(index=False)
)

print("\nTEST PREDICTION RANGE AUDIT")

print(
    prediction_range_audit.round(2)
    .to_string(index=False)
)

print("\nModels trained: 2")

print(
    f"Training observations per model: "
    f"{len(train_df):,}"
)

print(
    f"Testing predictions per model: "
    f"{len(test_df):,}"
)

print("Total testing predictions:", len(test_df) * 2)

print("Training period: 2021-2024")
print("Testing period: 2025")
print("Smearing factors: Training-derived")
print("Test data used for model fitting: No")
print("Predictions removed or clipped: 0")
print("Figures generated: 2")

print("\nAll predictive modelling validation checks passed.")
print("Models and predictions exported successfully.")
print("Independent model evaluation: Pending Step 13")
print("=" * 75)


# %% [markdown]
# # Step 13: Independent Predictive Model Evaluation
#
# This stage evaluates baseline and EPC-extended predictive
# models using the independent 2025 testing dataset.
#
# Objectives:
# - Calculate out-of-sample MAE, RMSE and R-squared.
# - Evaluate prediction accuracy on log-price and GBP scales.
# - Compare incremental predictive performance.
# - Assess percentage errors and systematic prediction bias.
# - Investigate extreme prediction errors.
# - Evaluate performance across property types and EPC ratings.
# - Determine the predictive component of H2.
# - Generate publication-quality evaluation figures.
#
# All test observations are retained. Models are not retrained,
# tuned or modified using the 2025 testing dataset.

# %%

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score
)

# ============================================================
# STEP 13: INDEPENDENT MODEL EVALUATION
# ============================================================

tables = Path("outputs/tables")
figures = Path("outputs/figures")
prediction_dir = Path("outputs/predictive_data")

for folder in (tables, figures, prediction_dir):
    folder.mkdir(parents=True, exist_ok=True)

evaluation_data = test_predictions.copy(deep=True)

model_names = ["Baseline", "Extended"]

assert len(evaluation_data) == len(test_df)
assert evaluation_data["Row_Index"].is_unique
assert evaluation_data["Sale_Year"].eq(2025).all()

assert np.array_equal(
    evaluation_data["Row_Index"].to_numpy(),
    test_df.index.to_numpy()
)

assert evaluation_data["Actual_Price_GBP"].gt(0).all()

evaluation_data["Floor_Area_SQM"] = (
    test_df["total_floor_area_sqm"].to_numpy()
)

evaluation_data["Construction_Age_Band"] = (
    test_df["construction_age_band"].to_numpy()
)

evaluation_data["New_Build"] = (
    test_df["new_build"].to_numpy()
)

gbp_formatter = FuncFormatter(
    lambda value, position: f"£{value:,.0f}"
)


# ============================================================
# 1. EVALUATION METRIC FUNCTION
# ============================================================

def calculate_prediction_metrics(
    actual,
    predicted,
    percentage_metrics=False
):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    assert len(actual) == len(predicted)
    assert np.isfinite(actual).all()
    assert np.isfinite(predicted).all()

    errors = predicted - actual

    metrics = {

        "Observations": len(actual),

        "MAE": mean_absolute_error(
            actual, predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "R2": (
            r2_score(actual, predicted)
            if len(actual) > 1
            and np.var(actual) > 0
            else np.nan
        ),

        "Median_Absolute_Error":
            median_absolute_error(actual, predicted),

        "Mean_Prediction_Bias":
            np.mean(errors)
    }

    if percentage_metrics:

        assert (actual > 0).all()

        metrics["MAPE"] = (
            100 * np.mean(
                np.abs(errors / actual)
            )
        )

    return metrics


# ============================================================
# 2. OVERALL TEST MODEL PERFORMANCE
# ============================================================

evaluation_records = []

for model_name in model_names:

    for scale, actual_column, predicted_column in [

        (
            "Log",
            "Actual_Log_Price",
            f"{model_name}_Predicted_Log"
        ),

        (
            "GBP",
            "Actual_Price_GBP",
            f"{model_name}_Predicted_GBP"
        )
    ]:

        metrics = calculate_prediction_metrics(
            evaluation_data[actual_column],
            evaluation_data[predicted_column],
            percentage_metrics=(scale == "GBP")
        )

        evaluation_records.append({
            "Model": model_name,
            "Scale": scale,
            **metrics
        })

predictive_evaluation = pd.DataFrame(
    evaluation_records
)

predictive_evaluation.to_csv(
    tables / "predictive_test_performance.csv",
    index=False
)


# ============================================================
# 3. BASELINE VS EXTENDED MODEL COMPARISON
# ============================================================

comparison_records = []

for scale in ["Log", "GBP"]:

    scale_results = predictive_evaluation.loc[
        predictive_evaluation["Scale"] == scale
    ].set_index("Model")

    metric_names = [
        "MAE",
        "RMSE",
        "R2",
        "Median_Absolute_Error"
    ]

    if scale == "GBP":
        metric_names.append("MAPE")

    for metric in metric_names:

        baseline_value = scale_results.loc[
            "Baseline", metric
        ]

        extended_value = scale_results.loc[
            "Extended", metric
        ]

        if metric == "R2":

            improvement = (
                extended_value - baseline_value
            )

            relative_improvement = np.nan

        else:

            improvement = (
                baseline_value - extended_value
            )

            relative_improvement = (
                improvement / baseline_value * 100
                if baseline_value != 0
                else np.nan
            )

        if np.isclose(
            improvement, 0,
            rtol=0,
            atol=1e-10
        ):

            better_model = "Tie"

        else:

            better_model = (
                "Extended"
                if improvement > 0
                else "Baseline"
            )

        comparison_records.append({

            "Scale": scale,

            "Metric": metric,

            "Baseline": baseline_value,

            "Extended": extended_value,

            "Improvement": improvement,

            "Relative_Error_Reduction_Pct":
                relative_improvement,

            "Better_Model": better_model
        })

predictive_comparison = pd.DataFrame(
    comparison_records
)

predictive_comparison.to_csv(
    tables / "incremental_predictive_performance.csv",
    index=False
)


# ============================================================
# 4. OBSERVATION-LEVEL PREDICTION ERRORS
# ============================================================

for model_name in model_names:

    evaluation_data[
        f"{model_name}_Error_Log"
    ] = (
        evaluation_data[
            f"{model_name}_Predicted_Log"
        ]
        - evaluation_data["Actual_Log_Price"]
    )

    evaluation_data[
        f"{model_name}_Error_GBP"
    ] = (
        evaluation_data[
            f"{model_name}_Predicted_GBP"
        ]
        - evaluation_data["Actual_Price_GBP"]
    )

    evaluation_data[
        f"{model_name}_Absolute_Error_GBP"
    ] = np.abs(
        evaluation_data[f"{model_name}_Error_GBP"]
    )

    evaluation_data[
        f"{model_name}_Squared_Error_GBP"
    ] = (
        evaluation_data[f"{model_name}_Error_GBP"] ** 2
    )

    evaluation_data[
        f"{model_name}_Absolute_Percentage_Error"
    ] = (
        100
        * evaluation_data[
            f"{model_name}_Absolute_Error_GBP"
        ]
        / evaluation_data["Actual_Price_GBP"]
    )

evaluation_data.to_csv(
    prediction_dir / "evaluated_test_predictions_2025.csv",
    index=False
)


# ============================================================
# 5. EXTREME PREDICTION ERROR ANALYSIS
# ============================================================

extreme_records = []
error_concentration_records = []

training_maximum_price = float(
    y_train_gbp.max()
)

for model_name in model_names:

    squared_error_column = (
        f"{model_name}_Squared_Error_GBP"
    )

    ranked = evaluation_data.sort_values(
        squared_error_column,
        ascending=False
    )

    total_squared_error = ranked[
        squared_error_column
    ].sum()

    top_errors = ranked.head(20).copy()

    top_errors.insert(
        0,
        "Evaluation_Model",
        model_name
    )

    top_errors["Error_Rank"] = np.arange(
        1, len(top_errors) + 1
    )

    top_errors["Squared_Error_Contribution_Pct"] = (
        100 * top_errors[squared_error_column]
        / total_squared_error
    )

    extreme_records.append(top_errors)

    error_concentration_records.append({

        "Model": model_name,

        "Largest_Absolute_Error_GBP":
            ranked.iloc[0][
                f"{model_name}_Absolute_Error_GBP"
            ],

        "Top_1_Squared_Error_Share_Pct":
            100 * ranked.head(1)[
                squared_error_column
            ].sum() / total_squared_error,

        "Top_5_Squared_Error_Share_Pct":
            100 * ranked.head(5)[
                squared_error_column
            ].sum() / total_squared_error,

        "Top_10_Squared_Error_Share_Pct":
            100 * ranked.head(10)[
                squared_error_column
            ].sum() / total_squared_error,

        "Predictions_Above_Training_Maximum":
            int(
                (
                    evaluation_data[
                        f"{model_name}_Predicted_GBP"
                    ] > training_maximum_price
                ).sum()
            )
    })

extreme_prediction_errors = pd.concat(
    extreme_records,
    ignore_index=True
)

error_concentration = pd.DataFrame(
    error_concentration_records
)

extreme_prediction_errors.to_csv(
    tables / "extreme_prediction_errors.csv",
    index=False
)

error_concentration.to_csv(
    tables / "prediction_error_concentration.csv",
    index=False
)


# ============================================================
# 6. SUBGROUP PERFORMANCE ANALYSIS
# ============================================================

subgroup_records = []

for group_variable in [

    "Property_Type",
    "EPC_Rating",
    "Sale_Month"

]:

    for category, group in evaluation_data.groupby(
        group_variable
    ):

        for model_name in model_names:

            metrics = calculate_prediction_metrics(

                group["Actual_Price_GBP"],

                group[
                    f"{model_name}_Predicted_GBP"
                ],

                percentage_metrics=True
            )

            subgroup_records.append({

                "Group_Variable": group_variable,

                "Category": category,

                "Model": model_name,

                **metrics,

                "Small_Sample_Flag":
                    len(group) < 30
            })

subgroup_performance = pd.DataFrame(
    subgroup_records
)

subgroup_performance.to_csv(
    tables / "predictive_subgroup_performance.csv",
    index=False
)


# ============================================================
# 7. TRAINING VS TESTING PERFORMANCE
# ============================================================

generalisation_records = []

for model_name in model_names:

    training_row = (
        predictive_training_results
        .set_index("Model")
        .loc[model_name]
    )

    for scale in ["Log", "GBP"]:

        testing_row = predictive_evaluation.loc[
            (predictive_evaluation["Model"] == model_name)
            &
            (predictive_evaluation["Scale"] == scale)
        ].iloc[0]

        for metric in ["MAE", "RMSE", "R2"]:

            training_value = training_row[
                f"Training_{metric}_{scale}"
            ]

            testing_value = testing_row[metric]

            generalisation_records.append({

                "Model": model_name,

                "Scale": scale,

                "Metric": metric,

                "Training": training_value,

                "Testing": testing_value,

                "Test_Minus_Train":
                    testing_value - training_value
            })

generalisation_summary = pd.DataFrame(
    generalisation_records
)

generalisation_summary.to_csv(
    tables / "training_testing_performance_comparison.csv",
    index=False
)


# ============================================================
# 8. H2 PREDICTIVE COMPONENT
# ============================================================

primary_comparison = predictive_comparison.loc[
    predictive_comparison["Metric"].isin(
        ["MAE", "RMSE", "R2"]
    )
]

log_comparison = primary_comparison.loc[
    primary_comparison["Scale"] == "Log"
]

gbp_comparison = primary_comparison.loc[
    primary_comparison["Scale"] == "GBP"
]

log_improved = (
    log_comparison["Better_Model"]
    .eq("Extended").all()
)

gbp_improved = (
    gbp_comparison["Better_Model"]
    .eq("Extended").all()
)

if log_improved and gbp_improved:

    predictive_h2_decision = (
        "Consistent predictive improvement"
    )

elif (
    primary_comparison["Better_Model"]
    .eq("Baseline").all()
):

    predictive_h2_decision = (
        "Predictive improvement not supported"
    )

else:

    predictive_h2_decision = (
        "Mixed predictive evidence"
    )

explanatory_supported = bool(
    explanatory_improvement
)

if (
    explanatory_supported
    and log_improved
    and gbp_improved
):

    overall_h2_decision = (
        "Supported across evaluated components"
    )

elif explanatory_supported:

    overall_h2_decision = (
        "Partially supported: explanatory improvement, "
        "but no consistent predictive improvement"
    )

else:

    overall_h2_decision = (
        "Not fully supported"
    )

final_hypothesis_results = pd.DataFrame([

    {
        "Hypothesis": "H1",
        "Component": "Adjusted EPC-price association",
        "Decision": h1_decision,
        "Evidence": (
            f"HC1 p={p_value_two_sided:.6e}; "
            "continuous EPC sensitivity results retained"
        )
    },

    {
        "Hypothesis": "H2",
        "Component": "Explanatory performance",
        "Decision": h2_explanatory_decision,
        "Evidence": (
            f"Incremental R2={delta_r_squared:.8f}"
        )
    },

    {
        "Hypothesis": "H2",
        "Component": "Predictive performance",
        "Decision": predictive_h2_decision,
        "Evidence": (
            "2025 holdout MAE, RMSE and R2 "
            "on log and GBP scales"
        )
    },

    {
        "Hypothesis": "H2",
        "Component": "Overall",
        "Decision": overall_h2_decision,
        "Evidence": (
            "Combined explanatory and predictive evidence"
        )
    }

])

final_hypothesis_results.to_csv(
    tables / "final_hypothesis_decisions.csv",
    index=False
)

# This is a descriptive decision rule based on the
# consistency of observed performance differences.
# It does not establish statistical significance of
# the out-of-sample performance differences.


# ============================================================
# 9. FIGURE EXPORT FUNCTION
# ============================================================

evaluation_figures = []

def save_evaluation_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        figures / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    evaluation_figures.append(filename)

    plt.close(fig)


# ============================================================
# FIGURE 34: ACTUAL VS PREDICTED LOG PRICES
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for ax, model_name in zip(axes, model_names):

    actual = evaluation_data["Actual_Log_Price"]

    predicted = evaluation_data[
        f"{model_name}_Predicted_Log"
    ]

    minimum = min(
        actual.min(), predicted.min()
    )

    maximum = max(
        actual.max(), predicted.max()
    )

    ax.scatter(
        actual,
        predicted,
        alpha=0.20,
        s=12,
        color="#326B98"
    )

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="#C0392B",
        linestyle="--",
        label="Perfect prediction"
    )

    ax.set_xlim(minimum, maximum)
    ax.set_ylim(minimum, maximum)

    ax.set_title(f"{model_name} Model")
    ax.set_xlabel("Actual Log Sale Price")
    ax.set_ylabel("Predicted Log Sale Price")
    ax.legend()

fig.suptitle(
    "Actual vs Predicted Log Sale Prices — 2025",
    fontsize=16,
    fontweight="bold"
)

save_evaluation_figure(
    fig,
    "34_actual_vs_predicted_log_prices.png"
)


# ============================================================
# FIGURE 35: ACTUAL VS PREDICTED GBP PRICES
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for ax, model_name in zip(axes, model_names):

    actual = evaluation_data["Actual_Price_GBP"]

    predicted = evaluation_data[
        f"{model_name}_Predicted_GBP"
    ]

    minimum = min(
        actual.min(), predicted.min()
    )

    maximum = max(
        actual.max(), predicted.max()
    )

    ax.scatter(
        actual,
        predicted,
        alpha=0.25,
        s=12,
        color="#198F85"
    )

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="#C0392B",
        linestyle="--",
        label="Perfect prediction"
    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlim(minimum, maximum)
    ax.set_ylim(minimum, maximum)

    ax.xaxis.set_major_formatter(gbp_formatter)
    ax.yaxis.set_major_formatter(gbp_formatter)

    ax.tick_params(axis="x", rotation=30)

    ax.set_title(f"{model_name} Model")
    ax.set_xlabel("Actual Price (GBP, Log Scale)")
    ax.set_ylabel("Predicted Price (GBP, Log Scale)")

    ax.legend()

fig.suptitle(
    "Actual vs Predicted Residential Sale Prices — 2025",
    fontsize=16,
    fontweight="bold"
)

save_evaluation_figure(
    fig,
    "35_actual_vs_predicted_gbp_prices.png"
)


# ============================================================
# FIGURE 36: TEST ERROR COMPARISON
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

for ax, scale in zip(axes, ["Log", "GBP"]):

    data = predictive_evaluation.loc[
        predictive_evaluation["Scale"] == scale
    ].set_index("Model")

    x = np.arange(2)
    width = 0.32

    for i, model_name in enumerate(model_names):

        bars = ax.bar(

            x + (i - 0.5) * width,

            [
                data.loc[model_name, "MAE"],
                data.loc[model_name, "RMSE"]
            ],

            width,

            label=model_name,

            color=[
                "#326B98",
                "#198F85"
            ][i]
        )

        ax.bar_label(
            bars,
            fmt="%.4f" if scale == "Log" else "%.0f",
            padding=4
        )

    ax.set_xticks(x, ["MAE", "RMSE"])

    ax.set_title(
        f"{scale}-Scale Prediction Errors"
    )

    ax.set_ylabel(
        "Error (GBP)"
        if scale == "GBP"
        else "Log-Price Error"
    )

    ax.set_ylim(
        0,
        data[["MAE", "RMSE"]]
        .to_numpy().max() * 1.20
    )

    if scale == "GBP":

        ax.yaxis.set_major_formatter(
            gbp_formatter
        )

    ax.legend()

fig.suptitle(
    "Independent Predictive Model Error Comparison",
    fontsize=16,
    fontweight="bold"
)

save_evaluation_figure(
    fig,
    "36_predictive_error_comparison.png"
)


# ============================================================
# FIGURE 37: OUT-OF-SAMPLE R-SQUARED
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 6)
)

for ax, scale in zip(axes, ["Log", "GBP"]):

    data = predictive_evaluation.loc[
        predictive_evaluation["Scale"] == scale
    ]

    bars = ax.bar(

        data["Model"],

        data["R2"],

        color=["#326B98", "#198F85"],

        width=0.50
    )

    ax.bar_label(
        bars,
        fmt="%.5f",
        padding=5
    )

    ax.axhline(
        0,
        color="#555555",
        linewidth=1
    )

    lower = min(0, data["R2"].min())

    ax.set_ylim(
        lower - 0.25 if lower < 0 else 0,
        1
    )

    ax.set_title(
        f"{scale}-Scale Test R-squared"
    )

    ax.set_ylabel("Out-of-Sample R-squared")

fig.suptitle(
    "Out-of-Sample Model Performance",
    fontsize=16,
    fontweight="bold"
)

save_evaluation_figure(
    fig,
    "37_out_of_sample_r_squared.png"
)


# ============================================================
# FIGURE 38: LOG-PRICE RESIDUAL DISTRIBUTIONS
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6))

all_residuals = np.concatenate([

    evaluation_data[
        "Baseline_Error_Log"
    ].to_numpy(),

    evaluation_data[
        "Extended_Error_Log"
    ].to_numpy()
])

bins = np.linspace(
    all_residuals.min(),
    all_residuals.max(),
    65
)

for model_name, color in zip(
    model_names,
    ["#326B98", "#198F85"]
):

    ax.hist(

        evaluation_data[
            f"{model_name}_Error_Log"
        ],

        bins=bins,
        density=True,
        alpha=0.45,
        color=color,
        label=model_name
    )

ax.axvline(
    0,
    color="#C0392B",
    linestyle="--"
)

ax.set_title(
    "Out-of-Sample Log-Price Prediction Errors"
)

ax.set_xlabel("Predicted Minus Actual Log Price")
ax.set_ylabel("Density")
ax.legend()

save_evaluation_figure(
    fig,
    "38_test_residual_distributions.png"
)


# ============================================================
# FIGURE 39: PROPERTY TYPE PREDICTION PERFORMANCE
# ============================================================

property_performance = subgroup_performance.loc[
    subgroup_performance["Group_Variable"]
    == "Property_Type"
]

property_mae = property_performance.pivot(
    index="Category",
    columns="Model",
    values="MAE"
).reindex(columns=model_names)

fig, ax = plt.subplots(figsize=(12, 7))

property_mae.plot(
    kind="bar",
    color=["#326B98", "#198F85"],
    ax=ax
)

ax.set_title(
    "GBP Prediction MAE Across Property Types"
)

ax.set_xlabel("Property Type")
ax.set_ylabel("Mean Absolute Error (GBP)")

ax.yaxis.set_major_formatter(gbp_formatter)
ax.tick_params(axis="x", rotation=15)

ax.legend(title="Model")

save_evaluation_figure(
    fig,
    "39_property_type_prediction_performance.png"
)


# ============================================================
# FIGURE 40: EPC RATING PREDICTION PERFORMANCE
# ============================================================

epc_performance = subgroup_performance.loc[
    subgroup_performance["Group_Variable"]
    == "EPC_Rating"
]

epc_mae = epc_performance.pivot(
    index="Category",
    columns="Model",
    values="MAE"
).reindex(
    index=list("ABCDEFG"),
    columns=model_names
)

fig, ax = plt.subplots(figsize=(12, 7))

epc_mae.plot(
    kind="bar",
    color=["#326B98", "#198F85"],
    ax=ax
)

ax.set_title(
    "GBP Prediction MAE Across EPC Ratings"
)

ax.set_xlabel("EPC Rating")
ax.set_ylabel("Mean Absolute Error (GBP)")

ax.yaxis.set_major_formatter(gbp_formatter)
ax.tick_params(axis="x", rotation=0)

ax.legend(title="Model")

save_evaluation_figure(
    fig,
    "40_epc_rating_prediction_performance.png"
)


# ============================================================
# FIGURE 41: EXTREME ERROR CONCENTRATION
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6))

for model_name, color in zip(
    model_names,
    ["#326B98", "#198F85"]
):

    squared_errors = np.sort(
        evaluation_data[
            f"{model_name}_Squared_Error_GBP"
        ].to_numpy()
    )[::-1]

    cumulative_share = (
        100 * np.cumsum(squared_errors)
        / squared_errors.sum()
    )

    ax.plot(

        np.arange(1, 101),

        cumulative_share[:100],

        color=color,

        linewidth=2.5,

        label=model_name
    )

ax.set_title(
    "Concentration of Squared Prediction Errors"
)

ax.set_xlabel(
    "Number of Largest-Error Observations"
)

ax.set_ylabel(
    "Cumulative Share of Total Squared Error (%)"
)

ax.set_ylim(0, 100)
ax.legend()

save_evaluation_figure(
    fig,
    "41_prediction_error_concentration.png"
)


# ============================================================
# 10. EXPORT FIGURE MANIFEST
# ============================================================

pd.DataFrame({

    "Figure_Number": range(
        34, 34 + len(evaluation_figures)
    ),

    "Filename": evaluation_figures

}).to_csv(
    tables / "predictive_evaluation_figure_manifest.csv",
    index=False
)


# ============================================================
# 11. FINAL VALIDATION
# ============================================================

assert len(predictive_evaluation) == 4

assert predictive_evaluation[
    "Observations"
].eq(len(test_df)).all()

assert len(evaluation_data) == len(test_df)

assert predictive_evaluation["MAE"].ge(0).all()

assert predictive_evaluation["RMSE"].ge(0).all()

assert predictive_evaluation["R2"].le(
    1 + 1e-10
).all()

assert (
    predictive_evaluation["RMSE"]
    >= predictive_evaluation["MAE"] - 1e-10
).all()

assert len(evaluation_figures) == 8

assert all(
    (figures / filename).exists()
    for filename in evaluation_figures
)

assert len(test_predictions) == len(evaluation_data)


# ============================================================
# 12. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("STEP 13: INDEPENDENT MODEL EVALUATION COMPLETED")
print("=" * 75)

print("\nOUT-OF-SAMPLE TEST PERFORMANCE")

print(
    predictive_evaluation.to_string(
        index=False,
        float_format=lambda v: f"{v:.6f}"
    )
)

print("\nBASELINE VS EXTENDED COMPARISON")

print(
    predictive_comparison.to_string(
        index=False,
        float_format=lambda v: f"{v:.6f}"
    )
)

print("\nPREDICTION ERROR CONCENTRATION")

print(
    error_concentration.round(4)
    .to_string(index=False)
)

print("\nLARGEST PREDICTION ERRORS")

print(
    extreme_prediction_errors.loc[
        extreme_prediction_errors["Error_Rank"] == 1,
        [
            "Evaluation_Model",
            "Row_Index",
            "Floor_Area_SQM",
            "Actual_Price_GBP",
            "Baseline_Predicted_GBP",
            "Extended_Predicted_GBP",
            "Squared_Error_Contribution_Pct"
        ]
    ].round(4).to_string(index=False)
)

print("\nFINAL HYPOTHESIS DECISIONS")

print(
    final_hypothesis_results.to_string(
        index=False
    )
)

print(f"\nTest observations: {len(test_df):,}")
print("Models evaluated: 2")
print("Test records removed: 0")
print("Predictions clipped: 0")
print("Models retrained using test data: No")

print(
    f"Evaluation figures generated: "
    f"{len(evaluation_figures)}"
)

print("\nAll evaluation validation checks passed.")
print("Predictive evaluation results exported.")
print("=" * 75)

# %% [markdown]
# # Step 14: Final Results and Research Export
#
# This final stage consolidates the statistical and predictive
# findings of the Manchester residential property study.
#
# Objectives:
# - Consolidate the principal research findings.
# - Export final explanatory and predictive model comparisons.
# - Summarise research hypothesis decisions.
# - Document methodological limitations.
# - Create a dissertation figure and table index.
# - Record software versions and dataset fingerprints.
# - Generate a final research results dashboard.
# - Perform an output completeness and reproducibility audit.
#
# No models are retrained and no observations are removed
# during this stage.

# %%

import sys
import json
import hashlib
import platform
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from importlib.metadata import version
from datetime import datetime, timezone

# ============================================================
# STEP 14: FINAL RESULTS AND EXPORT
# ============================================================

output_dir = Path("outputs")
tables = output_dir / "tables"
figures = output_dir / "figures"
models = output_dir / "models"
prediction_dir = output_dir / "predictive_data"
final_dir = output_dir / "final_results"

for folder in [
    tables, figures, models,
    prediction_dir, final_dir
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. FINAL RESEARCH STATISTICS
# ============================================================

final_epc_beta = float(
    extended_model.params["epc_score"]
)

final_epc_p = float(
    extended_model.pvalues["epc_score"]
)

final_epc_ci = (
    extended_model.conf_int()
    .loc["epc_score"]
)

final_premium = (
    100 * np.expm1(10 * final_epc_beta)
)

final_premium_lower = (
    100 * np.expm1(10 * final_epc_ci.iloc[0])
)

final_premium_upper = (
    100 * np.expm1(10 * final_epc_ci.iloc[1])
)

final_delta_r2 = (
    extended_model.rsquared
    - baseline_model.rsquared
)

final_robustness_min = float(
    robustness_results[
        "Premium_10_Points_Pct"
    ].min()
)

final_robustness_max = float(
    robustness_results[
        "Premium_10_Points_Pct"
    ].max()
)

final_test_metrics = predictive_evaluation.set_index(
    ["Model", "Scale"]
)

final_research_summary = pd.DataFrame([

    ("Original observations", len(df_original), "Count"),

    ("Final observations", len(df_features), "Count"),

    ("Removed observations",
     len(df_original) - len(df_features), "Count"),

    ("Data retention",
     len(df_features) / len(df_original) * 100, "Percent"),

    ("Mean sale price",
     df_features["sale_price_gbp"].mean(), "GBP"),

    ("Median sale price",
     df_features["sale_price_gbp"].median(), "GBP"),

    ("Mean EPC score",
     df_features["epc_score"].mean(), "Score"),

    ("EPC-price Pearson correlation",
     correlation_matrix.loc[
         "epc_score", "sale_price_gbp"
     ], "Pearson r"),

    ("EPC-log-price Pearson correlation",
     correlation_matrix.loc[
         "epc_score", "log_sale_price"
     ], "Pearson r"),

    ("Baseline explanatory R2",
     baseline_model.rsquared, "R2"),

    ("Extended explanatory R2",
     extended_model.rsquared, "R2"),

    ("Incremental explanatory R2",
     final_delta_r2, "R2"),

    ("EPC coefficient",
     final_epc_beta, "Coefficient"),

    ("EPC coefficient p-value",
     final_epc_p, "P-value"),

    ("10-point EPC price difference",
     final_premium, "Percent"),

    ("10-point difference lower 95% CI",
     final_premium_lower, "Percent"),

    ("10-point difference upper 95% CI",
     final_premium_upper, "Percent"),

    ("Minimum sensitivity estimate",
     final_robustness_min, "Percent"),

    ("Maximum sensitivity estimate",
     final_robustness_max, "Percent"),

    ("Positive significant sensitivity models",
     robustness_results["Positive_Significant"].sum(),
     "Count"),

    ("Continuous EPC specifications",
     len(robustness_results), "Count"),

    ("Training observations", len(train_df), "Count"),

    ("Testing observations", len(test_df), "Count")

], columns=["Metric", "Value", "Unit"])

final_research_summary.to_csv(
    final_dir / "final_research_summary.csv",
    index=False
)


# ============================================================
# 2. FINAL EXPLANATORY MODEL COMPARISON
# ============================================================

final_explanatory_models = pd.DataFrame([

    {
        "Model": "Baseline OLS",
        "Observations": int(baseline_model.nobs),
        "R2": baseline_model.rsquared,
        "Adjusted_R2": baseline_model.rsquared_adj,
        "AIC": baseline_model.aic,
        "BIC": baseline_model.bic,
        "Parameters": len(baseline_model.params),
        "Covariance": baseline_model.cov_type,
        "EPC_Representation": "Excluded"
    },

    {
        "Model": "Continuous EPC OLS",
        "Observations": int(extended_model.nobs),
        "R2": extended_model.rsquared,
        "Adjusted_R2": extended_model.rsquared_adj,
        "AIC": extended_model.aic,
        "BIC": extended_model.bic,
        "Parameters": len(extended_model.params),
        "Covariance": extended_model.cov_type,
        "EPC_Representation": "Continuous score"
    },

    {
        "Model": "Categorical EPC OLS",
        "Observations": int(categorical_model.nobs),
        "R2": categorical_model.rsquared,
        "Adjusted_R2": categorical_model.rsquared_adj,
        "AIC": categorical_model.aic,
        "BIC": categorical_model.bic,
        "Parameters": len(categorical_model.params),
        "Covariance": categorical_model.cov_type,
        "EPC_Representation": "A-G rating"
    }

])

final_explanatory_models.to_csv(
    final_dir / "final_explanatory_model_comparison.csv",
    index=False
)


# ============================================================
# 3. CONSOLIDATE FINAL ANALYTICAL TABLES
# ============================================================

final_exports = {

    "final_predictive_model_comparison.csv":
        predictive_evaluation,

    "final_incremental_predictive_performance.csv":
        predictive_comparison,

    "final_hypothesis_results.csv":
        final_hypothesis_results,

    "final_epc_coefficient.csv":
        epc_coefficient_summary,

    "final_epc_price_premiums.csv":
        epc_premium_summary,

    "final_robustness_results.csv":
        robustness_results,

    "final_categorical_epc_results.csv":
        categorical_epc_results,

    "final_diagnostic_results.csv":
        diagnostic_tests,

    "final_error_concentration.csv":
        error_concentration,

    "final_train_test_summary.csv":
        split_summary

}

for filename, dataframe in final_exports.items():

    dataframe.to_csv(
        final_dir / filename,
        index=False
    )


# ============================================================
# 4. RESEARCH LIMITATIONS REGISTER
# ============================================================

limitations = pd.DataFrame([

    (
        "Observational research design",
        "Regression estimates are conditional associations "
        "and do not establish causal effects.",
        "Avoid causal claims about EPC improvements."
    ),

    (
        "Geographical scope",
        "The study covers residential transactions in Manchester.",
        "Avoid generalising directly to the entire UK."
    ),

    (
        "Data linkage",
        "The analytical dataset does not contain original "
        "address-level linkage identifiers.",
        "Linkage accuracy cannot be independently "
        "verified from the final dataset alone."
    ),

    (
        "Missing habitable rooms",
        f"{df_features['habitable_rooms'].isna().sum():,} "
        "observations contain missing room information.",
        "Use documented imputation and sensitivity models."
    ),

    (
        "Identical observations",
        "Identical records may represent distinct transactions.",
        "Retain primary observations and report "
        "duplicate-exclusion sensitivity."
    ),

    (
        "Multicollinearity",
        "The missing-room indicator has severe collinearity "
        "with construction-age categories.",
        "Report alternative specifications excluding "
        "the problematic indicator."
    ),

    (
        "Covariance rank deficiency",
        "Sparse categorical groups affect the rank of "
        "the primary robust covariance matrix.",
        "Interpret global joint tests cautiously and "
        "report pooled-category sensitivity models."
    ),

    (
        "Heteroskedasticity",
        "The Breusch-Pagan tests reject constant variance.",
        "Use HC1 robust inference and report "
        "postcode-clustered sensitivity results."
    ),

    (
        "Residual non-normality",
        "The Jarque-Bera tests reject residual normality.",
        "Interpret conventional inference with appropriate caution."
    ),

    (
        "Rare EPC rating categories",
        "EPC A and G have relatively small sample sizes.",
        "Report sample sizes and confidence intervals."
    ),

    (
        "Non-monotonic EPC rating results",
        "Categorical EPC estimates do not demonstrate "
        "a consistently increasing price premium.",
        "Distinguish continuous and categorical EPC findings."
    ),

    (
        "Unseen predictive categories",
        "Previously unseen categories are assigned "
        "training-derived reference categories.",
        "Report the fallback assumptions and their limitations."
    ),

    (
        "Repeated properties",
        "Unique property identifiers are unavailable.",
        "Repeated-sale dependence cannot be fully assessed."
    ),

    (
        "Temporal holdout",
        "The 2025 observations were included in earlier "
        "descriptive and explanatory analyses.",
        "Describe 2025 as a model-fitting holdout, "
        "not a completely blind external dataset."
    ),

    (
        "Extreme GBP predictions",
        "A small number of unusually large predictions "
        "dominate squared prediction errors.",
        "Retain all primary test observations and "
        "report error concentration."
    ),

    (
        "Negative GBP R-squared",
        "GBP-scale predictions perform worse than the "
        "test-sample mean under squared-error loss.",
        "Report both log-scale and GBP-scale performance."
    ),

    (
        "Retransformation bias",
        "Global Duan smearing may not fully correct "
        "conditional retransformation bias under heteroskedasticity.",
        "Report the correction and its assumptions."
    ),

    (
        "Predictive hypothesis evaluation",
        "Performance differences are evaluated descriptively.",
        "Do not claim statistically significant "
        "out-of-sample improvements."
    )

], columns=[
    "Limitation",
    "Evidence",
    "Reporting_Requirement"
])

limitations.to_csv(
    final_dir / "research_limitations_register.csv",
    index=False
)


# ============================================================
# FIGURE 42: FINAL RESEARCH RESULTS DASHBOARD
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 11)
)

model_colors = ["#326B98", "#198F85"]

# Panel A: EPC price association

axes[0, 0].errorbar(
    final_premium,
    0,
    xerr=[
        [final_premium - final_premium_lower],
        [final_premium_upper - final_premium]
    ],
    fmt="o",
    markersize=10,
    capsize=7,
    color="#326B98",
    linewidth=2
)

axes[0, 0].axvline(
    0,
    color="#C0392B",
    linestyle="--"
)

axes[0, 0].set_yticks(
    [0],
    ["10 EPC points"]
)

axes[0, 0].set_xlim(
    min(-0.2, final_premium_lower - 0.3),
    final_premium_upper + 0.4
)

axes[0, 0].set_ylim(-0.5, 0.5)

axes[0, 0].set_title(
    "A. Adjusted EPC Price Association"
)

axes[0, 0].set_xlabel(
    "Estimated Price Difference (%)"
)

axes[0, 0].annotate(
    f"{final_premium:.3f}%",
    xy=(final_premium, 0),
    xytext=(0, 25),
    textcoords="offset points",
    ha="center"
)

# Panel B: Explanatory model performance

bars = axes[0, 1].bar(
    ["Baseline", "EPC Extended"],
    [
        baseline_model.rsquared,
        extended_model.rsquared
    ],
    color=model_colors,
    width=0.5
)

axes[0, 1].bar_label(
    bars,
    fmt="%.5f",
    padding=5
)

axes[0, 1].set_ylim(0, 1)

axes[0, 1].set_title(
    "B. Explanatory Model Performance"
)

axes[0, 1].set_ylabel("In-Sample R-squared")

# Panel C: Out-of-sample log-price performance

bars = axes[1, 0].bar(
    ["Baseline", "EPC Extended"],
    [
        final_test_metrics.loc[
            ("Baseline", "Log"), "R2"
        ],
        final_test_metrics.loc[
            ("Extended", "Log"), "R2"
        ]
    ],
    color=model_colors,
    width=0.5
)

axes[1, 0].bar_label(
    bars,
    fmt="%.5f",
    padding=5
)

axes[1, 0].set_ylim(0, 1)

axes[1, 0].set_title(
    "C. 2025 Log-Price Prediction"
)

axes[1, 0].set_ylabel("Test R-squared")

# Panel D: GBP predictive performance

gbp_r2_values = [

    final_test_metrics.loc[
        ("Baseline", "GBP"), "R2"
    ],

    final_test_metrics.loc[
        ("Extended", "GBP"), "R2"
    ]
]

bars = axes[1, 1].bar(
    ["Baseline", "EPC Extended"],
    gbp_r2_values,
    color=model_colors,
    width=0.5
)

axes[1, 1].bar_label(
    bars,
    fmt="%.5f",
    padding=5
)

axes[1, 1].axhline(
    0,
    color="#555555",
    linewidth=1
)

axes[1, 1].set_ylim(
    min(0, min(gbp_r2_values)) - 0.35,
    max(0, max(gbp_r2_values)) + 0.35
)

axes[1, 1].set_title(
    "D. 2025 GBP-Scale Prediction"
)

axes[1, 1].set_ylabel("Test R-squared")

fig.suptitle(
    "Energy Efficiency and Residential Sale Prices: "
    "Final Research Results",
    fontsize=18,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

fig.savefig(
    figures / "42_final_research_dashboard.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# 5. DISSERTATION FIGURE INDEX
# ============================================================

figure_sections = [

    (1, 2, "Data cleaning and preprocessing"),

    (3, 17, "Descriptive and exploratory analysis"),

    (18, 20, "Pearson correlation analysis"),

    (21, 22, "Hedonic regression results"),

    (23, 24, "Hypothesis testing"),

    (25, 27, "Regression diagnostics"),

    (28, 29, "Robustness and sensitivity analysis"),

    (30, 31, "Chronological predictive data preparation"),

    (32, 33, "Predictive model training"),

    (34, 41, "Independent predictive model evaluation"),

    (42, 42, "Summary of principal research findings")

]

figure_records = []

for filepath in sorted(figures.glob("*.png")):

    match = re.match(
        r"^(\d+)_",
        filepath.name
    )

    if match is None:
        continue

    figure_number = int(match.group(1))

    section = next(

        (
            label for first, last, label in figure_sections
            if first <= figure_number <= last
        ),

        "Additional figure"
    )

    if figure_number == 42:

        suggested_location = "Chapter 5 or Chapter 4"

    elif figure_number <= 2:

        suggested_location = "Chapter 3 or Appendix"

    elif figure_number in [25, 26, 27, 32, 33, 38, 41]:

        suggested_location = "Chapter 4 or Appendix"

    else:

        suggested_location = "Chapter 4"

    figure_records.append({

        "Figure_Number": figure_number,

        "Filename": filepath.name,

        "Suggested_Caption": (
            filepath.stem.split("_", 1)[1]
            .replace("_", " ")
            .capitalize()
        ),

        "Analysis_Section": section,

        "Suggested_Location": suggested_location,

        "Relative_Path": filepath.as_posix()

    })

dissertation_figure_index = pd.DataFrame(
    figure_records
).sort_values("Figure_Number")

dissertation_figure_index.to_csv(
    final_dir / "dissertation_figure_index.csv",
    index=False
)


# ============================================================
# 6. DISSERTATION TABLE INDEX
# ============================================================

key_table_mapping = {

    "final_cleaning_summary.csv":
        "Data preparation and sample selection",

    "descriptive_numerical_statistics.csv":
        "Descriptive statistics",

    "epc_rating_price_summary.csv":
        "EPC rating and sale price distribution",

    "property_type_summary.csv":
        "Property type characteristics",

    "annual_market_summary.csv":
        "Annual residential market trends",

    "pearson_correlation_matrix.csv":
        "Correlation analysis",

    "epc_price_correlation_summary.csv":
        "Unadjusted EPC-price relationships",

    "baseline_ols_model_performance.csv":
        "Baseline hedonic model",

    "extended_ols_model_performance.csv":
        "Extended hedonic model",

    "epc_coefficient_summary.csv":
        "Adjusted EPC coefficient",

    "epc_price_premium_estimates.csv":
        "Estimated EPC price differences",

    "baseline_vs_extended_comparison.csv":
        "Incremental explanatory performance",

    "robust_wald_test_results.csv":
        "Statistical hypothesis testing",

    "main_predictor_vif_results.csv":
        "Multicollinearity assessment",

    "regression_diagnostic_tests.csv":
        "Regression diagnostics",

    "regression_covariance_rank.csv":
        "Covariance rank assessment",

    "robustness_model_comparison.csv":
        "Robustness and sensitivity analysis",

    "categorical_epc_robustness.csv":
        "Categorical EPC estimates",

    "train_test_split_summary.csv":
        "Chronological train/test split",

    "predictive_test_performance.csv":
        "Independent model evaluation",

    "incremental_predictive_performance.csv":
        "Incremental predictive performance",

    "prediction_error_concentration.csv":
        "Extreme prediction error analysis",

    "final_hypothesis_decisions.csv":
        "Final research hypothesis decisions"

}

table_index_records = []

for filepath in sorted(tables.glob("*.csv")):

    is_key_table = filepath.name in key_table_mapping

    table_index_records.append({

        "Filename": filepath.name,

        "Suggested_Section": key_table_mapping.get(
            filepath.name,
            "Supporting analytical evidence"
        ),

        "Suggested_Location": (
            "Chapter 4"
            if is_key_table
            else "Appendix"
        ),

        "Priority": (
            "Main results candidate"
            if is_key_table
            else "Supporting"
        ),

        "Relative_Path": filepath.as_posix()

    })

dissertation_table_index = pd.DataFrame(
    table_index_records
)

dissertation_table_index.to_csv(
    final_dir / "dissertation_table_index.csv",
    index=False
)


# ============================================================
# 7. SOFTWARE ENVIRONMENT AND REPRODUCIBILITY
# ============================================================

package_names = [

    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
    "scipy",
    "statsmodels",
    "scikit-learn",
    "joblib",
    "patsy"

]

package_versions = {

    package: version(package)

    for package in package_names
}

environment_information = {

    "Python_Version": sys.version,

    "Operating_System": platform.system(),

    "Platform": platform.platform(),

    "Architecture": platform.machine(),

    "Execution_Timestamp_UTC":
        datetime.now(timezone.utc).isoformat(),

    "Packages": package_versions,

    "Study_Period": "2021-2025",

    "Training_Period": "2021-2024",

    "Testing_Period": "2025",

    "Random_Train_Test_Split": False,

    "Predictive_Model": "Linear Regression",

    "Primary_Robust_Covariance": "HC1"

}

with open(
    final_dir / "research_environment.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        environment_information,
        file,
        indent=4
    )

(final_dir / "requirements.txt").write_text(

    "\n".join(
        f"{package}=={package_version}"

        for package, package_version
        in package_versions.items()
    ) + "\n",

    encoding="utf-8"
)


# ============================================================
# 8. DATASET AND SOURCE CODE FINGERPRINTS
# ============================================================

def calculate_sha256(filepath):

    hasher = hashlib.sha256()

    with open(filepath, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            hasher.update(chunk)

    return hasher.hexdigest()


fingerprint_candidates = [

    Path(
        "Manchester_Final_Research_Dataset_2021_2025.csv"
    ),

    output_dir / "cleaned_dataset.csv",

    output_dir / "feature_engineered_dataset.csv",

    prediction_dir / "training_dataset.csv",

    prediction_dir / "testing_dataset.csv",

    Path("code_file.py")

]

fingerprint_records = []

for filepath in fingerprint_candidates:

    exists = filepath.is_file()

    fingerprint_records.append({

        "Filename": filepath.as_posix(),

        "Exists": exists,

        "Size_Bytes": (
            filepath.stat().st_size
            if exists else None
        ),

        "SHA256": (
            calculate_sha256(filepath)
            if exists else None
        )

    })

fingerprint_summary = pd.DataFrame(
    fingerprint_records
)

fingerprint_summary.to_csv(
    final_dir / "research_file_fingerprints.csv",
    index=False
)


# ============================================================
# 9. FINAL PROJECT COMPLETION AUDIT
# ============================================================

figure_numbers = (
    dissertation_figure_index["Figure_Number"]
    .tolist()
)

audit_checks = [

    (
        "Dataset row accounting",
        len(df_original) - len(df_features) == 2
    ),

    (
        "Explanatory sample consistency",
        baseline_model.nobs
        == extended_model.nobs
        == len(df_features)
    ),

    (
        "Explanatory design matrices full rank",
        baseline_model.model.rank
        == len(baseline_model.params)
        and extended_model.model.rank
        == len(extended_model.params)
    ),

    (
        "Continuous sensitivity models available",
        len(robustness_results) == 11
    ),

    (
        "Categorical EPC results available",
        len(categorical_epc_results) == 7
    ),

    (
        "Train/test row accounting",
        len(train_df) + len(test_df)
        == len(df_features)
    ),

    (
        "Chronological ordering",
        train_df["sale_year"].max()
        < test_df["sale_year"].min()
    ),

    (
        "No overlapping train/test row indices",
        train_df.index.intersection(
            test_df.index
        ).empty
    ),

    (
        "Extended model differs only by EPC score",
        X_train_extended.drop(
            columns="epc_score"
        ).equals(X_train_baseline)
        and X_test_extended.drop(
            columns="epc_score"
        ).equals(X_test_baseline)
    ),

    (
        "Prediction coverage",
        len(test_predictions)
        == len(evaluation_data)
        == len(test_df)
    ),

    (
        "Two models evaluated on both scales",
        len(predictive_evaluation) == 4
    ),

    (
        "Predictive evaluation complete",
        predictive_evaluation["Observations"]
        .eq(len(test_df)).all()
    ),

    (
        "Final hypothesis decisions available",
        len(final_hypothesis_results) == 4
    ),

    (
        "All 42 numbered figures available",
        sorted(figure_numbers)
        == list(range(1, 43))
    ),

    (
        "Key dissertation tables available",
        all(
            (tables / filename).is_file()
            for filename in key_table_mapping
        )
    ),

    (
        "Baseline predictive model saved",
        (
            models / "predictive_baseline_model.joblib"
        ).is_file()
    ),

    (
        "Extended predictive model saved",
        (
            models / "predictive_extended_model.joblib"
        ).is_file()
    ),

    (
        "Predictive preprocessing saved",
        (
            models / "predictive_preprocessing.json"
        ).is_file()
    ),

    (
        "Software environment recorded",
        (
            final_dir / "research_environment.json"
        ).is_file()
    )

]

final_audit = pd.DataFrame(

    [
        {
            "Check": check,
            "Status": "PASS" if passed else "FAIL"
        }

        for check, passed in audit_checks
    ]

)

final_audit.to_csv(
    final_dir / "final_project_audit.csv",
    index=False
)


# ============================================================
# 10. FINAL OUTPUT INVENTORY
# ============================================================

inventory_path = (
    final_dir / "output_file_inventory.csv"
)

inventory_records = []

for filepath in sorted(
    output_dir.rglob("*")
):

    if (
        not filepath.is_file()
        or filepath == inventory_path
    ):
        continue

    inventory_records.append({

        "Filename": filepath.name,

        "Directory": filepath.parent.as_posix(),

        "File_Type": filepath.suffix.lower(),

        "Size_KB":
            round(filepath.stat().st_size / 1024, 2),

        "Relative_Path": filepath.as_posix()

    })

output_inventory = pd.DataFrame(
    inventory_records
)

output_inventory.to_csv(
    inventory_path,
    index=False
)


# ============================================================
# 11. FINAL VALIDATION
# ============================================================

failed_checks = final_audit.loc[
    final_audit["Status"] == "FAIL",
    "Check"
].tolist()

assert not failed_checks, (
    "Final audit requires review: "
    + "; ".join(failed_checks)
)


# ============================================================
# 12. FINAL RESEARCH OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("STEP 14: FINAL RESULTS AND EXPORT COMPLETED")
print("=" * 75)

print("\nFINAL DATASET")

print(f"Original observations: {len(df_original):,}")
print(f"Final observations: {len(df_features):,}")
print(f"Training observations: {len(train_df):,}")
print(f"Testing observations: {len(test_df):,}")

print("\nFINAL EXPLANATORY RESULTS")

print(f"Baseline R-squared: {baseline_model.rsquared:.6f}")
print(f"Extended R-squared: {extended_model.rsquared:.6f}")
print(f"Incremental R-squared: {final_delta_r2:.8f}")
print(f"EPC coefficient: {final_epc_beta:.8f}")
print(f"EPC p-value: {final_epc_p:.6e}")

print(
    f"10-point EPC price difference: "
    f"{final_premium:.6f}%"
)

print(
    f"95% confidence interval: "
    f"[{final_premium_lower:.6f}%, "
    f"{final_premium_upper:.6f}%]"
)

print("\nROBUSTNESS RESULTS")

print(
    "Positive and significant specifications:",
    robustness_results["Positive_Significant"].sum(),
    "/",
    len(robustness_results)
)

print(
    f"Sensitivity estimate range: "
    f"{final_robustness_min:.4f}% to "
    f"{final_robustness_max:.4f}%"
)

print("\nFINAL PREDICTIVE RESULTS")

print(
    predictive_evaluation[
        [
            "Model", "Scale",
            "Observations", "MAE", "RMSE", "R2"
        ]
    ].to_string(
        index=False,
        float_format=lambda v: f"{v:.6f}"
    )
)

print("\nFINAL HYPOTHESIS DECISIONS")

print(
    final_hypothesis_results[
        ["Hypothesis", "Component", "Decision"]
    ].to_string(index=False)
)

print("\nFINAL PROJECT AUDIT")

print(
    final_audit.to_string(index=False)
)

print("\nEXPORT SUMMARY")

print(
    f"Numbered figures: "
    f"{len(dissertation_figure_index)}"
)

print(
    f"Analytical tables indexed: "
    f"{len(dissertation_table_index)}"
)

print(
    f"Research limitations documented: "
    f"{len(limitations)}"
)

print(
    f"Audit checks passed: "
    f"{final_audit['Status'].eq('PASS').sum()}"
    f"/{len(final_audit)}"
)

print(
    f"Output files including inventory: "
    f"{len(output_inventory) + 1}"
)

print("\nModels retrained: 0")
print("Observations removed: 0")
print("Existing analytical results changed: No")

print("\nFinal results directory:", final_dir)

print("\nALL 14 ANALYTICAL STEPS COMPLETED")
print("FINAL RESEARCH ANALYSIS EXPORTED SUCCESSFULLY")
print("=" * 75)