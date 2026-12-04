"""
02_clean_hr_data.py
-------------------
Cleans hr_raw.csv  ->  hr_clean.csv / hr_clean.xlsx
Also writes cleaning_log.json (counts for every step) and validation_summary.txt.

Run order:   python 01_generate_raw_data.py   then   python 02_clean_hr_data.py

Design principles
  * Never silently drop information: every change is counted in LOG.
  * Fix only what can be fixed with certainty (formats, case, spaces).
  * Where a value is impossible, set it to missing, then decide whether imputing is defensible.
  * Imputed / corrected values are flagged in extra columns so analysts can exclude them later.
"""
import json
import re
import numpy as np
import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2025-12-31")   # fixed "today" so results are reproducible
LOG = {}                                     # step -> counts, written to cleaning_log.json


def log(key, value):
    LOG[key] = value
    print(f"  - {key}: {value}")


# =============================================================================
# STEP 0. LOAD (everything as text, so pandas does not guess types for us)
# =============================================================================
print("STEP 0: load")
raw = pd.read_csv("hr_raw.csv", dtype=str, keep_default_na=False)
log("rows_raw", len(raw))
log("columns_raw", raw.shape[1])
df = raw.copy()

# =============================================================================
# STEP 1. STANDARDISE TEXT + CONVERT "FAKE MISSING" TOKENS TO REAL MISSING
# =============================================================================
print("STEP 1: trim whitespace and normalise missing tokens")
MISSING_TOKENS = {"", "n/a", "na", "null", "none", "-", "nan", "?"}
for c in df.columns:
    df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True)       # trim + collapse spaces
    df[c] = df[c].where(~df[c].str.lower().isin(MISSING_TOKENS), np.nan)  # tokens -> NaN
raw_missing = df.isna().sum()                      # "before" picture (real + token-missing)
log("missing_cells_after_token_normalisation", int(raw_missing.sum()))

# =============================================================================
# STEP 2. KEYS + DUPLICATES
# =============================================================================
print("STEP 2: standardise Employee_ID and remove duplicates")
df["Employee_ID"] = df["Employee_ID"].str.upper()
exact_dups = int(raw.duplicated().sum())            # identical in the ORIGINAL file
log("exact_duplicate_rows_in_raw_file", exact_dups)

# After standardising IDs, rows like "emp0130 " and "EMP0130" are the same person.
df["_filled"] = df.notna().sum(axis=1)               # completeness score
df = df.sort_values(["Employee_ID", "_filled"], ascending=[True, False])
dup_ids = int(df.duplicated("Employee_ID").sum())
df = df.drop_duplicates("Employee_ID", keep="first").drop(columns="_filled")  # keep most complete row
log("duplicate_employee_rows_removed_total", dup_ids)
log("near_duplicates_found_only_after_standardising", dup_ids - exact_dups)
log("rows_after_dedup", len(df))

# =============================================================================
# STEP 3. CATEGORICAL STANDARDISATION
# =============================================================================
print("STEP 3: standardise categorical labels")
df["Full_Name"] = df["Full_Name"].str.title()

dept_map = {"hr": "Human Resources", "human resources": "Human Resources",
            "engineering": "Engineering", "eng.": "Engineering", "sales": "Sales",
            "marketing": "Marketing", "mktg": "Marketing", "finance": "Finance",
            "operations": "Operations", "ops": "Operations"}
before = df["Department"].nunique()
df["Department"] = df["Department"].str.lower().map(dept_map)
log("department_distinct_labels", f"{before} -> {df['Department'].nunique()}")
assert df["Department"].notna().all(), "unmapped department label"

gender_map = {"male": "Male", "m": "Male", "female": "Female", "f": "Female", "other": "Other"}
before = df["Gender"].nunique()
df["Gender"] = df["Gender"].str.lower().map(gender_map)
log("gender_distinct_labels", f"{before} -> {df['Gender'].nunique()}")

before = df["Employment_Status"].nunique()
df["Employment_Status"] = df["Employment_Status"].str.title()
log("status_distinct_labels", f"{before} -> {df['Employment_Status'].nunique()}")

# =============================================================================
# STEP 4. E-MAIL VALIDATION
# =============================================================================
print("STEP 4: validate e-mail")
df["Email"] = df["Email"].str.lower()
valid_email = df["Email"].str.match(r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$", na=False)
bad_email = df["Email"].notna() & ~valid_email
log("invalid_emails_set_to_missing", int(bad_email.sum()))
df.loc[bad_email, "Email"] = np.nan

# =============================================================================
# STEP 5. DATE PARSING (mixed formats, day-first because data is Indian)
# =============================================================================
print("STEP 5: parse dates")
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%B %d, %Y"]


def parse_date(s):
    if pd.isna(s):
        return pd.NaT
    for f in DATE_FORMATS:
        try:
            return pd.to_datetime(s, format=f)
        except ValueError:
            continue
    return pd.NaT


for c in ["Birth_Date", "Hire_Date", "Termination_Date"]:
    present = df[c].notna().sum()
    df[c] = df[c].map(parse_date).astype("datetime64[ns]")
    log(f"{c}_unparseable", int(present - df[c].notna().sum()))

# =============================================================================
# STEP 6. NUMERIC PARSING + RANGE (BUSINESS-RULE) CHECKS
# =============================================================================
print("STEP 6: parse numbers and apply validity rules")
# 6a Salary: strip currency symbols/commas ("₹ 541,413", "INR 700000")
df["Annual_Salary_INR"] = pd.to_numeric(
    df["Annual_Salary_INR"].str.replace(r"[^\d.\-]", "", regex=True), errors="coerce")
SAL_MIN, SAL_MAX = 100_000, 5_000_000                   # plausible annual INR for this company
bad = df["Annual_Salary_INR"].notna() & ~df["Annual_Salary_INR"].between(SAL_MIN, SAL_MAX)
log("salary_out_of_range_set_to_missing", int(bad.sum()))
df.loc[bad, "Annual_Salary_INR"] = np.nan

# 6b Performance rating: allow text / fraction forms, enforce 1-5 integer scale
def parse_rating(v):
    if pd.isna(v):
        return np.nan
    t = str(v).strip().lower()
    words = {"excellent": 5, "good": 4, "average": 3, "poor": 2}
    if t in words:
        return words[t]
    m = re.match(r"^(\d+(\.\d+)?)\s*/\s*5$", t)          # "3.5/5"
    if m:
        return float(m.group(1))
    try:
        return float(t)
    except ValueError:
        return np.nan


rating_text_before = df["Performance_Rating"].notna().sum()
df["Performance_Rating"] = df["Performance_Rating"].map(parse_rating)
log("rating_non_numeric_unparseable", int(rating_text_before - df["Performance_Rating"].notna().sum()))
bad = df["Performance_Rating"].notna() & ~df["Performance_Rating"].between(1, 5)
log("rating_out_of_1_to_5_set_to_missing", int(bad.sum()))
df.loc[bad, "Performance_Rating"] = np.nan
frac = df["Performance_Rating"].notna() & (df["Performance_Rating"] % 1 != 0)
log("rating_fractional_rounded_to_integer", int(frac.sum()))
df["Performance_Rating"] = np.floor(df["Performance_Rating"] + 0.5)   # round half up (3.5 -> 4)

# 6c Attendance % (0-100) and Training hours (0-200)
df["Attendance_Pct"] = pd.to_numeric(df["Attendance_Pct"], errors="coerce")
bad = df["Attendance_Pct"].notna() & ~df["Attendance_Pct"].between(0, 100)
log("attendance_out_of_0_to_100_set_to_missing", int(bad.sum()))
df.loc[bad, "Attendance_Pct"] = np.nan

df["Training_Hours"] = pd.to_numeric(df["Training_Hours"], errors="coerce")
bad = df["Training_Hours"].notna() & ~df["Training_Hours"].between(0, 200)
log("training_hours_out_of_0_to_200_set_to_missing", int(bad.sum()))
df.loc[bad, "Training_Hours"] = np.nan

# =============================================================================
# STEP 7. CROSS-FIELD LOGICAL CONSISTENCY
# =============================================================================
print("STEP 7: cross-field consistency checks")
df["DQ_Notes"] = ""


def note(mask, text):
    df.loc[mask, "DQ_Notes"] = df.loc[mask, "DQ_Notes"].where(df.loc[mask, "DQ_Notes"] == "", df.loc[mask, "DQ_Notes"] + "; ") + text


# 7a termination date earlier than hire date -> impossible; keep the hire date, blank the termination date
m = df["Termination_Date"].notna() & (df["Termination_Date"] < df["Hire_Date"])
log("termination_before_hire_fixed", int(m.sum()))
note(m, "termination_date_before_hire_removed")
df.loc[m, "Termination_Date"] = pd.NaT

# 7b still-employed status but a termination date -> treat HR status as system of record
m = df["Employment_Status"].isin(["Active", "On Leave"]) & df["Termination_Date"].notna()
log("active_with_termination_date_fixed", int(m.sum()))
note(m, "active_status_termination_date_removed")
df.loc[m, "Termination_Date"] = pd.NaT

# 7c left company but no termination date -> flag only (cannot invent a date)
m = df["Employment_Status"].isin(["Resigned", "Terminated"]) & df["Termination_Date"].isna()
log("left_company_without_termination_date_flagged", int(m.sum()))
note(m, "left_company_missing_termination_date")

# 7d age at hire must be >= 18; hire date must not be after snapshot
age_at_hire = (df["Hire_Date"] - df["Birth_Date"]).dt.days / 365.25
m = age_at_hire < 18
log("under_18_at_hire_flagged", int(m.sum()))
note(m, "age_at_hire_under_18")
log("hire_date_in_future", int((df["Hire_Date"] > SNAPSHOT_DATE).sum()))

# =============================================================================
# STEP 8. MISSING-VALUE TREATMENT (documented per column)
# =============================================================================
print("STEP 8: handle missing values")
n_missing_before_impute = df.isna().sum()

# Salary: median of same Job_Title (fallback: Department). Flag imputed rows.
df["Salary_Imputed"] = df["Annual_Salary_INR"].isna()
med_title = df.groupby("Job_Title")["Annual_Salary_INR"].transform("median")
med_dept = df.groupby("Department")["Annual_Salary_INR"].transform("median")
df["Annual_Salary_INR"] = df["Annual_Salary_INR"].fillna(med_title).fillna(med_dept).round(0)
log("salary_imputed_with_job_title_median", int(df["Salary_Imputed"].sum()))

# Attendance & training hours: department median. Flag imputed rows.
df["Attendance_Imputed"] = df["Attendance_Pct"].isna()
df["Attendance_Pct"] = df["Attendance_Pct"].fillna(
    df.groupby("Department")["Attendance_Pct"].transform("median")).round(1)
log("attendance_imputed_with_department_median", int(df["Attendance_Imputed"].sum()))

df["Training_Imputed"] = df["Training_Hours"].isna()
df["Training_Hours"] = df["Training_Hours"].fillna(
    df.groupby("Department")["Training_Hours"].transform("median")).round(0)
log("training_hours_imputed_with_department_median", int(df["Training_Imputed"].sum()))

# Categorical placeholders (so groupby does not silently drop people)
log("gender_filled_not_specified", int(df["Gender"].isna().sum()))
df["Gender"] = df["Gender"].fillna("Not Specified")
log("location_filled_unknown", int(df["Location"].isna().sum()))
df["Location"] = df["Location"].fillna("Unknown")

# Deliberately NOT imputed: performance rating (a judgement about a person - inventing it
# would bias any later analysis), e-mail, birth date. They stay missing.
log("rating_left_missing_not_imputed", int(df["Performance_Rating"].isna().sum()))
log("email_left_missing_not_imputed", int(df["Email"].isna().sum()))
log("birth_date_left_missing_not_imputed", int(df["Birth_Date"].isna().sum()))

# =============================================================================
# STEP 9. TYPES + DERIVED COLUMNS
# =============================================================================
print("STEP 9: set data types and derive helper columns")
end = df["Termination_Date"].fillna(SNAPSHOT_DATE)
df["Tenure_Years"] = ((end - df["Hire_Date"]).dt.days / 365.25).round(2)
df["Age"] = ((SNAPSHOT_DATE - df["Birth_Date"]).dt.days / 365.25).round(0)
df["Annual_Salary_INR"] = df["Annual_Salary_INR"].astype("int64")
df["Training_Hours"] = df["Training_Hours"].astype("int64")
df["Performance_Rating"] = df["Performance_Rating"].astype("Int64")   # integer that allows missing
df["Age"] = df["Age"].astype("Int64")
for c in ["Department", "Gender", "Employment_Status", "Location", "Job_Title"]:
    df[c] = df[c].astype("category")
df = df.sort_values("Employee_ID").reset_index(drop=True)

# =============================================================================
# STEP 10. VALIDATION
# =============================================================================
print("STEP 10: validate the cleaned dataset")
checks = {
    "Employee_ID is unique": df["Employee_ID"].is_unique,
    "No missing Employee_ID / Department / Hire_Date / Status": df[["Employee_ID", "Department", "Hire_Date", "Employment_Status"]].notna().all().all(),
    "Salary within business range": df["Annual_Salary_INR"].between(SAL_MIN, SAL_MAX).all(),
    "Rating in 1-5 (or missing)": df["Performance_Rating"].dropna().between(1, 5).all(),
    "Attendance in 0-100": df["Attendance_Pct"].between(0, 100).all(),
    "Training hours in 0-200": df["Training_Hours"].between(0, 200).all(),
    "Termination >= Hire everywhere": (df["Termination_Date"].dropna() >= df.loc[df["Termination_Date"].notna(), "Hire_Date"]).all(),
    "Active/On Leave have no termination date": df.loc[df["Employment_Status"].isin(["Active", "On Leave"]), "Termination_Date"].isna().all(),
    "Only 6 canonical departments": df["Department"].nunique() == 6,
    "Only 4 canonical statuses": df["Employment_Status"].nunique() == 4,
    "No whitespace padding in text columns": all((df[c].dropna().astype(str) == df[c].dropna().astype(str).str.strip()).all() for c in ["Full_Name", "Employee_ID", "Job_Title"]),
}
for k, v in checks.items():
    print(f"  [{'PASS' if v else 'FAIL'}] {k}")
LOG["validation_checks"] = {k: bool(v) for k, v in checks.items()}
assert all(checks.values()), "validation failed"

num_summary = df[["Annual_Salary_INR", "Performance_Rating", "Attendance_Pct", "Training_Hours",
                  "Tenure_Years", "Age"]].astype(float).describe().round(2)
dept_summary = df.groupby("Department", observed=True).agg(
    Headcount=("Employee_ID", "count"),
    Avg_Salary=("Annual_Salary_INR", "mean"),
    Avg_Rating=("Performance_Rating", "mean"),
    Avg_Attendance=("Attendance_Pct", "mean")).round(1)
status_summary = df["Employment_Status"].value_counts()

# =============================================================================
# STEP 11. EXPORT
# =============================================================================
print("STEP 11: export")
df.to_csv("hr_clean.csv", index=False, date_format="%Y-%m-%d")

missing_after = df.isna().sum()
miss_tbl = pd.DataFrame({"Missing_in_raw": raw_missing, "Missing_after_cleaning": missing_after}).fillna(0).astype(int)
miss_tbl = miss_tbl.loc[raw.columns]
LOG["missing_by_column"] = miss_tbl.to_dict(orient="index")
LOG["rows_clean"] = len(df)
LOG["columns_clean"] = df.shape[1]
LOG["numeric_summary"] = num_summary.to_dict()
LOG["department_summary"] = dept_summary.reset_index().to_dict(orient="records")
LOG["status_counts"] = status_summary.to_dict()

with pd.ExcelWriter("hr_clean.xlsx", engine="openpyxl") as xw:
    df.to_excel(xw, sheet_name="Clean_Data", index=False)
    pd.DataFrame([{"Step": k, "Result": str(v)} for k, v in LOG.items()
                  if not isinstance(v, (dict, list))]).to_excel(xw, sheet_name="Cleaning_Log", index=False)
    miss_tbl.to_excel(xw, sheet_name="Missing_Before_After")
    num_summary.to_excel(xw, sheet_name="Numeric_Summary")
    dept_summary.to_excel(xw, sheet_name="Department_Summary")
    for ws in xw.book.worksheets:
        ws.freeze_panes = "A2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(40, max(len(str(c.value)) for c in col[:50]) + 2)

with open("cleaning_log.json", "w") as f:
    json.dump(LOG, f, indent=2, default=str)

with open("validation_summary.txt", "w") as f:
    f.write("VALIDATION CHECKS\n")
    for k, v in checks.items():
        f.write(f"[{'PASS' if v else 'FAIL'}] {k}\n")
    f.write("\nNUMERIC SUMMARY\n" + num_summary.to_string() + "\n")
    f.write("\nDEPARTMENT SUMMARY\n" + dept_summary.to_string() + "\n")
    f.write("\nSTATUS COUNTS\n" + status_summary.to_string() + "\n")

# Chart for the report: missing / invalid values before vs after
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ax = miss_tbl[miss_tbl.sum(axis=1) > 0].drop(index="Termination_Date", errors="ignore").plot(
    kind="bar", figsize=(8, 3.6), color=["#c0504d", "#4f81bd"], width=0.75)
ax.set_title("Missing values per column: before vs after cleaning\n(Termination_Date excluded: blank is valid for current staff)", fontsize=9)
ax.set_ylabel("Number of missing cells")
plt.xticks(rotation=35, ha="right", fontsize=8)
plt.tight_layout()
plt.savefig("missing_before_after.png", dpi=160)
print("Done:", len(df), "clean rows,", df.shape[1], "columns")
