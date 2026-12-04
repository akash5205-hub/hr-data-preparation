"""
01_generate_raw_data.py
-----------------------
Creates a SIMULATED, deliberately messy HR dataset (hr_raw.csv).

Why simulate? Real HR data is confidential. A simulated file lets us inject
the exact problems a real HR export usually has (mixed date formats, currency
symbols in salary, inconsistent department names, duplicates, impossible
values, missing data) and then prove our cleaning fixes them.

A fixed random seed makes the file reproducible: the same file is generated
every run.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 500  # number of genuine employees

# ---------------------------------------------------------------- reference lists
dept_titles = {
    "Engineering": ["Software Engineer", "Senior Software Engineer", "QA Engineer", "DevOps Engineer"],
    "Human Resources": ["HR Executive", "HR Manager", "Recruiter", "Talent Partner"],
    "Sales": ["Sales Executive", "Account Manager", "Sales Manager"],
    "Marketing": ["Marketing Executive", "Content Strategist", "Marketing Manager"],
    "Finance": ["Accountant", "Financial Analyst", "Finance Manager"],
    "Operations": ["Operations Executive", "Operations Manager", "Logistics Coordinator"],
}
salary_base = {"Engineering": 900000, "Human Resources": 600000, "Sales": 650000,
               "Marketing": 620000, "Finance": 750000, "Operations": 560000}
locations = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai"]
first = ["Aarav", "Vivaan", "Aditya", "Ishaan", "Rohan", "Karan", "Arjun", "Sai", "Ananya", "Diya",
         "Priya", "Neha", "Kavya", "Meera", "Isha", "Riya", "Sneha", "Pooja", "Rahul", "Amit",
         "Suresh", "Ramesh", "Deepa", "Lakshmi", "Manoj", "Vikram", "Nikhil", "Divya", "Tanvi", "Harsh"]
last = ["Sharma", "Patel", "Reddy", "Nair", "Iyer", "Gupta", "Singh", "Kumar", "Rao", "Das",
        "Joshi", "Mehta", "Shetty", "Kulkarni", "Chikkabidari", "Hegde", "Bhat", "Menon", "Verma", "Jain"]

# ---------------------------------------------------------------- clean "truth" table
rows = []
for i in range(1, N + 1):
    dept = rng.choice(list(dept_titles))
    title = rng.choice(dept_titles[dept])
    hire = pd.Timestamp("2015-01-01") + pd.Timedelta(days=int(rng.integers(0, 3650)))
    age_at_hire = int(rng.integers(21, 45))
    birth = hire - pd.Timedelta(days=age_at_hire * 365 + int(rng.integers(0, 365)))
    status = rng.choice(["Active", "Resigned", "Terminated", "On Leave"], p=[0.78, 0.12, 0.04, 0.06])
    term = pd.NaT
    if status in ("Resigned", "Terminated"):
        term = hire + pd.Timedelta(days=int(rng.integers(120, 1800)))
        if term > pd.Timestamp("2025-12-31"):
            term = pd.Timestamp("2025-12-31")
    seniority = 1.35 if ("Senior" in title or "Manager" in title) else 1.0
    salary = int(salary_base[dept] * seniority * rng.normal(1.0, 0.12))
    name = f"{rng.choice(first)} {rng.choice(last)}"
    rows.append({
        "Employee_ID": f"EMP{i:04d}",
        "Full_Name": name,
        "Email": name.lower().replace(" ", ".") + f"{i}@examplecorp.in",
        "Gender": rng.choice(["Male", "Female", "Other"], p=[0.55, 0.43, 0.02]),
        "Birth_Date": birth,
        "Department": dept,
        "Job_Title": title,
        "Location": rng.choice(locations),
        "Hire_Date": hire,
        "Termination_Date": term,
        "Employment_Status": status,
        "Annual_Salary_INR": salary,
        "Performance_Rating": int(np.clip(round(rng.normal(3.3, 0.9)), 1, 5)),
        "Attendance_Pct": round(float(np.clip(rng.normal(94, 4), 70, 100)), 1),
        "Training_Hours": int(np.clip(rng.normal(32, 12), 0, 80)),
    })
df = pd.DataFrame(rows)

# ---------------------------------------------------------------- inject problems
raw = df.copy().astype(object)

# 1) Mixed date formats (day-first, because the data is Indian)
fmts = ["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%B %d, %Y"]
for col in ["Birth_Date", "Hire_Date", "Termination_Date"]:
    out = []
    for v in df[col]:
        out.append("" if pd.isna(v) else v.strftime(fmts[int(rng.integers(0, len(fmts)))]))
    raw[col] = out

# 2) Salary stored as messy text
def messy_salary(v):
    r = rng.random()
    if r < 0.30: return f"\u20b9 {v:,}"          # ₹ 650,000
    if r < 0.50: return f"INR {v}"
    if r < 0.60: return f"{v:,}"
    return str(v)
raw["Annual_Salary_INR"] = [messy_salary(v) for v in df["Annual_Salary_INR"]]

# 3) Inconsistent department / status / gender labels, stray spaces, odd casing
dept_variants = {"Human Resources": ["HR", "hr", "Human Resources", " Human Resources "],
                 "Engineering": ["Engineering", "engineering", "ENGINEERING", "Eng."],
                 "Sales": ["Sales", "sales ", "SALES"],
                 "Marketing": ["Marketing", "marketing", "Mktg"],
                 "Finance": ["Finance", "finance", "FINANCE "],
                 "Operations": ["Operations", "operations", "Ops"]}
raw["Department"] = [rng.choice(dept_variants[d]) if rng.random() < 0.35 else d for d in df["Department"]]
raw["Employment_Status"] = [rng.choice([s.upper(), s.lower(), " " + s]) if rng.random() < 0.15 else s
                            for s in df["Employment_Status"]]
raw["Gender"] = [{"Male": rng.choice(["Male", "M", "male"]), "Female": rng.choice(["Female", "F", "female"]),
                  "Other": "Other"}[g] if rng.random() < 0.4 else g for g in df["Gender"]]
raw["Full_Name"] = [n.upper() if rng.random() < 0.05 else (n.lower() if rng.random() < 0.05 else
                    ("  " + n + " " if rng.random() < 0.05 else n)) for n in df["Full_Name"]]

# 4) Missing values (random, different rates per column)
def blank(col, frac, token=None):
    idx = rng.choice(N, int(N * frac), replace=False)
    raw.loc[idx, col] = token if token is not None else np.nan
blank("Annual_Salary_INR", 0.04, "N/A")
blank("Annual_Salary_INR", 0.02, "")
blank("Performance_Rating", 0.06)
blank("Attendance_Pct", 0.05)
blank("Training_Hours", 0.07)
blank("Gender", 0.02)
blank("Location", 0.03)
blank("Email", 0.03)
blank("Birth_Date", 0.02, "")

# 5) Wrong values / outliers / impossible values
bad = rng.choice(N, 12, replace=False)
raw.loc[bad[:4], "Annual_Salary_INR"] = ["-450000", "0", "99999999", "9500000000"]   # negative, zero, absurd
raw.loc[bad[4:8], "Performance_Rating"] = [9, 0, "Excellent", "3.5/5"]               # out of scale / text
raw.loc[bad[8:10], "Attendance_Pct"] = [140.0, -5.0]                                  # impossible %
raw.loc[bad[10:12], "Training_Hours"] = [-20, 900]                                    # impossible hours

# Logical errors: termination before hire; "Active" employee with a termination date
active = df.index[df["Employment_Status"] == "Active"].tolist()
for idx in rng.choice(active, 3, replace=False):
    raw.loc[idx, "Termination_Date"] = "2023-06-15"
left = df.index[df["Employment_Status"].isin(["Resigned", "Terminated"])].tolist()
for idx in rng.choice(left, 3, replace=False):
    h = df.loc[idx, "Hire_Date"]
    raw.loc[idx, "Termination_Date"] = (h - pd.Timedelta(days=200)).strftime("%Y-%m-%d")

# Malformed e-mails
for idx in rng.choice(N, 6, replace=False):
    raw.loc[idx, "Email"] = str(raw.loc[idx, "Email"]).replace("@", "")

# 6) Duplicates: exact copies + "near" duplicates with messy ID / name casing
exact = raw.sample(15, random_state=1)
near = raw.sample(10, random_state=2).copy()
near["Employee_ID"] = near["Employee_ID"].str.lower() + " "
near["Full_Name"] = near["Full_Name"].astype(str).str.upper()
raw = pd.concat([raw, exact, near], ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)

raw.to_csv("hr_raw.csv", index=False)
print(f"Wrote hr_raw.csv with {len(raw)} rows x {raw.shape[1]} columns "
      f"({N} genuine employees + 25 injected duplicate rows)")
