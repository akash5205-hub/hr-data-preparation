[README.md](https://github.com/user-attachments/files/35863642/README.md)
# hr-data-preparation# HR Data Collection & Preparation (Week 1)

Cleans a simulated, deliberately messy HR dataset (525 rows, 15 columns) into a validated 500-employee dataset, with every step logged.

## Repository layout

```
├── data/
│   ├── hr_raw.csv               # raw messy data (seeded, reproducible)
│   ├── hr_clean.csv             # cleaned dataset
│   ├── hr_clean.xlsx            # cleaned data + cleaning log + summaries
│   ├── cleaning_log.json        # counts for every cleaning step
│   └── validation_summary.txt   # validation checks and statistics
├── scripts/
│   ├── 01_generate_raw_data.py  # simulates the raw data
│   └── 02_clean_hr_data.py      # commented cleaning + validation pipeline
└── HR_Data_Cleaning_Report.docx # methodology report
```

## What the pipeline does

1. Loads all columns as text and converts fake-missing tokens ("N/A", "-", blank) to real missing values
2. Standardises `Employee_ID` and removes 25 duplicate rows (10 only visible after standardising)
3. Standardises department, gender, status and name formats
4. Validates e-mails; parses four mixed date formats; converts salary text (₹, INR, commas) to numbers
5. Applies range rules and cross-field checks (e.g. termination before hire)
6. Handles missing values per column; imputed cells are flagged, performance ratings are not imputed
7. Runs 11 validation checks and exports the results

## How to run

```bash
pip install pandas numpy openpyxl matplotlib
cd data
python ../scripts/01_generate_raw_data.py   # writes hr_raw.csv
python ../scripts/02_clean_hr_data.py       # writes hr_clean.csv/.xlsx, log, summary
```

Run both scripts from the same folder; the output is identical on every run.

## Assumptions

- Dates are day-first (Indian format)
- Valid salary band is INR 1 lakh to 50 lakh per year (business rule)
- When status and termination date conflict, status is trusted
