# Sales-CRM Scripts

This folder contains three helper scripts used for Sales / CRM analysis. The three scripts are:

- `Days_to_close_study.py`
- `Fuzzy match.py`
- `Scoring_Output.py`

## Quick notes
- Edit the absolute file paths declared at the top of each script before running.
- Recommended to run each script on a copy of input Excel files to avoid accidental overwrites.
- Common dependencies: `pandas`, `numpy`, `matplotlib`, `openpyxl`, `rapidfuzz` (for fuzzy matching).

---

**Days_to_close_study.py**
- Purpose: compute distribution statistics and generate charts/PDFs comparing Days-to-Close across fiscal years, segments and deal-size categories.
- Inputs: Excel file configured by the `INPUT_FILE` and `INPUT_SHEET` constants at the top of the script.
- Outputs: writes new sheets (`Stats`, `Charts`, `DealSize_Differences`, `DealSize_Comparison`) into the workbook specified by `OUTPUT_FILE`, saves a PDF report and PNGs in `tmp_stats_charts`.
- Key libraries: `pandas`, `numpy`, `matplotlib`, `openpyxl`.
- Usage: `python "Days_to_close_study.py"` (after adjusting paths and settings at the top).

**Fuzzy match.py**
- Purpose: perform fuzzy matching between two sheets (`Cime` and `AOP`) in a single Excel workbook and update the workbook with matched results.
- Inputs: `file_path` at the top of the script; expects sheets named `Cime` and `AOP`.
- Outputs: overwrites the `Cime` and `AOP` sheets (uses append/replace mode).
- Key libraries: `pandas`, `rapidfuzz`.
- Usage: `python "Fuzzy match.py"` (ensure `file_path` value is correct and you have a backup copy of the workbook).

**Scoring_Output.py**
- Purpose: build account scoring from base list, historic bookings and opportunities files; computes component scores, composite business score, priorities and explanations, then writes an output workbook with supporting sheets.
- Inputs: `BASE_FILE`, `BOOKINGS_FILE`, `OPPS_FILE` at the top of the script.
- Outputs: Excel workbook at `OUTPUT_FILE` containing `Scoring_Output`, `Weights`, `Subweights`, `Feature_Definitions` sheets.
- Key libraries: `pandas`, `numpy`, `openpyxl`.
- Usage: `python "Scoring_Output.py"` (edit the file paths first).