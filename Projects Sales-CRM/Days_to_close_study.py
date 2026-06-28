import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage

# -----------------------------
# USER SETTINGS
# -----------------------------
INPUT_FILE = r"C:\Users\GBazzani\OneDrive - Rockwell Automation, Inc\GDSP KIPs Revision\Days_to_close_historic\data_India_closed_lenht.xlsx"
INPUT_SHEET = "ALL"
OUTPUT_FILE = r"C:\Users\GBazzani\OneDrive - Rockwell Automation, Inc\GDSP KIPs Revision\Days_to_close_historic\SalesCycle_Stats_Output.xlsx"

COL_DAYS = "Days to Close"
COL_YEAR = "Fiscal Year"
COL_SEG  = "Segment"
COL_OPP_VALUE = "Opp Value"          # deal size driver
COL_SIZE = "Deal Size Cat"           # generated deal size category label

TARGET_YEARS = {2023, 2024, 2025, 2026}

# Deal size categorization
DEALSIZE_Q = 4                       # quartiles
DEALSIZE_SCOPE = "global"            # "global" (recommended) or "by_year"
TREAT_ZERO_AS_MISSING = True         # treat Opp Value <= 0 as missing for binning
KEEP_ZERO_BUCKET = False             # if True: add category "Zero/Missing"

# Tail logic parameters
LOWER_PERCENTILE = 0.30              # P30 (too fast)
MILD_K = 1.5                         # mild slow upper bound = Q3 + 1.5*IQR
EXTREME_K = 3.0                      # extreme slow upper bound = Q3 + 3.0*IQR

# Plot controls
FIG_DPI = 150

# -----------------------------
# HELPERS
# -----------------------------
def normalize_fiscal_year(x):
    """Accepts values like 2025, '2025', 'FY2025', 'Q2-2025', etc. Returns int year or NaN."""
    if pd.isna(x):
        return np.nan
    s = str(x)
    m = re.search(r"(20\d{2})", s)
    return int(m.group(1)) if m else np.nan

def compute_stats(group_df):
    """
    Computes distribution stats for Days to Close:
    - median, std, quartiles, iqr
    - p30 lower limit
    - upper mild/extreme IQR thresholds
    - counts + % in fast/slow tails
    """
    s = pd.to_numeric(group_df[COL_DAYS], errors="coerce").dropna()
    n = len(s)

    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1

    upper_mild = q3 + MILD_K * iqr
    upper_extreme = q3 + EXTREME_K * iqr

    p30 = s.quantile(LOWER_PERCENTILE)

    n_fast = int((s < p30).sum())
    n_mild_slow = int((s > upper_mild).sum())
    n_extreme_slow = int((s > upper_extreme).sum())

    return pd.Series({
        "n": n,
        "median": float(s.median()),
        "std": float(s.std(ddof=1)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "p30_lower_limit": float(p30),
        "upper_mild_iqr": float(upper_mild),
        "upper_extreme_iqr": float(upper_extreme),
        "n_fast_lt_p30": n_fast,
        "n_mild_slow_gt_upper_mild": n_mild_slow,
        "n_extreme_slow_gt_upper_extreme": n_extreme_slow,
        "pct_fast_lt_p30": n_fast / n if n else np.nan,
        "pct_mild_slow": n_mild_slow / n if n else np.nan,
        "pct_extreme_slow": n_extreme_slow / n if n else np.nan
    })

def normalize_ps_segment(x):
    """Map Segment to exactly Products / Solutions for plotting."""
    s = str(x).strip().lower()
    if "product" in s:
        return "Products"
    if "solution" in s:
        return "Solutions"
    return None

def sanitize_sheet_name(name, max_len=31):
    """Excel sheet rules: max 31 chars, cannot contain: : \\ / ? * [ ]"""
    bad = [":", "\\", "/", "?", "*", "[", "]"]
    out = str(name)
    for b in bad:
        out = out.replace(b, "_")
    return out[:max_len]

def sanitize_filename(name):
    """Conservative filename sanitizer."""
    bad = ['<', '>', ':', '"', '/', '\\', '|', '?', '*']
    out = str(name)
    for b in bad:
        out = out.replace(b, "_")
    return out

def insert_image(ws, img_path, cell):
    img = XLImage(img_path)
    ws.add_image(img, cell)

def make_deal_size_cat(series, q=4):
    """
    Categorize Opp Value into q quantiles (quartiles when q=4).
    - Uses qcut first (balanced buckets)
    - If qcut fails due to duplicates, fallback to log-spaced bins (robust for heavy skew)
    Returns: (cat_series, bins, labels)
    """
    s = pd.to_numeric(series, errors="coerce")
    s_valid = s.dropna()

    if s_valid.nunique() < 2:
        return pd.Series([np.nan] * len(series), index=series.index), None, None

    # Try quantile bins
    try:
        _, bins = pd.qcut(s_valid, q=q, retbins=True, duplicates="drop")
        k = len(bins) - 1
        labels = [f"Q{i+1}" for i in range(k)]
        cat = pd.cut(s, bins=bins, labels=labels, include_lowest=True)
        return cat, bins, labels
    except Exception:
        # Fallback: log-spaced bins
        s_pos = s_valid[s_valid > 0]
        if len(s_pos) == 0:
            return pd.Series([np.nan] * len(series), index=series.index), None, None
        vmin, vmax = float(s_pos.min()), float(s_pos.max())
        bins = np.logspace(np.log10(vmin), np.log10(vmax), q + 1)
        labels = [f"LogBin{i+1}" for i in range(q)]
        cat = pd.cut(s, bins=bins, labels=labels, include_lowest=True)
        return cat, bins, labels

def sort_size_cats(cats):
    """
    Sort categories like Q1..Q4 (or LogBin1..LogBin4) in natural order.
    Keeps 'Zero/Missing' at the end if present.
    """
    def _k(x):
        s = str(x)
        m = re.match(r"Q(\d+)$", s)
        if m:
            return (0, int(m.group(1)))
        m = re.match(r"LogBin(\d+)$", s)
        if m:
            return (1, int(m.group(1)))
        if s == "Zero/Missing":
            return (2, 0)
        return (3, s)
    return sorted(list(cats), key=_k)

# -----------------------------
# 1) READ DATA
# -----------------------------
df = pd.read_excel(INPUT_FILE, sheet_name=INPUT_SHEET, engine="openpyxl")

# Normalize year and clean numeric fields
df[COL_YEAR] = df[COL_YEAR].apply(normalize_fiscal_year)
df[COL_DAYS] = pd.to_numeric(df[COL_DAYS], errors="coerce")
df[COL_OPP_VALUE] = pd.to_numeric(df[COL_OPP_VALUE], errors="coerce")

# Filter years and remove null segments / null days
df = df[df[COL_YEAR].isin(TARGET_YEARS)].copy()
df = df.dropna(subset=[COL_SEG, COL_DAYS])

# Treat Opp Value <= 0 as missing for binning if requested
if TREAT_ZERO_AS_MISSING:
    df.loc[df[COL_OPP_VALUE] <= 0, COL_OPP_VALUE] = np.nan

# -----------------------------
# 1B) DEAL SIZE CATEGORIZATION (NEW)
# -----------------------------
if DEALSIZE_SCOPE == "global":
    df[COL_SIZE], size_bins, size_labels = make_deal_size_cat(df[COL_OPP_VALUE], q=DEALSIZE_Q)
else:
    df[COL_SIZE] = np.nan
    size_bins = {}
    size_labels = {}
    for yr, idx in df.groupby(COL_YEAR).groups.items():
        cat, bins, labels = make_deal_size_cat(df.loc[idx, COL_OPP_VALUE], q=DEALSIZE_Q)
        df.loc[idx, COL_SIZE] = cat
        size_bins[yr] = bins
        size_labels[yr] = labels

if KEEP_ZERO_BUCKET:
    df[COL_SIZE] = df[COL_SIZE].astype("object")
    df.loc[df[COL_OPP_VALUE].isna(), COL_SIZE] = "Zero/Missing"
    df[COL_SIZE] = df[COL_SIZE].astype("category")

# Keep only deals with a category label (unless you intentionally keep Zero/Missing bucket)
df = df.dropna(subset=[COL_SIZE])

# Determine category iteration order
if hasattr(df[COL_SIZE], "cat") and df[COL_SIZE].dtype.name == "category":
    size_categories = [c for c in df[COL_SIZE].cat.categories]
else:
    size_categories = sorted(df[COL_SIZE].dropna().unique())

size_order = sort_size_cats(size_categories)

# -----------------------------
# 2) COMPUTE STATS BY (YEAR, SEGMENT, DEAL SIZE)
# -----------------------------
stats = (
    df.groupby([COL_YEAR, COL_SEG, COL_SIZE], dropna=False)
      .apply(compute_stats)
      .reset_index()
)
stats = stats.sort_values([COL_SIZE, COL_SEG, COL_YEAR]).reset_index(drop=True)

# -----------------------------
# 3) CREATE OUTPUT WORKBOOK (COPY ORIGINAL + ADD SHEETS)
# -----------------------------
wb = load_workbook(INPUT_FILE)

# Remove existing output sheets if present (safe re-run)
for sh in ["Stats", "Charts", "DealSize_Differences", "DealSize_Comparison"]:
    if sh in wb.sheetnames:
        wb.remove(wb[sh])

# Remove prior per-category chart sheets if re-run
for sh in list(wb.sheetnames):
    if sh.startswith("Charts_"):
        wb.remove(wb[sh])

# Create new sheets
ws_stats = wb.create_sheet("Stats")
ws_charts = wb.create_sheet("Charts")  # landing / index sheet

# Write stats table
for c, col in enumerate(stats.columns, start=1):
    ws_stats.cell(row=1, column=c, value=col)

for r in range(stats.shape[0]):
    for c in range(stats.shape[1]):
        ws_stats.cell(row=r + 2, column=c + 1, value=stats.iat[r, c])

# Format % columns
percent_cols = ["pct_fast_lt_p30", "pct_mild_slow", "pct_extreme_slow"]
for col_name in percent_cols:
    if col_name in stats.columns:
        col_idx = list(stats.columns).index(col_name) + 1
        for r in range(2, stats.shape[0] + 2):
            ws_stats.cell(row=r, column=col_idx).number_format = "0.00%"

# -----------------------------
# 4) PLOTS — FOR EACH DEAL SIZE CATEGORY + COMPARISON SECTION
# -----------------------------
from matplotlib.backends.backend_pdf import PdfPages

img_dir = "tmp_stats_charts"
os.makedirs(img_dir, exist_ok=True)

out_dir = os.path.dirname(OUTPUT_FILE) if os.path.dirname(OUTPUT_FILE) else "."
pdf_path = os.path.join(out_dir, "SalesCycle_Graphs_Report_by_DealSize.pdf")
pdf = PdfPages(pdf_path)
saved_pngs = []

SEG_ORDER = ["Products", "Solutions"]
COLOR = {"Products": "#1f77b4", "Solutions": "#ff7f0e"}

def save_fig(fig, filename_png):
    png_path = os.path.join(img_dir, filename_png)
    fig.tight_layout()
    fig.savefig(png_path, dpi=FIG_DPI)
    pdf.savefig(fig)
    plt.close(fig)
    saved_pngs.append(png_path)
    return png_path

years_sorted = sorted(TARGET_YEARS)

# Landing sheet content
ws_charts["A1"] = "Deal-size segmented charts"
ws_charts["A2"] = f"PDF report saved to: {pdf_path}"
ws_charts["A4"] = "Charts sheets created:"
for i, cat in enumerate(size_order, start=0):
    ws_charts[f"A{5+i}"] = f"- {sanitize_sheet_name(f'Charts_{cat}')}"

# ============================================================
# 4A) DEAL SIZE COMPARISON SECTION (NEW)
#     - Differences among deal sizes (trimmed-band medians)
#     - Adds stats tables and comparison charts
# ============================================================
df_all = df.copy()
df_all["_seg_norm"] = df_all[COL_SEG].apply(normalize_ps_segment)
df_all_ps = df_all[df_all["_seg_norm"].isin(["Products", "Solutions"])].copy()

if not df_all_ps.empty:
    # thresholds per FY + seg + deal size (needed to compute trimmed band per bucket)
    stats_all_size = (
        df_all_ps.groupby([COL_YEAR, "_seg_norm", COL_SIZE], dropna=False)
                 .apply(compute_stats)
                 .reset_index()
    )
    thr_all = stats_all_size[[COL_YEAR, "_seg_norm", COL_SIZE, "p30_lower_limit", "upper_mild_iqr", "n"]].copy()

    df_all_ps_thr = df_all_ps.merge(thr_all, on=[COL_YEAR, "_seg_norm", COL_SIZE], how="left")
    df_all_ps_thr["is_in_trim_band"] = (
        (df_all_ps_thr[COL_DAYS] >= df_all_ps_thr["p30_lower_limit"]) &
        (df_all_ps_thr[COL_DAYS] <= df_all_ps_thr["upper_mild_iqr"])
    )
    trim_all = df_all_ps_thr[df_all_ps_thr["is_in_trim_band"]].copy()

    # trimmed medians by FY+seg+size
    med_trim_fy = (
        trim_all.groupby([COL_YEAR, "_seg_norm", COL_SIZE])[COL_DAYS]
                .agg(median_trim="median", n_trim="count")
                .reset_index()
    )
    med_trim_fy[COL_SIZE] = pd.Categorical(med_trim_fy[COL_SIZE], categories=size_order, ordered=True)
    med_trim_fy = med_trim_fy.sort_values([COL_YEAR, "_seg_norm", COL_SIZE])

    # baseline & top category for deltas
    baseline_cat = size_order[0]
    top_cat = size_order[-1]

    base = (
        med_trim_fy[med_trim_fy[COL_SIZE] == baseline_cat]
        [[COL_YEAR, "_seg_norm", "median_trim", "n_trim"]]
        .rename(columns={"median_trim": "baseline_median_trim", "n_trim": "baseline_n_trim"})
    )
    med_trim_fy = med_trim_fy.merge(base, on=[COL_YEAR, "_seg_norm"], how="left")
    med_trim_fy["delta_vs_baseline_days"] = med_trim_fy["median_trim"] - med_trim_fy["baseline_median_trim"]
    med_trim_fy["pct_delta_vs_baseline"] = np.where(
        med_trim_fy["baseline_median_trim"].notna() & (med_trim_fy["baseline_median_trim"] != 0),
        med_trim_fy["delta_vs_baseline_days"] / med_trim_fy["baseline_median_trim"],
        np.nan
    )

    # overall trimmed medians by seg+size
    med_trim_all = (
        trim_all.groupby(["_seg_norm", COL_SIZE])[COL_DAYS]
                .agg(median_trim="median", n_trim="count")
                .reset_index()
    )
    med_trim_all[COL_SIZE] = pd.Categorical(med_trim_all[COL_SIZE], categories=size_order, ordered=True)
    med_trim_all = med_trim_all.sort_values(["_seg_norm", COL_SIZE])

    base_all = (
        med_trim_all[med_trim_all[COL_SIZE] == baseline_cat]
        [["_seg_norm", "median_trim", "n_trim"]]
        .rename(columns={"median_trim": "baseline_median_trim", "n_trim": "baseline_n_trim"})
    )
    med_trim_all = med_trim_all.merge(base_all, on="_seg_norm", how="left")
    med_trim_all["delta_vs_baseline_days"] = med_trim_all["median_trim"] - med_trim_all["baseline_median_trim"]
    med_trim_all["pct_delta_vs_baseline"] = np.where(
        med_trim_all["baseline_median_trim"].notna() & (med_trim_all["baseline_median_trim"] != 0),
        med_trim_all["delta_vs_baseline_days"] / med_trim_all["baseline_median_trim"],
        np.nan
    )

    # top - baseline gap by FY
    qgap = (
        med_trim_fy[med_trim_fy[COL_SIZE].isin([baseline_cat, top_cat])]
        .pivot_table(index=[COL_YEAR, "_seg_norm"], columns=COL_SIZE, values="median_trim", aggfunc="first")
        .reset_index()
    )
    if baseline_cat in qgap.columns and top_cat in qgap.columns:
        qgap["delta_top_minus_base_days"] = qgap[top_cat] - qgap[baseline_cat]
        qgap["pct_top_minus_base"] = np.where(
            qgap[baseline_cat].notna() & (qgap[baseline_cat] != 0),
            qgap["delta_top_minus_base_days"] / qgap[baseline_cat],
            np.nan
        )

    # write sheets
    ws_diff = wb.create_sheet("DealSize_Differences")
    ws_comp = wb.create_sheet("DealSize_Comparison")

    ws_diff["A1"] = "Deal-size comparison summary (Trimmed band medians)"
    ws_diff["A2"] = f"Baseline category for deltas: {baseline_cat} | Top category for gaps: {top_cat}"
    ws_diff["A3"] = "Trimmed band per FY+segment+deal size: DaysToClose in [P30, Upper Mild IQR]"

    row_cursor = 5

    # deal-size cutpoints (global only)
    if DEALSIZE_SCOPE == "global" and isinstance(size_bins, (list, np.ndarray)) and size_bins is not None:
        bins = list(size_bins)
        if len(bins) >= 2:
            ws_diff[f"A{row_cursor}"] = "Deal size cutpoints (Opp Value):"
            ws_diff[f"A{row_cursor+1}"] = "Category"
            ws_diff[f"B{row_cursor+1}"] = "Lower bound"
            ws_diff[f"C{row_cursor+1}"] = "Upper bound"
            labels = [f"Q{i+1}" for i in range(len(bins) - 1)]
            for i, lab in enumerate(labels):
                ws_diff.cell(row=row_cursor + 2 + i, column=1, value=lab)
                ws_diff.cell(row=row_cursor + 2 + i, column=2, value=float(bins[i]))
                ws_diff.cell(row=row_cursor + 2 + i, column=3, value=float(bins[i + 1]))
            row_cursor = row_cursor + 2 + len(labels) + 2

    # overall table
    ws_diff[f"A{row_cursor}"] = "Overall (All FY combined) — Trimmed Median Days to Close by Deal Size"
    row_cursor += 1
    cols_overall = ["_seg_norm", COL_SIZE, "n_trim", "median_trim", "delta_vs_baseline_days", "pct_delta_vs_baseline"]
    for c, col in enumerate(cols_overall, start=1):
        ws_diff.cell(row=row_cursor, column=c, value=col)
    row_cursor += 1

    for r in range(med_trim_all.shape[0]):
        for c, col in enumerate(cols_overall, start=1):
            val = med_trim_all.iloc[r][col]
            if pd.isna(val):
                outv = None
            elif isinstance(val, (np.integer, int)):
                outv = int(val)
            elif isinstance(val, (np.floating, float)):
                outv = float(val)
            else:
                outv = str(val)
            ws_diff.cell(row=row_cursor + r, column=c, value=outv)

    pct_col_idx = cols_overall.index("pct_delta_vs_baseline") + 1
    for rr in range(row_cursor, row_cursor + med_trim_all.shape[0]):
        ws_diff.cell(row=rr, column=pct_col_idx).number_format = "0.00%"

    row_cursor = row_cursor + med_trim_all.shape[0] + 3

    # FY-by-FY table
    ws_diff[f"A{row_cursor}"] = "By Fiscal Year — Trimmed Median Days to Close by Deal Size (with deltas vs baseline)"
    row_cursor += 1
    cols_fy = [COL_YEAR, "_seg_norm", COL_SIZE, "n_trim", "median_trim", "baseline_median_trim", "delta_vs_baseline_days", "pct_delta_vs_baseline"]
    for c, col in enumerate(cols_fy, start=1):
        ws_diff.cell(row=row_cursor, column=c, value=col)
    row_cursor += 1

    for r in range(med_trim_fy.shape[0]):
        for c, col in enumerate(cols_fy, start=1):
            val = med_trim_fy.iloc[r][col]
            if pd.isna(val):
                outv = None
            elif isinstance(val, (np.integer, int)):
                outv = int(val)
            elif isinstance(val, (np.floating, float)):
                outv = float(val)
            else:
                outv = str(val)
            ws_diff.cell(row=row_cursor + r, column=c, value=outv)

    pct_col_idx = cols_fy.index("pct_delta_vs_baseline") + 1
    for rr in range(row_cursor, row_cursor + med_trim_fy.shape[0]):
        ws_diff.cell(row=rr, column=pct_col_idx).number_format = "0.00%"

    # Comparison charts sheet header
    ws_comp["A1"] = "Deal-size comparison charts (Trimmed band medians)"
    ws_comp["A2"] = f"Baseline: {baseline_cat} | Top: {top_cat}"
    ws_comp["A3"] = f"PDF: {pdf_path}"

    # Chart: overall trimmed median vs deal size (Products vs Solutions)
    fig = plt.figure(figsize=(10.8, 5.2))
    ax = plt.gca()

    for seg in ["Products", "Solutions"]:
        dseg = med_trim_all[med_trim_all["_seg_norm"] == seg].copy()
        if dseg.empty:
            continue
        ax.plot(
            dseg[COL_SIZE].astype(str),
            dseg["median_trim"],
            marker="o",
            linewidth=2.2,
            color=COLOR.get(seg, "#2ca02c"),
            label=f"{seg}"
        )
        for _, row in dseg.iterrows():
            if pd.notna(row["median_trim"]) and pd.notna(row["n_trim"]):
                ax.annotate(
                    f"n={int(row['n_trim'])}",
                    (str(row[COL_SIZE]), row["median_trim"]),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=9,
                    color=COLOR.get(seg, "#2ca02c")
                )

    ax.set_title("Overall (All FY) — Trimmed Median Days to Close vs Deal Size", fontsize=13)
    ax.set_xlabel(f"Deal size category (from {COL_OPP_VALUE})")
    ax.set_ylabel("Trimmed Median Days to Close")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="best")

    ax.text(
        0.01, 0.02,
        "This isolates the 'central mass' of cycle times per deal size.\n"
        f"Deltas use baseline '{baseline_cat}' as reference (see DealSize_Differences).",
        transform=ax.transAxes,
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.90, edgecolor="#dddddd")
    )

    plot_cmp1 = save_fig(fig, "COMPARE_01_overall_median_vs_dealsize.png")
    insert_image(ws_comp, plot_cmp1, "A5")

    # Chart: FY-by-FY gap (top - baseline) for Products vs Solutions
    if "delta_top_minus_base_days" in qgap.columns:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), sharey=True)
        for ax, seg in zip(axes, ["Products", "Solutions"]):
            d = qgap[qgap["_seg_norm"] == seg].set_index(COL_YEAR).reindex(years_sorted).reset_index()
            bars = ax.bar(
                [f"FY{int(y)}" for y in years_sorted],
                d["delta_top_minus_base_days"].fillna(0).values,
                color=COLOR.get(seg, "#2ca02c"),
                alpha=0.85
            )
            for b, v in zip(bars, d["delta_top_minus_base_days"].values):
                if pd.notna(v):
                    ax.annotate(f"{v:.0f}d",
                                (b.get_x() + b.get_width() / 2, b.get_height()),
                                ha="center", va="bottom", fontsize=9,
                                textcoords="offset points", xytext=(0, 2))
            ax.set_title(f"{seg}: {top_cat} − {baseline_cat} (Trimmed Median)", fontsize=12)
            ax.set_xlabel("Fiscal Year")
            ax.grid(True, axis="y", alpha=0.18)

        axes[0].set_ylabel("Median difference (days)")
        fig.suptitle("Deal Size Effect — FY-by-FY Gap in Trimmed Medians", fontsize=13)
        fig.text(0.5, 0.01,
                 "Positive values mean larger deals have longer median cycle time (within trimmed band).",
                 ha="center", fontsize=9)

        plot_cmp2 = save_fig(fig, "COMPARE_02_fy_gap_top_minus_base.png")
        insert_image(ws_comp, plot_cmp2, "A32")

    # Surface comparison sheets on landing tab
    ws_charts["C4"] = "Comparison sheets:"
    ws_charts["C5"] = "- DealSize_Differences"
    ws_charts["C6"] = "- DealSize_Comparison"

# ============================================================
# 4C) PER-DEAL-SIZE CHARTS (UPDATED HISTOGRAM GRID 2x2)
#     - Plot 1 histogram panel is now 2x2 (for 4 FY)
# ============================================================
for size_cat in size_order:
    size_cat_sheet = sanitize_sheet_name(f"Charts_{size_cat}")
    ws_cat = wb.create_sheet(size_cat_sheet)

    ws_cat["A1"] = f"Charts generated from sheet '{INPUT_SHEET}' for FY{min(years_sorted)}–FY{max(years_sorted)}"
    ws_cat["A2"] = f"Deal size category: {size_cat} (based on '{COL_OPP_VALUE}')"
    ws_cat["A3"] = f"PDF report: {pdf_path}"

    # filter to this deal-size category
    df_size = df[df[COL_SIZE] == size_cat].copy()
    df_plot = df_size.copy()
    df_plot["_seg_norm"] = df_plot[COL_SEG].apply(normalize_ps_segment)
    df_ps = df_plot[df_plot["_seg_norm"].isin(["Products", "Solutions"])].copy()

    if df_ps.empty:
        ws_cat["A5"] = "No Products/Solutions data available for this deal size category."
        continue

    # recompute thresholds within this deal-size category (per FY+segment)
    stats_size = (
        df_size.groupby([COL_YEAR, COL_SEG], dropna=False)
               .apply(compute_stats)
               .reset_index()
    )
    stats_size["_seg_norm"] = stats_size[COL_SEG].apply(normalize_ps_segment)
    stats_ps = stats_size[stats_size["_seg_norm"].isin(["Products", "Solutions"])].copy()

    thr = stats_ps[[COL_YEAR, "_seg_norm", "p30_lower_limit", "upper_mild_iqr", "n"]].copy()
    df_ps_thr = df_ps.merge(thr, on=[COL_YEAR, "_seg_norm"], how="left")

    # flags
    df_ps_thr["is_fast_lt_p30"] = df_ps_thr[COL_DAYS] < df_ps_thr["p30_lower_limit"]
    df_ps_thr["is_slow_gt_upper_mild"] = df_ps_thr[COL_DAYS] > df_ps_thr["upper_mild_iqr"]
    df_ps_thr["is_in_trim_band"] = (
        (df_ps_thr[COL_DAYS] >= df_ps_thr["p30_lower_limit"]) &
        (df_ps_thr[COL_DAYS] <= df_ps_thr["upper_mild_iqr"])
    )

    segs_present = [s for s in SEG_ORDER if s in df_ps_thr["_seg_norm"].unique()]

    # -----------------------------
    # Plot 1: Histograms — 2x2 grid (for FY2023–FY2026)
    # -----------------------------
    n_years = len(years_sorted)
    if n_years == 4:
        nrows, ncols = 2, 2
    else:
        # still 2 columns, dynamic rows
        ncols = 2
        nrows = int(np.ceil(n_years / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5, 8.2), sharey=True)
    axes = np.array(axes).reshape(-1)  # flatten

    for i, yr in enumerate(years_sorted):
        ax = axes[i]
        dyear = df_ps_thr[df_ps_thr[COL_YEAR] == yr]
        vals_all = dyear[COL_DAYS].dropna().values

        if len(vals_all) == 0:
            ax.set_title(f"FY{int(yr)} — No data")
            ax.grid(True, axis="y", alpha=0.18)
            ax.set_xlabel("Days to Close")
            continue

        bin_edges = np.histogram_bin_edges(vals_all, bins="auto")
        if len(bin_edges) > 60:
            bin_edges = np.histogram_bin_edges(vals_all, bins=60)

        for seg in segs_present:
            vals = dyear.loc[dyear["_seg_norm"] == seg, COL_DAYS].dropna().values
            if len(vals) == 0:
                continue
            ax.hist(
                vals,
                bins=bin_edges,
                alpha=0.45,
                color=COLOR.get(seg, "#2ca02c"),
                label=f"{seg} (n={len(vals)})",
                edgecolor="white",
                linewidth=0.3
            )

            row_thr = thr[(thr[COL_YEAR] == yr) & (thr["_seg_norm"] == seg)]
            if not row_thr.empty:
                p30 = float(row_thr["p30_lower_limit"].iloc[0])
                upm = float(row_thr["upper_mild_iqr"].iloc[0])
                ax.axvline(p30, color=COLOR.get(seg, "#2ca02c"), linestyle="--", linewidth=1.2, alpha=0.95)
                ax.axvline(upm, color=COLOR.get(seg, "#2ca02c"), linestyle="-.", linewidth=1.2, alpha=0.95)

        ax.set_title(f"FY{int(yr)} — Distribution")
        ax.set_xlabel("Days to Close")
        ax.grid(True, axis="y", alpha=0.18)
        ax.legend(fontsize=8, loc="best")

        ax.text(
            0.01, 0.98,
            "Dashed = P30 (too fast)\nDash-dot = Upper mild IQR (too slow)",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#dddddd")
        )

    # Hide any unused subplots
    for j in range(n_years, len(axes)):
        axes[j].axis("off")

    axes[0].set_ylabel("Deal count")
    fig.suptitle(f"Full Distribution — Products vs Solutions (2×2 by FY) | Deal Size: {size_cat}", fontsize=13)

    plot1_path = save_fig(fig, f"{sanitize_filename(size_cat)}_01_hist_2x2.png")

    # -----------------------------
    # Plot 2: Median evolution across FY (trimmed band), with deal counts
    # -----------------------------
    trim = df_ps_thr[df_ps_thr["is_in_trim_band"]].copy()
    med_evol = (
        trim.groupby([COL_YEAR, "_seg_norm"])[COL_DAYS]
            .agg(median="median", n="count")
            .reset_index()
    )

    fig = plt.figure(figsize=(10.5, 4.8))
    ax = plt.gca()

    for seg in segs_present:
        dseg = med_evol[med_evol["_seg_norm"] == seg].sort_values(COL_YEAR)
        if dseg.empty:
            continue

        ax.plot(
            dseg[COL_YEAR],
            dseg["median"],
            marker="o",
            linewidth=2.0,
            color=COLOR.get(seg, "#2ca02c"),
            label=seg
        )

        for _, row in dseg.iterrows():
            ax.annotate(
                f"n={int(row['n'])}",
                (row[COL_YEAR], row["median"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=9,
                color=COLOR.get(seg, "#2ca02c")
            )

    ax.set_title(f"Median Days to Close (Trimmed Band Only) — Evolution by FY | Deal Size: {size_cat}", fontsize=13)
    ax.set_xlabel("Fiscal Year")
    ax.set_ylabel("Median Days to Close")
    ax.set_xticks(years_sorted)
    ax.grid(True, alpha=0.20)
    ax.legend(loc="best")

    ax.text(
        0.01, 0.02,
        "Trimmed band definition (per FY + segment): keep deals with DaysToClose between\n"
        "P30 lower limit and Upper Mild IQR threshold. Reduces distortion from extreme tails.",
        transform=ax.transAxes,
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.90, edgecolor="#dddddd")
    )

    plot2_path = save_fig(fig, f"{sanitize_filename(size_cat)}_02_median_evolution_trimmed.png")

    # -----------------------------
    # Plot 3: Fast / Slow counts + median days
    # -----------------------------
    def summarize_fast_slow(g):
        n_total = int(g[COL_DAYS].notna().sum())
        fast_deals = g.loc[g["is_fast_lt_p30"], COL_DAYS]
        slow_deals = g.loc[g["is_slow_gt_upper_mild"], COL_DAYS]
        return pd.Series({
            "n_total": n_total,
            "n_fast": len(fast_deals),
            "n_slow": len(slow_deals),
            "med_fast_days": fast_deals.median() if len(fast_deals) else np.nan,
            "med_slow_days": slow_deals.median() if len(slow_deals) else np.nan
        })

    fastslow = (
        df_ps_thr.groupby([COL_YEAR, "_seg_norm"])
                 .apply(summarize_fast_slow)
                 .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), sharey=False)
    ax_fast, ax_slow = axes

    x = np.arange(len(years_sorted))
    bar_w = 0.35

    for i, seg in enumerate(segs_present[:2] if len(segs_present) >= 2 else segs_present):
        dseg = (
            fastslow[fastslow["_seg_norm"] == seg]
            .set_index(COL_YEAR)
            .reindex(years_sorted)
            .reset_index()
        )

        shift = (-bar_w / 2 if i == 0 else bar_w / 2)

        bars_fast = ax_fast.bar(
            x + shift,
            dseg["n_fast"].fillna(0).values,
            width=bar_w,
            color=COLOR.get(seg, "#2ca02c"),
            alpha=0.85,
            label=seg
        )

        bars_slow = ax_slow.bar(
            x + shift,
            dseg["n_slow"].fillna(0).values,
            width=bar_w,
            color=COLOR.get(seg, "#2ca02c"),
            alpha=0.85,
            label=seg
        )

        for b, med_days in zip(bars_fast, dseg["med_fast_days"].values):
            val = int(b.get_height())
            label = f"{val}\nØ {med_days:.0f} days" if pd.notna(med_days) else f"{val}\nØ n/a"
            ax_fast.annotate(label, (b.get_x() + b.get_width() / 2, b.get_height()),
                             ha="center", va="bottom", fontsize=8, textcoords="offset points", xytext=(0, 2))

        for b, med_days in zip(bars_slow, dseg["med_slow_days"].values):
            val = int(b.get_height())
            label = f"{val}\nØ {med_days:.0f} days" if pd.notna(med_days) else f"{val}\nØ n/a"
            ax_slow.annotate(label, (b.get_x() + b.get_width() / 2, b.get_height()),
                             ha="center", va="bottom", fontsize=8, textcoords="offset points", xytext=(0, 2))

    ax_fast.set_title("Deals Below P30 (Too Fast) — Count & Median Days", fontsize=12)
    ax_slow.set_title("Deals Above Upper Mild IQR (Too Slow) — Count & Median Days", fontsize=12)

    for axx in axes:
        axx.set_xlabel("Fiscal Year")
        axx.set_xticks(x)
        axx.set_xticklabels([f"FY{int(y)}" for y in years_sorted])
        axx.grid(True, axis="y", alpha=0.18)
        axx.legend(loc="best", fontsize=9)

    ax_fast.set_ylabel("Deal count")

    fig.suptitle(f"Fast vs Slow Tail Behavior — Products vs Solutions | Deal Size: {size_cat}", fontsize=13)
    fig.text(
        0.5, 0.01,
        "Thresholds computed per FY + segment within this deal-size category. "
        "'Too fast' = DaysToClose < P30. 'Too slow' = DaysToClose > Upper Mild IQR (Q3 + 1.5×IQR).",
        ha="center",
        fontsize=9
    )

    plot3_path = save_fig(fig, f"{sanitize_filename(size_cat)}_03_fast_slow_counts_median.png")

    # -----------------------------
    # Plot 4: Boxplots — Raw vs Trimmed distributions by FY
    # -----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), sharey=True)
    ax_raw, ax_trim = axes

    def boxplot_by_year(ax, data_df, title):
        positions, boxdata, labels = [], [], []
        pos = 1
        for yr in years_sorted:
            for seg in segs_present[:2] if len(segs_present) >= 2 else segs_present:
                vals = data_df[(data_df[COL_YEAR] == yr) & (data_df["_seg_norm"] == seg)][COL_DAYS].dropna().values
                if len(vals) == 0:
                    continue
                boxdata.append(vals)
                positions.append(pos)
                labels.append(f"FY{int(yr)}\n{seg}")
                pos += 1
            pos += 1

        if len(boxdata) == 0:
            ax.set_title(f"{title}\n(No data)")
            ax.grid(True, axis="y", alpha=0.18)
            return

        bp = ax.boxplot(boxdata, positions=positions, widths=0.6, patch_artist=True, showfliers=True)

        seg_cycle = (segs_present[:2] if len(segs_present) >= 2 else segs_present)
        for i, box in enumerate(bp["boxes"]):
            seg = seg_cycle[i % len(seg_cycle)]
            box.set_facecolor(COLOR.get(seg, "#2ca02c"))
            box.set_alpha(0.45)
            box.set_edgecolor("#444444")

        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Fiscal Year / Segment")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=0, fontsize=8)
        ax.grid(True, axis="y", alpha=0.18)

    boxplot_by_year(ax_raw, df_ps_thr, "Raw Days to Close — Spread & Outliers Visible")
    boxplot_by_year(ax_trim, df_ps_thr[df_ps_thr["is_in_trim_band"]], "Trimmed Band Only — Central Mass Comparison")
    ax_raw.set_ylabel("Days to Close")

    fig.suptitle(f"Distribution Shape — Raw vs Trimmed | Deal Size: {size_cat}", fontsize=13)
    fig.text(
        0.5, 0.01,
        "Right panel uses only deals within [P30, Upper Mild IQR] per FY+segment (within this deal-size category).",
        ha="center",
        fontsize=9
    )

    plot4_path = save_fig(fig, f"{sanitize_filename(size_cat)}_04_boxplots_raw_vs_trimmed.png")

    # -----------------------------
    # Plot 5: Deal volume trend by FY + trim share
    # -----------------------------
    vol = (
        df_ps_thr.groupby([COL_YEAR, "_seg_norm"])
                .agg(
                    n_total=(COL_DAYS, "count"),
                    n_trim=("is_in_trim_band", "sum"),
                    n_fast=("is_fast_lt_p30", "sum"),
                    n_slow=("is_slow_gt_upper_mild", "sum"),
                )
                .reset_index()
    )

    fig = plt.figure(figsize=(10.8, 4.8))
    ax = plt.gca()

    for seg in segs_present:
        dseg = vol[vol["_seg_norm"] == seg].sort_values(COL_YEAR)
        if dseg.empty:
            continue
        ax.plot(dseg[COL_YEAR], dseg["n_total"], marker="o", linewidth=2.0,
                color=COLOR.get(seg, "#2ca02c"), label=f"{seg} — total deals")
        for _, row in dseg.iterrows():
            share = (row["n_trim"] / row["n_total"]) if row["n_total"] else np.nan
            share_txt = f"{share*100:.0f}%" if pd.notna(share) else "n/a"
            ax.annotate(f"trim {share_txt}", (row[COL_YEAR], row["n_total"]),
                        textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=8, color=COLOR.get(seg, "#2ca02c"))

    ax.set_title(f"Deal Volume by FY — with Trimmed-Band Share | Deal Size: {size_cat}", fontsize=13)
    ax.set_xlabel("Fiscal Year")
    ax.set_ylabel("Deal count")
    ax.set_xticks(years_sorted)
    ax.grid(True, alpha=0.20)
    ax.legend(loc="best", fontsize=9)

    ax.text(
        0.01, 0.02,
        "Median changes can be driven by cycle-time shifts OR by deal mix/volume. "
        "Trim share is a quick stability check.",
        transform=ax.transAxes,
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.90, edgecolor="#dddddd")
    )

    plot5_path = save_fig(fig, f"{sanitize_filename(size_cat)}_05_volume_trend_trim_share.png")

    # Insert charts into the per-category sheet
    ws_cat["A5"] = "Legend: dashed = P30 (too fast), dash-dot = Upper mild IQR (too slow) — per FY+segment within this deal-size category."
    insert_image(ws_cat, plot1_path, "A7")
    insert_image(ws_cat, plot2_path, "A33")
    insert_image(ws_cat, plot3_path, "A58")
    insert_image(ws_cat, plot4_path, "A83")
    insert_image(ws_cat, plot5_path, "A113")

# Close the PDF
pdf.close()

# -----------------------------
# 5) SAVE OUTPUT
# -----------------------------
wb.save(OUTPUT_FILE)

print(f"Done. Output saved as: {OUTPUT_FILE}")
print(f"Stats rows: {len(stats)}")
print(f"Charts inserted (PNGs) in Excel from folder: {img_dir}")
print(f"PDF report saved as: {pdf_path}")
print(f"Deal size categories used (ordered): {size_order}")