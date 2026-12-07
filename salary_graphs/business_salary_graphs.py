"""
The top 50 business programs, using the College Scorecard Field of Study files.

Same format as coop_salary_graphs.py, but every number here is for BUSINESS
bachelor's degrees only (CIP codes 52xx: business admin, finance, accounting,
marketing, ...), not the whole school. The ranking comes from
data/top50businessprograms.py (top_50_business_schools).

Every graph compares four groups: the top 20 business programs, the top 50
business programs, Northeastern (business rank 20), and all colleges.

All numbers come from the newest Scorecard data in College_Scorecard_Raw_Data_11022026 (release
2026-10-05). Every earnings number in the newest data was measured in 2022-2023 (in 2024
dollars), so each "years after graduating" figure is a DIFFERENT graduating class:
    1 yr = classes of 2020-21 & 2021-22    4 yrs = classes of 2017-18 & 2018-19
    5 yrs = classes of 2016-17 & 2017-18   7 yrs = classes of 2014-15 & 2015-16
Debt is for the classes of 2022-23 & 2023-24. (Source: Scorecard data dictionary,
FieldOfStudy_Cohort_Map sheet.) FieldOfStudyData2223_2324 has no earnings yet.

1. Snapshot table: business earnings 1 / 4 / 5 / 7 years after graduating, business
   debt, and debt-to-earnings for each school, plus top 20 / top 50 / all-college averages
2. Earnings growth: median business earnings 1, 4, 5 and 7 years after graduating,
   top 20 vs. top 50 vs. Northeastern vs. all colleges
3. Bar chart: every school's business earnings 5 years after graduating, best to worst
4. Scatter: business rank vs. earnings 5 years after graduating, with a trend line
5. Scatter: business debt vs. earnings 5 years after graduating (payoff)
6. Over time: business earnings 1 and 5 years after graduating, by graduating class

How a school gets ONE business number: each business sub-major (finance,
accounting, ...) has its own median, so we average those medians, weighted by how
many grads each one covers (same method as fos_weighted_avg in coop_salary_graphs.py).
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# The repo root (one folder up from salary_graphs/) holds data/
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# Reuse the name matching and file lists from the co-op script
from coop_salary_graphs import (DATA_DIR, NA_VALUES, BACHELORS,
                                load_latest, to_unitids, top_ids, FOS_FILES, save_graphs)
from data.top50businessprograms import top_50_business_schools as BUSINESS

FOS_LATEST_FILE = f"{DATA_DIR}/Most-Recent-Cohorts-Field-of-Study.csv"

BUSINESS_CIP = "52"    # CIP 52xx = Business, Management, Marketing
NEU_UNITID = 167358    # Northeastern University (Boston)

# Years after graduating that the Field of Study files report earnings for
YEARS_OUT = [1, 4, 5, 7]
MAIN_YEARS = 5         # the horizon used for the bar chart and scatter plots

# Program-level debt: median federal loan debt of the program's grads
DEBT_COL = "DEBT_ALL_STGP_EVAL_MDN"
DEBT_COUNT_COL = "DEBT_ALL_STGP_EVAL_N"

# Comparison groups by business rank: (label, worst rank included, color)
# The groups overlap: the top 50 includes the top 20.
GROUPS = [("Top 20", 20, "tab:blue"),
          ("Top 50", 50, "tab:orange")]
NEU_COLOR = "red"
ALL_COLOR = "black"

# In the bar chart and scatter plots each school is one dot/bar, so there the
# colors are: top 20 = blue, the rest of the top 50 (ranks 21-50) = orange.
REST_LABEL = "Top 21-50"

# The Most-Recent file has earnings for the same classes as the 2122_2223 file,
# with some numbers revised, so it replaces that file in the over-time graph.
LATEST_COHORT = "2122_2223"


def earn_col(years):
    return f"EARN_MDN_{years}YR"


def count_col(years):
    return f"EARN_COUNT_WNE_{years}YR"


def school_color(rank):
    """Top 20 = blue, ranks 21-50 = orange."""
    return GROUPS[0][2] if rank <= 20 else GROUPS[1][2]


def cohort_label(cohort, years_out):
    """
    The two graduating classes behind one earnings number, e.g.
    ('2122_2223', 5) -> '2016-17 &\n2017-18'.

    The file name is NOT the graduating class. Per the Scorecard's
    FieldOfStudy_Cohort_Map, a file starting in year Y reports earnings
    N years after graduating for the classes that graduated starting in Y - N
    (pay measured in Y + 1 and Y + 2).
    """
    start = 2000 + int(cohort[:2]) - years_out
    return (f"{start}-{str(start + 1)[2:]} &\n"
            f"{start + 1}-{str(start + 2)[2:]}")


def load_business(filename, years_out):
    """
    Read one Field of Study file: business bachelor's programs only, with the
    earnings columns for each horizon in years_out that the file has.
    """
    header = pd.read_csv(filename, nrows=0).columns
    wanted = [c for y in years_out for c in (earn_col(y), count_col(y))]
    wanted += [DEBT_COL, DEBT_COUNT_COL, "IPEDSCOUNT2"]   # IPEDSCOUNT2 = grads per year
    cols = ["UNITID", "OPEID6", "INSTNM", "CIPCODE", "CREDLEV"] + [c for c in wanted if c in header]
    df = pd.read_csv(filename, usecols=cols, na_values=NA_VALUES,
                     dtype={"CIPCODE": str}, low_memory=False)
    for c in wanted:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    return df[(df["CREDLEV"] == BACHELORS)
              & df["CIPCODE"].str.startswith(BUSINESS_CIP, na=False)].copy()


def weighted(df, value_col, weight_col):
    """Average of value_col, weighted by weight_col, over rows that have both."""
    d = df.dropna(subset=[value_col, weight_col])
    if d[weight_col].sum() == 0:
        return None
    return (d[value_col] * d[weight_col]).sum() / d[weight_col].sum()


def dedupe(df, years):
    """
    Campuses that share an OPEID get copies of the same program numbers (see
    dedupe_earnings in coop_salary_graphs.py). Keep one copy, for the all-colleges average only.
    """
    d = df.dropna(subset=[earn_col(years), count_col(years)])
    return d.drop_duplicates(subset=["OPEID6", "CIPCODE", earn_col(years), count_col(years)])


def school_table(fos, biz_ids, latest):
    """One row per ranked school: business earnings at each horizon, debt, school info."""
    rows = []
    for uid, (rank, name) in sorted(biz_ids.items(), key=lambda kv: kv[1][0]):
        programs = fos[fos["UNITID"] == uid]
        school = latest[latest["UNITID"] == uid].iloc[0]
        row = {"School": name, "Business rank": rank,
               "Group": "Top 20" if rank <= 20 else "Top 50",
               "Business grads (yearly)": programs["IPEDSCOUNT2"].sum()}
        for y in YEARS_OUT:
            row[f"{y} yr"] = weighted(programs, earn_col(y), count_col(y))
        row["Business debt"] = weighted(programs, DEBT_COL, DEBT_COUNT_COL)
        row["Net price"] = school["NET_PRICE"]
        row["Admission rate"] = school["ADM_RATE"]
        rows.append(row)
    table = pd.DataFrame(rows)
    # Debt-to-earnings: years of pre-tax pay to equal the debt (lower is better)
    table["Debt / earnings"] = table["Business debt"] / table[f"{MAIN_YEARS} yr"]
    return table


def group_rows(fos, table, biz_ids):
    """
    Benchmarks for the snapshot and growth graph: top 20, top 50, and all colleges.
    Earnings are grad-weighted over every program in the group.
    """
    rows = []
    for label, n, _ in GROUPS:
        ids = top_ids(biz_ids, n)
        programs = fos[fos["UNITID"].isin(ids)]
        row = {"School": f"{label} (avg)"}
        for y in YEARS_OUT:
            row[f"{y} yr"] = weighted(programs, earn_col(y), count_col(y))
        row["Business debt"] = weighted(programs, DEBT_COL, DEBT_COUNT_COL)
        members = table[table["School"].isin([biz_ids[i][1] for i in ids])]
        row["Net price"] = members["Net price"].mean()
        row["Admission rate"] = members["Admission rate"].mean()
        rows.append(row)

    row = {"School": "All colleges (avg)"}
    for y in YEARS_OUT:
        row[f"{y} yr"] = weighted(dedupe(fos, y), earn_col(y), count_col(y))
    row["Business debt"] = weighted(fos.drop_duplicates(subset=["OPEID6", "CIPCODE", DEBT_COL]),
                                    DEBT_COL, DEBT_COUNT_COL)
    rows.append(row)

    groups_df = pd.DataFrame(rows)
    groups_df["Debt / earnings"] = groups_df["Business debt"] / groups_df[f"{MAIN_YEARS} yr"]
    return groups_df


def earnings_by_cohort(biz_ids, years_list=(1, 5)):
    """Business earnings per Field of Study file (one point per file), groups vs. all."""
    files = dict(FOS_FILES)
    files[LATEST_COHORT] = FOS_LATEST_FILE   # newest revision of the 2122_2223 numbers
    rows = []
    for cohort, f in files.items():
        fos = load_business(f, years_list)
        for y in years_list:
            if fos[earn_col(y)].notna().sum() == 0:   # most files have no earnings
                continue
            row = {"COHORT": cohort, "YEARS_OUT": y}
            for label, n, _ in GROUPS:
                ids = top_ids(biz_ids, n)
                row[label] = weighted(fos[fos["UNITID"].isin(ids)], earn_col(y), count_col(y))
            row["Northeastern"] = weighted(fos[fos["UNITID"] == NEU_UNITID], earn_col(y), count_col(y))
            row["All colleges"] = weighted(dedupe(fos, y), earn_col(y), count_col(y))
            rows.append(row)
    return pd.DataFrame(rows)


# ============================== Graphs ==============================

def plot_growth(groups, table):
    """Graph 2: earnings 1 -> 7 years after graduating: top 20, top 50, NEU, all colleges."""
    fig, ax = plt.subplots(figsize=(10, 6))
    year_cols = [f"{y} yr" for y in YEARS_OUT]
    for label, _, color in GROUPS:
        g = groups[groups["School"] == f"{label} (avg)"].iloc[0]
        ax.plot(YEARS_OUT, g[year_cols].astype(float), marker="o", color=color,
                linewidth=2, label=f"{label} business programs")
    neu = table[table["School"] == "Northeastern University"].iloc[0]
    ax.plot(YEARS_OUT, neu[year_cols].astype(float), marker="o", color=NEU_COLOR,
            linewidth=2.5, label="Northeastern University")
    allc = groups[groups["School"] == "All colleges (avg)"].iloc[0]
    ax.plot(YEARS_OUT, allc[year_cols].astype(float), marker="o", color=ALL_COLOR,
            linestyle="--", linewidth=2, label="All colleges")
    ax.set_xticks(YEARS_OUT)
    ax.set_xlabel("Years after graduating")
    ax.set_ylabel("Median earnings ($)")
    ax.set_title("Business bachelor's: earnings 1-7 years after graduating\n"
                 "(each point is a different graduating class, all paid in 2022-23; "
                 "grad-weighted average of program medians)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()


def plot_ranked_bars(table, groups):
    """Graph 3: every school's earnings 5 yrs out, sorted, colored by group."""
    col = f"{MAIN_YEARS} yr"
    t = table.dropna(subset=[col]).sort_values(col)
    colors = [NEU_COLOR if s == "Northeastern University" else school_color(r)
              for s, r in zip(t["School"], t["Business rank"])]
    labels = [f"{s} (#{r})" for s, r in zip(t["School"], t["Business rank"])]

    fig, ax = plt.subplots(figsize=(10, 13))
    ax.barh(labels, t[col], color=colors)
    allc = groups.loc[groups["School"] == "All colleges (avg)", col].iloc[0]
    ax.axvline(allc, color=ALL_COLOR, linestyle="--", label=f"All colleges (${allc:,.0f})")
    # Legend entries for the colors
    ax.barh([labels[0]], [0], color=GROUPS[0][2], label="Top 20")
    ax.barh([labels[0]], [0], color=GROUPS[1][2], label=REST_LABEL)
    ax.barh([labels[0]], [0], color=NEU_COLOR, label="Northeastern")
    ax.set_xlabel(f"Median business earnings {MAIN_YEARS} years after graduating ($)")
    ax.set_title(f"Top 50 business programs: earnings {MAIN_YEARS} years after graduating")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()


def plot_rank_vs_earnings(table):
    """Graph 4: does a better business rank mean higher pay?"""
    col = f"{MAIN_YEARS} yr"
    t = table.dropna(subset=[col])
    fig, ax = plt.subplots(figsize=(10, 6))
    top20 = t[t["Business rank"] <= 20]
    rest = t[t["Business rank"] > 20]
    ax.scatter(top20["Business rank"], top20[col], color=GROUPS[0][2], s=50, label="Top 20")
    ax.scatter(rest["Business rank"], rest[col], color=GROUPS[1][2], s=50, label=REST_LABEL)

    # Straight-line trend (numpy least squares) and correlation
    slope, intercept = np.polyfit(t["Business rank"], t[col], 1)
    xs = np.array([1, 50])
    r = t["Business rank"].corr(t[col])
    ax.plot(xs, slope * xs + intercept, color=ALL_COLOR, linestyle="--",
            label=f"Trend: {slope:,.0f} $ per rank   (r = {r:.2f})")

    neu = t[t["School"] == "Northeastern University"].iloc[0]
    ax.scatter(neu["Business rank"], neu[col], color=NEU_COLOR, s=120, zorder=3,
               label="Northeastern")
    ax.annotate("Northeastern", (neu["Business rank"], neu[col]),
                textcoords="offset points", xytext=(-30, -22), color=NEU_COLOR)
    # Label the 3 highest earners too
    for _, row in t.nlargest(3, col).iterrows():
        ax.annotate(row["School"], (row["Business rank"], row[col]),
                    textcoords="offset points", xytext=(6, -12), fontsize=8)

    ax.set_xlabel("Business program rank (1 = best)")
    ax.set_ylabel(f"Median earnings {MAIN_YEARS} yrs after graduating ($)")
    ax.set_title(f"Business rank vs. earnings {MAIN_YEARS} years after graduating")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()


def plot_debt_vs_earnings(table):
    """Graph 5: what grads borrow vs. what they earn (top-left = best payoff)."""
    col = f"{MAIN_YEARS} yr"
    t = table.dropna(subset=[col, "Business debt"])
    fig, ax = plt.subplots(figsize=(10, 6))
    top20 = t[t["Business rank"] <= 20]
    rest = t[t["Business rank"] > 20]
    ax.scatter(top20["Business debt"], top20[col], color=GROUPS[0][2], s=50, label="Top 20")
    ax.scatter(rest["Business debt"], rest[col], color=GROUPS[1][2], s=50, label=REST_LABEL)
    neu = t[t["School"] == "Northeastern University"].iloc[0]
    ax.scatter(neu["Business debt"], neu[col], color=NEU_COLOR, s=120, zorder=3,
               label="Northeastern")
    ax.annotate("Northeastern", (neu["Business debt"], neu[col]),
                textcoords="offset points", xytext=(8, 8), color=NEU_COLOR)
    ax.set_xlabel("Median federal loan debt of business grads ($)")
    ax.set_ylabel(f"Median earnings {MAIN_YEARS} yrs after graduating ($)")
    ax.set_title("Business programs: debt vs. earnings")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()


def plot_by_cohort(by_cohort):
    """Graph 6: one panel per horizon, earnings by graduating classes."""
    horizons = sorted(by_cohort["YEARS_OUT"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(14, 6))
    axes = np.atleast_1d(axes)
    for ax, y in zip(axes, horizons):
        d = by_cohort[by_cohort["YEARS_OUT"] == y]
        x = [cohort_label(c, y) for c in d["COHORT"]]
        for label, _, color in GROUPS:
            ax.plot(x, d[label], marker="o", color=color, linewidth=2, label=label)
        ax.plot(x, d["Northeastern"], marker="o", color=NEU_COLOR,
                linewidth=2.5, label="Northeastern")
        ax.plot(x, d["All colleges"], marker="o", color=ALL_COLOR,
                linestyle="--", linewidth=2, label="All colleges")
        ax.set_title(f"{y} year{'s' if y > 1 else ''} after graduating")
        ax.set_xlabel("Graduating classes")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Median business earnings ($)")
    axes[-1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))   # outside the plot
    fig.suptitle("Business bachelor's earnings over time: top 20 vs. top 50 vs. Northeastern")
    fig.tight_layout()


def main():
    latest = load_latest()
    biz_ids = to_unitids(BUSINESS, latest)
    fos = load_business(FOS_LATEST_FILE, YEARS_OUT)

    # ---- 1. Snapshot ----
    table = school_table(fos, biz_ids, latest)
    groups = group_rows(fos, table, biz_ids)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(pd.concat([table, groups]).round(2).to_string(index=False))

    # ---- 2-5. Graphs from the most recent data ----
    plot_growth(groups, table)
    plot_ranked_bars(table, groups)
    plot_rank_vs_earnings(table)
    plot_debt_vs_earnings(table)

    # ---- 6. Over time ----
    by_cohort = earnings_by_cohort(biz_ids)
    print(by_cohort.round(0).to_string(index=False))
    plot_by_cohort(by_cohort)

    save_graphs("business", ["earnings_growth", "ranked_bars", "rank_vs_earnings",
                         "debt_vs_earnings", "over_time"])
    plt.show()


if __name__ == "__main__":
    main()
