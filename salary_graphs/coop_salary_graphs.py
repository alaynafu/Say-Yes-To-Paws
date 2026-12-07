"""
The top 5 co-op schools vs. the ranked lists, using the College Scorecard files.

The comparison groups come from our hand-entered ranking files in data/:
    top5coopprograms.py       top_coop_schools          (the 5 co-op schools)
    top50programs.py          top_50_schools            (top 50 overall)
    top50csprograms.py        top_50_cs_programs        (top 50 computer science)
    top50businessprograms.py  top_50_business_schools   (top 50 business)

1. Snapshot table: earnings, cost, debt, admission and graduation rates for each
   co-op school (latest Scorecard data), next to the top 20 / top 50 averages
2. Mean earnings 10 years after entry, year by year: each co-op school vs. the
   overall top 20 / top 50 and all colleges (MERGED files)
3. CS and business bachelor's earnings: each co-op school vs. the CS top 20 / 50
   and business top 20 / 50 (FieldOfStudyData files)
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

# The repo root (one folder up from salary_graphs/) holds data/ and College_Scorecard_Raw_Data_11022026/
REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.append(REPO_ROOT)   # so Python can find the data/ folder from here

# Our ranking dictionaries, from the files in data/
from data.top5coopprograms import top_coop_schools as COOP
from data.top50programs import top_50_schools as OVERALL
from data.top50csprograms import top_50_cs_programs as CS
from data.top50businessprograms import top_50_business_schools as BUSINESS

# The raw College Scorecard files (4+ GB, kept out of git by .gitignore)
DATA_DIR = os.path.join(REPO_ROOT, "College_Scorecard_Raw_Data_11022026")


# Every graph is also saved here as a PNG each time the script runs
GRAPHS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graphs")


def save_graphs(prefix, names):
    """Save every open figure as graphs/<prefix>_<name>.png, in the order the figures were made."""
    os.makedirs(GRAPHS_DIR, exist_ok=True)
    for num, name in zip(plt.get_fignums(), names):
        path = os.path.join(GRAPHS_DIR, f"{prefix}_{name}.png")
        # bbox_inches="tight" keeps legends placed outside the plot from being cut off
        plt.figure(num).savefig(path, dpi=150, bbox_inches="tight")
        print("saved", path)

# The Scorecard uses these strings to mean "no data"
NA_VALUES = ["NULL", "PrivacySuppressed", "PS", "NA"]

# ---- MERGED files (whole school, every year) ----
# MN_EARN_WNE_P10 = mean earnings of students working and not enrolled, 10 yrs after entry
# COUNT_WNE_P10   = number of students that mean is based on (used for weighting)
EARN_COL = "MN_EARN_WNE_P10"
COUNT_COL = "COUNT_WNE_P10"

# ---- Field of Study files (one row per school + major + degree level) ----
# These only have MEDIAN earnings, measured after GRADUATING (not after entry).
YEARS_OUT = 5                                    # earnings in the 5th year after graduating
FOS_EARN_COL = f"EARN_MDN_{YEARS_OUT}YR"         # median earnings N years after graduating
FOS_COUNT_COL = f"EARN_COUNT_WNE_{YEARS_OUT}YR"  # grads that median is based on
BACHELORS = 3                                    # CREDLEV 3 = bachelor's degree

# CIP codes are the federal major codes. 11xx = Computer & Information Sciences,
# 52xx = Business, Management, Marketing (finance, accounting, marketing, ...)
MAJORS = {"Computer Science": "11", "Business": "52"}

LATEST_FILE = f"{DATA_DIR}/Most-Recent-Cohorts-Institution.csv"

# Scorecard file names, one per year
# MERGED files: MERGED1996_97_PP.csv ... MERGED2025_26_PP.csv  (year -> file)
MERGED_FILES = {year: f"{DATA_DIR}/MERGED{year}_{str(year + 1)[2:]}_PP.csv"
                for year in range(1996, 2026)}
# Field of study files: FieldOfStudyData1415_1516_PP.csv ... FieldOfStudyData2223_2324_PP.csv
FOS_FILES = {}
for year in range(2014, 2023):
    a, b, c = str(year)[2:], str(year + 1)[2:], str(year + 2)[2:]
    cohort = f"{a}{b}_{b}{c}"   # e.g. "1819_1920"
    FOS_FILES[cohort] = f"{DATA_DIR}/FieldOfStudyData{cohort}_PP.csv"

# Our ranking files use everyday names; the Scorecard uses official ones (INSTNM).
# Names not listed here already match after dropping "(MIT)"-style nicknames and
# turning en dashes into hyphens.
SCORECARD_NAMES = {
    "Columbia University": "Columbia University in the City of New York",
    "Washington University in St. Louis": "Washington University in St Louis",
    "University of California, Los Angeles (UCLA)": "University of California-Los Angeles",
    "University of California, Berkeley": "University of California-Berkeley",
    "University of California, San Diego": "University of California-San Diego",
    "University of California, Davis": "University of California-Davis",
    "University of California, Irvine": "University of California-Irvine",
    "University of Virginia": "University of Virginia-Main Campus",
    "Georgia Institute of Technology": "Georgia Institute of Technology-Main Campus",
    "University of Texas at Austin": "The University of Texas at Austin",
    "University of Washington": "University of Washington-Seattle Campus",
    "Purdue University": "Purdue University-Main Campus",
    "New Mexico Tech": "New Mexico Institute of Mining and Technology",
    "Penn State": "Pennsylvania State University-Main Campus",
    "Virginia Tech": "Virginia Polytechnic Institute and State University",
    "University of Michigan": "University of Michigan-Ann Arbor",
    "UNC Chapel Hill": "University of North Carolina at Chapel Hill",
    "University of Minnesota": "University of Minnesota-Twin Cities",
    "University of Pittsburgh": "University of Pittsburgh-Pittsburgh Campus",
    "Tulane University": "Tulane University of Louisiana",
    "Miami University (Ohio)": "Miami University-Oxford",
    "UMass Amherst": "University of Massachusetts-Amherst",
    "University of Tennessee": "The University of Tennessee-Knoxville",
    "University of Cincinnati": "University of Cincinnati-Main Campus",
}

# Columns for the snapshot table (latest Scorecard data, one row per school)
SNAPSHOT_COLS = {
    "MD_EARN_WNE_P6": "Median earnings 6 yrs after entry",
    "MD_EARN_WNE_P10": "Median earnings 10 yrs after entry",
    "MN_EARN_WNE_P10": "Mean earnings 10 yrs after entry",
    "NET_PRICE": "Avg net price (after aid)",
    "GRAD_DEBT_MDN": "Median debt at graduation",
    "ADM_RATE": "Admission rate",
    "C150_4": "Graduation rate (within 6 yrs)",
    "UGDS": "Undergrad enrollment",
}


# ============================== Loading data ==============================

def load_earnings(filename):
    """Read only the columns we need from one MERGED file and make them numeric."""
    df = pd.read_csv(filename, usecols=["UNITID", "OPEID6", "INSTNM", EARN_COL, COUNT_COL],
                     na_values=NA_VALUES, low_memory=False)
    df[EARN_COL] = pd.to_numeric(df[EARN_COL], errors="coerce")
    df[COUNT_COL] = pd.to_numeric(df[COUNT_COL], errors="coerce")
    return df


def dedupe_earnings(df):
    """
    Earnings are reported per OPEID (a financial-aid ID), not per campus, so
    branch campuses that share an OPEID get an identical copy of the same numbers.
    Keep one copy so the same graduates aren't counted twice. Only used for the
    all-colleges average: ranked schools are picked by UNITID before deduping, so a
    ranked school's row is never dropped in favor of a branch campus's copy.
    """
    has_data = df.dropna(subset=[EARN_COL, COUNT_COL])
    return has_data.drop_duplicates(subset=["OPEID6", EARN_COL, COUNT_COL])


def weighted_mean(df):
    """Mean salary weighted by how many graduates each row covers."""
    if df[COUNT_COL].sum() == 0:
        return None
    return (df[EARN_COL] * df[COUNT_COL]).sum() / df[COUNT_COL].sum()


def load_fos(filename):
    """Read one FieldOfStudyData file: bachelor's degrees in CS or business only."""
    df = pd.read_csv(filename,
                     usecols=["UNITID", "OPEID6", "INSTNM", "CIPCODE", "CIPDESC", "CREDLEV",
                              FOS_EARN_COL, FOS_COUNT_COL],
                     na_values=NA_VALUES, dtype={"CIPCODE": str}, low_memory=False)
    df[FOS_EARN_COL] = pd.to_numeric(df[FOS_EARN_COL], errors="coerce")
    df[FOS_COUNT_COL] = pd.to_numeric(df[FOS_COUNT_COL], errors="coerce")

    df = df[df["CREDLEV"] == BACHELORS].copy()
    df["MAJOR"] = None
    for major, prefix in MAJORS.items():
        df.loc[df["CIPCODE"].str.startswith(prefix, na=False), "MAJOR"] = major
    return df.dropna(subset=["MAJOR", FOS_EARN_COL, FOS_COUNT_COL])


def dedupe_fos(df):
    """Same issue as MERGED: campuses sharing an OPEID get copies of the same numbers."""
    return df.drop_duplicates(subset=["OPEID6", "CIPCODE", FOS_EARN_COL, FOS_COUNT_COL])


def fos_weighted_avg(df):
    """Average of program medians, weighted by # of grads in each program."""
    if len(df) == 0:
        return None
    return (df[FOS_EARN_COL] * df[FOS_COUNT_COL]).sum() / df[FOS_COUNT_COL].sum()


# ============================== Matching schools ==============================

def scorecard_name(name):
    """Turn a name from our ranking files into the Scorecard's INSTNM."""
    if name in SCORECARD_NAMES:
        return SCORECARD_NAMES[name]
    name = name.replace("–", "-")      # en dash -> hyphen
    return name.split(" (")[0].strip()      # drop "(MIT)", "(NYU)", ...


def to_unitids(ranking, latest):
    """{school name: rank} -> {UNITID: (rank, name)}. Stops if a name isn't found."""
    lookup = dict(zip(latest["INSTNM"], latest["UNITID"]))
    ids, missing = {}, []
    for name, rank in ranking.items():
        official = scorecard_name(name)
        if official in lookup:
            ids[lookup[official]] = (rank, name)
        else:
            missing.append(name)
    if missing:
        raise ValueError(f"Not found in the Scorecard, add them to SCORECARD_NAMES: {missing}")
    return ids


def top_ids(ids, n):
    """UNITIDs ranked n or better."""
    return [uid for uid, (rank, _) in ids.items() if rank <= n]


def load_latest():
    """Most recent Scorecard institution data, with the columns for the snapshot."""
    df = pd.read_csv(LATEST_FILE,
                     usecols=["UNITID", "INSTNM", "NPT4_PUB", "NPT4_PRIV"]
                     + [c for c in SNAPSHOT_COLS if c != "NET_PRICE"],
                     na_values=NA_VALUES, low_memory=False)
    # Public schools report net price in NPT4_PUB, private ones in NPT4_PRIV
    df["NET_PRICE"] = df["NPT4_PUB"].fillna(df["NPT4_PRIV"])
    return df


def snapshot(latest, coop_ids, overall_ids, cs_ids, biz_ids):
    """One row per co-op school, plus top 20 / top 50 overall averages for comparison."""
    rows = []
    for uid, (coop_rank, name) in coop_ids.items():
        school = latest[latest["UNITID"] == uid].iloc[0]
        row = {"School": name, "Co-op rank": coop_rank,
               "Overall rank": overall_ids.get(uid, (None,))[0],
               "CS rank": cs_ids.get(uid, (None,))[0],
               "Business rank": biz_ids.get(uid, (None,))[0]}
        row.update({label: school[col] for col, label in SNAPSHOT_COLS.items()})
        rows.append(row)

    # Simple (unweighted) average across the schools in each group
    for label, ids in [("Top 20 overall (avg)", top_ids(overall_ids, 20)),
                       ("Top 50 overall (avg)", top_ids(overall_ids, 50))]:
        group = latest[latest["UNITID"].isin(ids)]
        row = {"School": label}
        row.update({lab: group[col].mean() for col, lab in SNAPSHOT_COLS.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def earnings_by_year(coop_ids, overall_ids):
    """Mean earnings 10 yrs after entry, every MERGED year: each co-op school + benchmarks."""
    rows = []
    for year, f in MERGED_FILES.items():
        df = load_earnings(f)
        has_data = df.dropna(subset=[EARN_COL, COUNT_COL])
        if len(has_data) == 0:   # most early years have no earnings data
            continue
        row = {"YEAR": year}
        for uid, (_, name) in coop_ids.items():
            school = has_data[has_data["UNITID"] == uid]
            row[name] = school[EARN_COL].iloc[0] if len(school) else None
        # Ranked schools are picked by UNITID before deduping (see dedupe_earnings)
        row["Top 20 overall"] = weighted_mean(has_data[has_data["UNITID"].isin(top_ids(overall_ids, 20))])
        row["Top 50 overall"] = weighted_mean(has_data[has_data["UNITID"].isin(top_ids(overall_ids, 50))])
        row["All colleges"] = weighted_mean(dedupe_earnings(df))
        rows.append(row)
    return pd.DataFrame(rows)


def earnings_by_major(coop_ids, cs_ids, biz_ids):
    """
    CS and business bachelor's earnings per cohort: each co-op school vs. the
    matching ranked list (CS list for CS, business list for business).
    """
    ranked = {"Computer Science": cs_ids, "Business": biz_ids}
    rows = []
    for cohort, f in FOS_FILES.items():
        df = load_fos(f)
        if len(df) == 0:   # 6 of the 9 files have no earnings data
            continue
        for major in MAJORS:
            m = df[df["MAJOR"] == major]
            row = {"COHORT": cohort, "MAJOR": major}
            for uid, (_, name) in coop_ids.items():
                row[name] = fos_weighted_avg(m[m["UNITID"] == uid])
            ids = ranked[major]
            row["Top 20 in major"] = fos_weighted_avg(m[m["UNITID"].isin(top_ids(ids, 20))])
            row["Top 50 in major"] = fos_weighted_avg(m[m["UNITID"].isin(top_ids(ids, 50))])
            row["All colleges"] = fos_weighted_avg(dedupe_fos(m))
            rows.append(row)
    return pd.DataFrame(rows)


def entry_label(year):
    """
    MERGED file year -> the two classes that STARTED college, e.g. 2014 -> '2003-04 &\n2004-05'.

    Per the Scorecard's Institution_Cohort_Map, MN_EARN_WNE_P10 in MERGED file Y is
    for students who entered in Y - 11 and Y - 10, with pay measured in Y and Y + 1.
    """
    start = year - 11
    return f"{start}-{str(start + 1)[2:]} &\n{start + 1}-{str(start + 2)[2:]}"


def grad_label(cohort):
    """
    Field of Study file name -> the two classes that GRADUATED, e.g. '2122_2223' -> '2016-17 &\n2017-18'.

    Per the Scorecard's FieldOfStudy_Cohort_Map, a file starting in year Y reports
    earnings YEARS_OUT years after graduating for classes that graduated starting in
    Y - YEARS_OUT (pay measured in Y + 1 and Y + 2).
    """
    start = 2000 + int(cohort[:2]) - YEARS_OUT
    return f"{start}-{str(start + 1)[2:]} &\n{start + 1}-{str(start + 2)[2:]}"


def plot_lines(ax, df, x, coop_names, benchmarks):
    """Solid lines for co-op schools, dashed black/gray lines for the benchmarks."""
    for name in coop_names:
        ax.plot(df[x], df[name], marker="o", label=name)
    for name, color in zip(benchmarks, ["black", "dimgray", "darkgray"]):
        ax.plot(df[x], df[name], linestyle="--", linewidth=2, color=color, label=name)
    ax.grid(alpha=0.3)


def main():
    latest = load_latest()
    coop_ids = to_unitids(COOP, latest)
    overall_ids = to_unitids(OVERALL, latest)
    cs_ids = to_unitids(CS, latest)
    biz_ids = to_unitids(BUSINESS, latest)
    coop_names = [name for _, name in coop_ids.values()]

    # ---- 1. Snapshot ----
    table = snapshot(latest, coop_ids, overall_ids, cs_ids, biz_ids)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(table.round(2).to_string(index=False))

    # ---- 2. Earnings 10 years after entry, by year ----
    by_year = earnings_by_year(coop_ids, overall_ids)
    print(by_year.round(0).to_string(index=False))

    fig, ax = plt.subplots(figsize=(12, 6))
    by_year["ENTERED"] = [entry_label(y) for y in by_year["YEAR"]]
    plot_lines(ax, by_year, "ENTERED", coop_names, ["Top 20 overall", "Top 50 overall", "All colleges"])
    ax.set_title("Mean earnings 10 years after entry: top 5 co-op schools vs. top-ranked schools")
    ax.set_xlabel("Classes that started college (pay measured 10 years later)")
    ax.set_ylabel("Mean earnings ($)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))   # outside the plot
    fig.tight_layout()

    # ---- 3. CS and business, by major ----
    by_major = earnings_by_major(coop_ids, cs_ids, biz_ids)
    print(by_major.round(0).to_string(index=False))
    by_major["GRADUATED"] = [grad_label(c) for c in by_major["COHORT"]]

    fig, axes = plt.subplots(1, len(MAJORS), figsize=(15, 6), sharey=True)
    for ax, major in zip(axes, MAJORS):
        plot_lines(ax, by_major[by_major["MAJOR"] == major], "GRADUATED", coop_names,
                   ["Top 20 in major", "Top 50 in major", "All colleges"])
        ax.set_title(f"{major} bachelor's")
        ax.set_xlabel("Graduating classes")
    axes[0].set_ylabel(f"Median earnings {YEARS_OUT} yrs after graduating ($)")
    axes[-1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))   # outside the plot
    fig.suptitle(f"Top 5 co-op schools: earnings {YEARS_OUT} years after graduating, by major\n"
                 "(grad-weighted average of program medians)")
    fig.tight_layout()

    save_graphs("coop", ["earnings_10yr_after_entry", "earnings_by_major"])
    plt.show()


if __name__ == "__main__":
    main()
