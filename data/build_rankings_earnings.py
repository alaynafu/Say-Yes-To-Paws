"""
build_rankings_earnings.py: make one small table with each school's rank in our
lists and its earnings for 12 majors, for knn.py.

INPUT
    - The ranking lists in this folder (top50programs.py, top50csprograms.py,
      top50businessprograms.py, top5coopprograms.py)
    - College_Scorecard_Raw_Data/FieldOfStudyData2122_2223_PP.csv
      (newest field-of-study file that has earnings filled in)

OUTPUT
    data/rankings_earnings.csv, one row per school:
        UNITID, OVERALL_RANK, CS_RANK, BUSINESS_RANK, COOP_RANK  (blank = not on that list)
        EARN_CS, EARN_BUSINESS, EARN_ENGINEERING, ...  (one column per major in MAJORS)
            median earnings 5 years after graduating with a bachelor's in that major
    A school with several programs in one major (e.g. mechanical and civil
    engineering) gets the median across them.

RUN
    python build_rankings_earnings.py      (about 30 seconds)
"""

import os

import pandas as pd

# reuse the name matching from build_school_data.py (same folder)
from build_school_data import RAW_DIR, find_unitids
from top50programs import top_50_schools
from top50csprograms import top_50_cs_programs
from top50businessprograms import top_50_business_schools
from top5coopprograms import top_coop_schools

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(HERE, "rankings_earnings.csv")
FIELD_FILE = os.path.join(RAW_DIR, "FieldOfStudyData2122_2223_PP.csv")
NA = ["NULL", "PrivacySuppressed", "PS", "NA"]

LISTS = {"OVERALL_RANK": top_50_schools,
         "CS_RANK": top_50_cs_programs,
         "BUSINESS_RANK": top_50_business_schools,
         "COOP_RANK": top_coop_schools}

# major -> start of its CIP code (the Scorecard's code for each field of study)
MAJORS = {"CS": "11",                  # computer and information sciences
          "BUSINESS": "52",
          "ENGINEERING": "14",
          "ECONOMICS": "4506",
          "POLISCI": "4510",            # political science and government
          "BIOLOGY": "26",
          "PSYCHOLOGY": "42",
          "MATH": "27",                 # mathematics and statistics
          "ENGLISH": "23",
          "HISTORY": "54",
          "COMMUNICATIONS": "09",
          "NURSING": "5138"}


def main():
    # ---------- ranks ----------
    merged_files = sorted(f for f in os.listdir(RAW_DIR)
                          if f.startswith("MERGED") and f.endswith("_PP.csv"))
    all_names = set()
    for ranking in LISTS.values():
        all_names.update(ranking.keys())
    unitids = find_unitids(all_names, os.path.join(RAW_DIR, merged_files[-1]))

    df = pd.DataFrame({"UNITID": sorted(set(int(u) for u in unitids.values()))})
    for column, ranking in LISTS.items():
        rank_by_id = {int(unitids[name]): rank for name, rank in ranking.items()}
        df[column] = df["UNITID"].map(rank_by_id)

    # ---------- earnings for each major ----------
    earn = pd.read_csv(FIELD_FILE, na_values=NA, low_memory=False,
                       dtype={"CIPCODE": str},
                       usecols=["UNITID", "CIPCODE", "CREDLEV", "EARN_MDN_5YR"])
    earn = earn[earn["CREDLEV"] == 3]                     # bachelor's degrees only
    for major, cip in MAJORS.items():
        programs = earn[earn["CIPCODE"].str.startswith(cip)]
        df[f"EARN_{major}"] = df["UNITID"].map(programs.groupby("UNITID")["EARN_MDN_5YR"].median())

    df.to_csv(OUTPUT, index=False)
    print(f"Wrote {os.path.basename(OUTPUT)}: {len(df)} schools")
    for major in MAJORS:
        print(f"  {major}: {df[f'EARN_{major}'].notna().sum()} schools with earnings")


if __name__ == "__main__":
    main()
