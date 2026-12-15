# Say-Yes-To-Paws

## Introduction

This project uses the U.S. Department of Education's College Scorecard data to compare graduate salaries at Northeastern and other top co-op schools against the top 50 schools overall, the top 50 computer science programs and the top 50 business programs. It looks at earnings after graduation, student debt, and how both change over time.

## How to Set Up

### 1. Install Python and the packages

You need Python 3.10 or newer (we used 3.13). Then install the three packages:

```bash
pip install pandas numpy matplotlib
```

### 2. Download the College Scorecard data

The raw data is about 4 GB, too large for GitHub, so it is not in this repo. Download the files yourself:

1. Go to <https://collegescorecard.ed.gov/data/>.
2. Download **All Data Files** (a zip file).
3. Unzip it.
4. Rename the unzipped folder to `College_Scorecard_Raw_Data_11022026` and move it into the root of this repo.

The repo should then look like this:

```
Say-Yes-To-Paws/
├── College_Scorecard_Raw_Data_11022026/   <- the folder you downloaded
│   ├── MERGED1996_97_PP.csv ... MERGED2025_26_PP.csv
│   ├── FieldOfStudyData1415_1516_PP.csv ... FieldOfStudyData2223_2324_PP.csv
│   ├── Most-Recent-Cohorts-Institution.csv
│   └── Most-Recent-Cohorts-Field-of-Study.csv
├── data/
└── salary_graphs/
```

`.gitignore` already ignores this folder, so it won't be committed by accident.

> **Note:** Our results use the Scorecard release from October 5, 2026. If you download a newer release, the numbers may be slightly different, and new files may need to be added to the file lists at the top of each script.

### 3. Run the scripts

Run each script from the repo root:

```bash
python salary_graphs/coop_salary_graphs.py       # Top 5 co-op schools vs. the ranked lists
python salary_graphs/cs_salary_graphs.py         # Top 50 computer science programs
python salary_graphs/business_salary_graphs.py   # Top 50 business programs
```

Each script prints its summary tables in the terminal, opens the graphs in a window, and saves every graph as a PNG in `salary_graphs/graphs/`. Each script takes a minute or two because the raw files are large.

To build a single CSV with every year's Scorecard data for just the schools in our rankings, run:

```bash
cd data
python build_school_data.py   # writes data/scorecard_schools.csv (about 2 minutes)
```

## Project Structure

| Path | What it is |
|---|---|
| `data/top50programs.py` | Top 50 schools overall (school name -> rank) |
| `data/top50csprograms.py` | Top 50 computer science programs |
| `data/top50businessprograms.py` | Top 50 business programs |
| `data/top5coopprograms.py` | The 5 co-op schools we compare |
| `data/build_school_data.py` | Collects every Scorecard row for the ranked schools into one CSV |
| `salary_graphs/coop_salary_graphs.py` | Compares the co-op schools to the ranked lists |
| `salary_graphs/cs_salary_graphs.py` | Earnings and debt for CS bachelor's degrees |
| `salary_graphs/business_salary_graphs.py` | Earnings and debt for business bachelor's degrees |
| `salary_graphs/graphs/` | Saved PNGs of every graph |

## Troubleshooting

- **`FileNotFoundError` for a Scorecard file:** Make sure the data folder is named exactly `College_Scorecard_Raw_Data_11022026` and is in the repo root, not inside `data/` or `salary_graphs/`.
- **`Not found in the Scorecard, add them to SCORECARD_NAMES`:** A school name in a ranking file doesn't match the Scorecard's official name. Add the mapping to `SCORECARD_NAMES` in `coop_salary_graphs.py` (for `build_school_data.py`, add it to `NAME_FIXES`).
