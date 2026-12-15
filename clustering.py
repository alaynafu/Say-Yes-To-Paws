"""
clustering.py: group the schools in our ranking lists into 4 types by their traits,
then compare each type's earnings with Northeastern's.

Uses data/scorecard_schools.csv and data/rankings_earnings.csv
(made by data/build_school_data.py and data/build_rankings_earnings.py).
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import AgglomerativeClustering

NEU_ID = 167358          # Northeastern University (Boston), its UNITID in the Scorecard
YEAR = 2024              # newest year with full data (the 2025 file is mostly empty)
EARN_YEAR = 2022         # newest year that has 10-year earnings

# load the data
here = os.path.dirname(os.path.abspath(__name__))
na = ['NULL', 'PrivacySuppressed', 'PS', 'NA']      #na label data on scorecard
all_years = pd.read_csv(os.path.join(here, 'data', 'scorecard_schools.csv'),
                        na_values=na, low_memory=False)

df = all_years[all_years['YEAR'] == YEAR].copy()

# leave out NEU's Oakland and Professional Programs campuses: we only want the main Boston campus
df = df[~df['INSTNM'].isin(['Northeastern University Oakland',
                            'Northeastern University Professional Programs'])]

# earnings come from a different year, so match them up by UNITID
earn = all_years[all_years['YEAR'] == EARN_YEAR].set_index('UNITID')['MD_EARN_WNE_P10']
df['EARNINGS'] = df['UNITID'].map(earn)

# CS and business earnings (5 years after graduating with that major)
majors = pd.read_csv(os.path.join(here, 'data', 'rankings_earnings.csv'))
df = df.merge(majors[['UNITID', 'EARN_CS', 'EARN_BUSINESS']], on='UNITID', how='left')

# features selection
# school traits only. Earnings are not used for clustering; we compare them afterwards.
features = ['ADM_RATE',       # admission rate
            'UGDS',           # number of undergrads
            'COSTT4_A',       # yearly cost of attendance
            'C150_4',         # 6-year graduation rate
            'RET_FT4',        # first-year retention rate
            'PCTPELL',        # share of students on Pell grants (lower income)
            'AVGFACSAL',      # average faculty salary (per month)
            'STUFACR',        # student-to-faculty ratio
            'GRAD_DEBT_MDN']  # median debt at graduation

df = df.dropna(subset=features).reset_index(drop=True)

df_features = df[features].copy()
df_features['UGDS'] = np.log(df_features['UGDS'])   # enrollment is very skewed (1,000 to 50,000)

scaler = MinMaxScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df_features), columns=features)

# clustering: 4 groups
model = AgglomerativeClustering(n_clusters=4, linkage='ward')
model.fit(df_scaled)
df['cluster'] = model.labels_.tolist()

# renumber the clusters by median earnings so 0 = lowest ... 3 = highest, every time
order = df.groupby('cluster')['EARNINGS'].median().sort_values().index.tolist()
df['cluster'] = df['cluster'].map({old: new for new, old in enumerate(order)})

names = ['Less selective\npublics', 'Flagship\npublics',
         'Less selective\nprivates', 'Elite privates\n(incl. Northeastern)']

# characteristics of each cluster: the median school in each group, plus how many schools
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
print(df.groupby('cluster')[features].median().round(2))
print(df.groupby('cluster').size())
print("Share of public schools:")
print((df['CONTROL'] == 1).groupby(df['cluster']).mean().round(2))

# results + graphs: one for overall, CS and business earnings
neu = df[df['UNITID'] == NEU_ID]
print("Northeastern is in cluster", neu['cluster'].values[0])

earnings = {'EARNINGS': 'Overall earnings (10 years after starting college)',
            'EARN_CS': 'CS earnings (5 years after graduating)',
            'EARN_BUSINESS': 'Business earnings (5 years after graduating)'}

for col, label in earnings.items():
    print(f"\n{label}, median by cluster:")
    print(df.groupby('cluster')[col].median())
    print("Northeastern:", neu[col].values[0])

    sns.boxplot(x='cluster', y=col, hue='cluster', data=df, palette='Set2', legend=False)
    plt.axhline(neu[col].values[0], color='red', linestyle='--', label='Northeastern')
    plt.xticks([0, 1, 2, 3], names)
    plt.xlabel("")
    plt.ylabel("Median earnings ($)")
    plt.title(label + " by cluster")
    plt.legend()
    plt.show()

# What to say:
# Overall:  Northeastern ($99k) beats the median of the other 3 groups ($74k, $85k, $90k),
#           and is slightly below its own group, the elite privates ($103k).
# CS:       Northeastern ($168k) is far above the other 3 groups ($114k, $134k, $132k),
#           and a bit below the elite privates ($182k). CS is a strength.
# Business: Northeastern ($112k) is only a little above the flagship publics and less
#           selective privates (both $106k), and well below the elite privates ($130k).
#           Business is Northeastern's weak spot compared with its peers.
