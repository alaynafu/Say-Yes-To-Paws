"""
knn.py: KNN classifier that says YES or NO to "should this student go to this school?"

Decision rule (what the model learns): VALUE.
    payback = 4 years of net price for the student's family income
              / yearly earnings 5 years after graduating in the student's major
    YES if the payback is at or below the median for families in the SAME income
    bracket (the degree pays for itself faster than half the options a family like
    yours has). Comparing within a bracket matters: rich families pay far more
    everywhere, so one cutoff for everyone would say NO to almost all of them.

Training and test data: real College Scorecard numbers. Each row is one
(school, family income bracket, major) combination from our ranking lists.

To use: edit user_data below, then run. Results are printed and saved to
knn_recommendations.csv.

Uses data/scorecard_schools.csv and data/rankings_earnings.csv
(made by data/build_school_data.py and data/build_rankings_earnings.py).
"""

import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score

# ---------- user input: edit this ----------
# school: the school's name as the Scorecard writes it (the script lists close matches if it can't find it)
# major: CS, BUSINESS, ENGINEERING, ECONOMICS, POLISCI, BIOLOGY, PSYCHOLOGY,
#        MATH, ENGLISH, HISTORY, COMMUNICATIONS, NURSING
user_data = {
    'stud1': {'SAT': 1450, 'family_income': 250000, 'major': 'CS', 'school': 'Northeastern University'},
    'stud2': {'SAT': 1450, 'family_income': 250000, 'major': 'BUSINESS', 'school': 'Northeastern University'},
    'stud3': {'SAT': 1380, 'family_income': 60000, 'major': 'BUSINESS', 'school': 'Boston University'},
    'stud4': {'SAT': 1520, 'family_income': 120000, 'major': 'ENGINEERING', 'school': 'Georgia Institute of Technology-Main Campus'},
}

YEAR = 2024        # newest year with full school data
OUTPUT = 'knn_recommendations.csv'

# family income brackets the Scorecard reports net price for (NPT41 ... NPT45)
BRACKETS = {1: (0, 30000), 2: (30001, 48000), 3: (48001, 75000),
            4: (75001, 110000), 5: (110001, float('inf'))}


def income_bracket(income):
    """Return the Scorecard income bracket (1-5) for a family income in dollars."""
    for bracket, (low, high) in BRACKETS.items():
        if low <= income <= high:
            return bracket
    return 1      # negative income -> lowest bracket


def net_price(school, bracket):
    """Average yearly net price at this school for a family in this income bracket.
    Public schools report in-state price (NPT4x_PUB), private schools NPT4x_PRIV."""
    if school['CONTROL'] == 1:
        return school[f'NPT4{bracket}_PUB']
    return school[f'NPT4{bracket}_PRIV']


# ---------- load the data ----------
here = os.path.dirname(os.path.abspath(__file__))
na = ['NULL', 'PrivacySuppressed', 'PS', 'NA']
all_years = pd.read_csv(os.path.join(here, 'data', 'scorecard_schools.csv'),
                        na_values=na, low_memory=False)
schools = all_years[all_years['YEAR'] == YEAR]
schools = schools[~schools['INSTNM'].isin(['Northeastern University Oakland',
                                           'Northeastern University Professional Programs'])]
ranks = pd.read_csv(os.path.join(here, 'data', 'rankings_earnings.csv'))
schools = schools.merge(ranks, on='UNITID', how='left').set_index('INSTNM')

majors = [c[len('EARN_'):] for c in ranks.columns if c.startswith('EARN_')]

# ---------- build the training/test data ----------
# one row per (school, income bracket, major), using that school's real net price
# for that bracket and real earnings for that major
rows = []
for name, school in schools.iterrows():
    for bracket in BRACKETS:
        for major in majors:
            rows.append({'school': name, 'bracket': bracket, 'major': major,
                         'NET_PRICE': net_price(school, bracket),
                         'EARNINGS': school[f'EARN_{major}']})

data = pd.DataFrame(rows).dropna()      # drop combos the Scorecard has no numbers for
data['PAYBACK'] = 4 * data['NET_PRICE'] / data['EARNINGS']

# cutoff = median payback within each income bracket
cutoffs = data.groupby('bracket')['PAYBACK'].median()
data['GO'] = (data['PAYBACK'] <= data['bracket'].map(cutoffs)).astype(int)    # 1 = YES, 0 = NO
print(f"{len(data)} school/income/major combinations")
for bracket, cut in cutoffs.items():
    low, high = BRACKETS[bracket]
    print(f"  income ${low:,}-{high:,}: YES if 4 years of net price <= {cut:.2f} years of salary")

# bracket is a feature too: the same price/earnings can be a YES for one income and a NO for another
features = ['bracket', 'NET_PRICE', 'EARNINGS']

# 80% train, 20% test (stratify keeps the same YES/NO mix in both)
train, test = train_test_split(data, test_size=0.2, random_state=42, stratify=data['GO'])
X_train, y_train = train[features].values, train['GO'].values
X_test, y_test = test[features].values, test['GO'].values

# ---------- pick k with 5-fold cross-validation on the training data ----------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
k_scores = []
for k in range(3, 22, 2):            # odd k so votes can't tie; k=1 would just copy the single closest option
    fold_acc = []
    for tr_idx, val_idx in kf.split(X_train):
        scaler = MinMaxScaler()
        X_tr = scaler.fit_transform(X_train[tr_idx])
        X_val = scaler.transform(X_train[val_idx])
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_tr, y_train[tr_idx])
        fold_acc.append((knn.predict(X_val) == y_train[val_idx]).mean())
    k_scores.append({'k': k, 'accuracy': sum(fold_acc) / len(fold_acc)})

k_scores = pd.DataFrame(k_scores)
best_k = int(k_scores.loc[k_scores['accuracy'].idxmax(), 'k'])
print(f"Best k: {best_k}")

# ---------- final model + test set ----------
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

print("\nPerformance on Test Set:")
print(f"Accuracy: {(y_pred == y_test).mean():.3f}")
print(f"F1 score: {f1_score(y_test, y_pred):.3f}")

# ---------- answer each student ----------
results = []
for student, info in user_data.items():
    major = info['major'].upper()
    school_name = info['school']

    # find the school (ignoring capital letters)
    match = [n for n in schools.index if n.lower() == school_name.lower()]
    if not match:
        close = [n for n in schools.index if school_name.lower() in n.lower()]
        print(f"\n{student}: can't find '{school_name}'. Close matches: {close}")
        continue
    school = schools.loc[match[0]]

    if major not in majors:
        print(f"\n{student}: major '{major}' not available. Pick one of {majors}")
        continue

    bracket = income_bracket(info['family_income'])
    price = net_price(school, bracket)
    earnings = school[f'EARN_{major}']
    if pd.isna(price) or pd.isna(earnings):
        print(f"\n{student}: the Scorecard has no {major} earnings or net price for {match[0]}")
        continue

    X_user = scaler.transform(pd.DataFrame([[bracket, price, earnings]], columns=features).values)
    answer = 'YES' if model.predict(X_user)[0] == 1 else 'NO'
    votes = model.predict_proba(X_user)[0][1]       # share of the k neighbors that said YES

    # SAT is not part of the decision, just a heads-up about getting in
    sat_low = school['SATVR25'] + school['SATMT25']
    sat_high = school['SATVR75'] + school['SATMT75']
    if pd.isna(sat_low):
        sat_note = "school doesn't report SAT"
    elif info['SAT'] < sat_low:
        sat_note = f"below the school's middle 50% ({sat_low:.0f}-{sat_high:.0f}): hard to get in"
    elif info['SAT'] > sat_high:
        sat_note = f"above the school's middle 50% ({sat_low:.0f}-{sat_high:.0f})"
    else:
        sat_note = f"within the school's middle 50% ({sat_low:.0f}-{sat_high:.0f})"

    results.append({'student': student, 'school': match[0], 'major': major,
                    'family_income': info['family_income'], 'net_price_per_year': price,
                    'earnings_5yr': earnings, 'payback_years': round(4 * price / earnings, 2),
                    'neighbors_saying_yes': f"{votes:.0%}", 'recommendation': answer,
                    'SAT': info['SAT'], 'SAT_note': sat_note})

results = pd.DataFrame(results)
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', None)
print("\n", results.to_string(index=False))
results.to_csv(os.path.join(here, OUTPUT), index=False)
print(f"\nSaved to {OUTPUT}")

# ---------- graphs ----------
sns.lineplot(x='k', y='accuracy', data=k_scores, marker='o')
plt.title("Cross-validated accuracy for each k")
plt.xlabel("k (number of neighbors)")
plt.ylabel("Accuracy")
plt.show()

data['decision'] = data['GO'].map({1: 'YES', 0: 'NO'})
sns.scatterplot(x='NET_PRICE', y='EARNINGS', hue='decision', data=data,
                palette={'YES': 'tab:green', 'NO': 'lightgray'}, alpha=0.5, s=15)
if len(results) > 0:
    plt.scatter(results['net_price_per_year'], results['earnings_5yr'],
                color='red', marker='*', s=300, label='students')
    for _, r in results.iterrows():
        plt.annotate(r['student'], (r['net_price_per_year'], r['earnings_5yr']),
                     textcoords='offset points', xytext=(8, 4))
plt.xlabel("Net price per year for the family's income ($)")
plt.ylabel("Earnings 5 years after graduating in the major ($)")
plt.title("Every school/income/major option: YES vs. NO")
plt.legend()
plt.show()
