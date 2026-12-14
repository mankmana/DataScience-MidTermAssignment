# Exploratory Data Analysis

This report is descriptive. All calculations and plots use training rows only; the hold-out rows were not used.

- Dataset hash: `7d118fef8b6ccf7f81111877bc388536f7b1e498a655e3d649d19aaa010e9f6f`
- Training rows: `712`
- Hold-out rows excluded: `179`
- Target: `Survived`

## Target balance

- `0`: 439 rows (61.7%)
- `1`: 273 rows (38.3%)

## Missingness

- `Age`: 137 missing (19.2%)
- `Cabin`: 552 missing (77.5%)
- `Embarked`: 2 missing (0.3%)

## Group differences

The following target rates are descriptive observations, not feature-selection decisions:

- `Pclass`: 1=64.9% (n=171), 2=44.7% (n=150), 3=24.3% (n=391)
- `Sex`: female=74.3% (n=253), male=18.5% (n=459)
- `SibSp`: 0=34.4% (n=494), 1=53.7% (n=164), 2=52.4% (n=21), 3=10.0% (n=10), 4=20.0% (n=15), 5=0.0% (n=3), 8=0.0% (n=5)
- `Parch`: 0=34.1% (n=542), 1=54.3% (n=94), 2=54.1% (n=61), 3=60.0% (n=5), 4=0.0% (n=4), 5=20.0% (n=5), 6=0.0% (n=1)
- `Embarked`: <NA>=100.0% (n=2), C=56.1% (n=139), Q=43.6% (n=55), S=32.8% (n=516)

## Figures

- [class_balance](./figures/eda_class_balance.png)
- [missingness](./figures/eda_missingness.png)
- [numeric_target_relationships](./figures/eda_numeric_target_relationships.png)
- [group_target_rates](./figures/eda_group_target_rates.png)

## Modeling boundary

EDA does not fit transformations, tune models, or inspect hold-out outcomes.
