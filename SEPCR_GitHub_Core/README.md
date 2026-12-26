# SEPCR in Chinese cities

Core Python code accompanying **Interpretable machine learning reveals multidimensional patterns of synergistic pollution and carbon reduction in Chinese cities**.

The study covers 274 cities observed in 2008–2022. The repository contains six scripts and the software requirements. Research data, fitted models and historical results are excluded. The scripts calculate the quantities behind the manuscript tables and figures. Publication graphics and GIS layouts are outside the scope of this release.

## Quick start

Use Python 3.12 in a virtual environment. From the project root, install the dependencies and place the processed panel at `data/source.xlsx`.

```bash
python -m pip install -r requirements.txt
python main.py
```

The default run includes classification, six-model comparison, city-grouped cross-validation, SHAP, ALE, period analysis and independent regional fits. Use `--panel PATH` for a different input location. Each run writes to an empty directory, by default `results/`.

| Additional analysis | Command |
| --- | --- |
| Four sample and split checks | `python main.py --robustness --out results/sample` |
| All five checks and the city typology, using the supplied baseline | `python main.py --robustness --production data/production.xlsx --cart data/cities.xlsx --out results/extended` |
| Reconstruct PRE and CRE and run all five checks | `python main.py --production data/production.csv --rebuild-sbm --robustness --cart data/cities.csv --out results/frontiers` |

## Input contracts

Use UTF-8 CSV or XLSX, with one header row. City codes and names must match across files. Preserve the original panel row order for the random split.

| Input | Fields |
| --- | --- |
| Panel, Excel sheet `Sheet1` | `id` (six-digit city code), `city`, `year`, and 27 complete predictors `A1–A5`, `B1–B5`, `C1–C5`, `D1–D7`, `E1–E5`. Unless rebuilding the baseline, supply continuous SEPCR `y`, or bounded `PRE` and `CRE` if `y` is absent. Precomputed class columns are ignored. |
| Production, combined table | `year`, `city`, `K` (capital), `E` (energy), `L` (employment), `GDP` (real GDP at 2012 prices), `CO2` (annual emissions), `PM25` (annual mean concentration in µg/m³). Production quantities must be positive. |
| Production, two-sheet alternative | `Sheet1` supplies the common keys, inputs, GDP and `CO2`. `Sheet2` supplies the same keys, inputs, GDP and `PM25`. The original Chinese header aliases are listed in [production.py](production.py). |
| CART, first sheet or CSV | `id`, `ISA`, `PGDP`, `ECI`, `NHWTC`. Supply 274 preweighted rows without `year` or a full city-year panel with `year`. Optional `Cluster` supplies the five original K-means labels, one per city. |

The predictors enter after source harmonization, interpolation and study-specific unit and log transformations, before scaling. The code applies no additional unit conversions. The processed panel is available from the corresponding author upon reasonable request.

### Efficiency and Jenks levels

[efficiency.py](efficiency.py) combines bounded efficiencies using the modified coupling coordination model. With `m = min(PRE, CRE)` and `M = max(PRE, CRE) > 0`, the coupling term is `C = sqrt((1 - (M - m)) * m / M)` and `SEPCR = sqrt(C * (m + M) / 2)`.

The five SEPCR levels use the Jenks cutoffs reported in Figures 3 and 5. [efficiency.py](efficiency.py) defines them once in `JENKS_BREAKS`. Every split, period, region, city type and robustness specification, including DDF, uses the same scale. Scores are compared at full input precision. A score exactly on an internal boundary enters the higher class. The last class includes 1.

| Level | SEPCR interval |
| --- | --- |
| 1 | [0, 0.35) |
| 2 | [0.35, 0.40) |
| 3 | [0.40, 0.44) |
| 4 | [0.44, 0.51) |
| 5 | [0.51, 1] |

An independent Jenks fit on the 4,110 continuous baseline scores is a diagnostic only. The `matches_full_panel_jenks` field in `jenks_breaks.csv` indicates whether this fit yields exactly the same partition as the printed intervals. A difference triggers a warning without changing any labels. The models use internal codes 0–4 and the saved tables use levels 1–5.

### Frontier estimation

[production.py](production.py) fits separate annual, non-oriented, constant-returns-to-scale (CRS) frontiers for PRE and CRE. Each frontier has three inputs, real GDP as the desirable output and one undesirable output with its own slack. PRE uses annual mean PM₂.₅ concentration and CRE uses annual CO₂ emissions. The peer weights are nonnegative and have no unit-sum constraint.

With `--rebuild-sbm`, an ordinary SBM identifies efficient observations. Each efficient city is then evaluated against its annual peers excluding itself. The fractional programs are linearized using the Charnes–Cooper transformation. See [Tone (2002)](https://www.sciencedirect.com/science/article/abs/pii/S0377221701003241) and the undesirable-output formulation in [Jiao et al. (2022), Eq. 3](https://doi.org/10.3389/fenvs.2022.950562).

The optional reconstruction saves both raw and bounded scores in `super_sbm_efficiency.csv`. The manuscript requires bounded components for coupling but does not state how super-efficiencies above 1 were transformed. For this reconstruction alone, each component is divided by the greater of 1 and its own full-panel maximum. The default analysis uses the supplied continuous outcome or bounded components without that adjustment.

The DDF check expands GDP and contracts the undesirable output by the same proportion at fixed input limits. Component efficiencies are one minus the directional distance. The coupling formula and the four reported internal breaks are unchanged.

## Estimation and interpretation

- [main.py](main.py) reports all Pearson pairs with absolute correlation above 0.80. Section 3.2 prespecifies the exclusion of D1. If the flagged pairs disagree with this decision, the program warns and preserves the 26 predictors for comparison.
- [models.py](models.py) uses the same random 70/30 city-year split for all six classifiers. Cities can appear on both sides. Min–max scaling is fitted on each training partition. XGBoost, RF, DT, LightGBM and RBF SVM use training-only grid search with three inner city folds and mean one-vs-rest macro AUC.
- **Linear SVM (original RFE pipeline)** follows response Table R2-1. It fixes `kernel="linear"`, `C=1.0`, `n_features_to_select=26` and `step=1`. All 26 predictors remaining after the D1 exclusion enter the classifier, so RFE removes no further features. The linear and RBF SVMs report decision scores. The other models report class probabilities.
- City-grouped five-fold validation refits XGBoost with a fresh inner search for each outer fold. Weighted precision, recall and F1 are averaged across folds. The national fit and shuffled folds use seed 42. Each training and validation partition used for five-class AUC must contain all five levels.
- [explain.py](explain.py) calculates exact TreeSHAP on raw class margins. Global shares average absolute contributions over observations and classes. Dependence and beeswarm values retain the signed mean over five classes. ALE uses the same model and test set, with predictor deciles, merged tied intervals and centered midpoint effects. Predictor bins do not determine SEPCR classes.
- The two periods, 2008–2015 and 2016–2022, use separate models and the same unshuffled five city folds. Regional and city-type models are fitted independently on their own rows of the national split, with the national training-selected XGBoost settings. Missing training levels and unestimable groups are recorded. Small groups warrant descriptive interpretation.
- [cart.py](cart.py) weights the years 1 through 15, or accepts preweighted values. When labels are absent, standardized city characteristics enter five-cluster K-means with 50 initializations. CART uses the four original-scale indicators and all 274 cities. Both stages use seed 66. The tree uses Gini impurity, maximum depth 3, minimum split size 2 and minimum leaf size 2. Types follow left-to-right leaf order. The fitted tree determines the number of types.
- The five robustness checks in Section 3.5(a–e) exclude 2022, exclude Beijing, Tianjin, Shanghai and Chongqing, switch to 80% training and 20% testing, substitute DDF, and restrict the sample to 2011–2022, respectively. Sample changes use a fresh training search. DDF uses the baseline row split and XGBoost settings. Each Spearman coefficient compares aligned importance ranks across all 26 predictors. A robustness training set missing a level is flagged in Table D1. A DDF split missing a level yields an unavailable five-class AUC comparison, with the original cutoffs preserved.

## Main outputs

| Manuscript location | Files under the selected output directory |
| --- | --- |
| Table 2 and Figures 3, 5, 6 | `descriptive.csv`, `jenks_breaks.csv`, `levels.csv`, `annual.csv`, `pearson.csv`, `high_correlations.csv` |
| Figure 7, Table 3 and Table D2 A | `models.csv`, `roc.csv`, `parameters.json`, `split.csv`, `city_cv.csv`, `city_predictions.csv` |
| Figures 8–10 and C1 | `importance.csv`, `dimensions.csv`, `shap_points.csv`, `shap_ale.csv`, `ale_correlations.csv`, `ale_summary.csv` |
| Figure 11, Figure 12(a–e), Tables D1(a–e) and D2 B | `periods.csv`, `robustness_importance.csv`, `table_D1.csv`, `table_D2_B.csv`, `ddf_levels.csv` and `ddf_jenks_breaks.csv` when DDF is requested |
| Figures 13–16 | `regions_importance.csv`, `city_types.csv`, `cart_nodes.csv`, `tree.txt`, `types_importance.csv`, `types_top19.csv` and group coverage files |

Optional tables require the corresponding inputs and switches. This source release has been checked statically. Numerical agreement with the published figures and tables has not been tested.
