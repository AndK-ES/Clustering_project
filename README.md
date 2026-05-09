# Wholesale Customers Clustering

This project applies clustering algorithms to segment wholesale customers based on their annual spending across different product categories. The dataset comes from the [UCI Machine Learning Repository - Wholesale customers](https://archive.ics.uci.edu/dataset/292/wholesale+customers).

## Project Structure

```
├── main_notebook.ipynb       # Main analysis notebook (EDA, experiments, conclusions)
├── scripts/
│   ├── experiments.py                  # Experiment runner (StandardScaler)
│   ├── experiments_without_outliers.py # Experiment runner (outlier removal)
│   ├── visualization.py                # Visualization utilities
│   └── __init__.py
├── data/
│   ├── Wholesale_customers_data.csv                    # Raw dataset
│   ├── Wholesale_customers_data_scaled.csv             # Log-transformed + StandardScaler
│   ├── Wholesale_customers_data_robust_scaled.csv       # Log-transformed + RobustScaler
│   ├── data_without_outliers.csv                        # Data after IQR outlier removal
│   ├── data_without_outliers1.csv
│   ├── experiment_results.csv                           # Experiment 1 results
│   ├── experiment_results_rscaled.csv                   # Experiment 2 results
│   └── results_no_outliers.csv                          # Experiment 3 results
└── .vscode/
    └── settings.json
```

## Dataset

The dataset contains 440 customer records with 8 features:

| Feature | Description |
|---|---|
| Channel | Horeca (1) or Retail (2) |
| Region | Lisbon (1), Oporto (2), or Other (3) |
| Fresh | Annual spending on fresh products |
| Milk | Annual spending on dairy products |
| Grocery | Annual spending on groceries |
| Frozen | Annual spending on frozen products |
| Detergents_Paper | Annual spending on cleaning products |
| Delicassen | Annual spending on delicatessen |

## Methodology

### Preprocessing
- **Log transformation** `log(1+x)` applied to reduce right skewness and outliers
- **StandardScaler** and **RobustScaler** for feature scaling
- **IQR-based** outlier removal (tested separately)

### Clustering Algorithms
- **KMeans** — spherical cluster discovery (k = 2..9)
- **Agglomerative Clustering** — hierarchical clustering with single/complete/average/ward linkage (k = 2..9)
- **DBSCAN** — density-based clustering (eps = 1.0..2.6, min_samples = 3/5/10)
- **Gaussian Mixture Model (GMM)** — probabilistic clustering with full/tied/diag/spherical covariance (k = 2..9)

### Evaluation Metrics
- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index

### Experiments
| # | Scaling | Outlier Removal |
|---|---|---|
| 1 | StandardScaler | No |
| 2 | RobustScaler | No |
| 3 | StandardScaler | Yes (IQR) |

## Usage

```bash
# Experiment 1 — StandardScaler
python scripts/experiments.py \
  --data_path data/Wholesale_customers_data_scaled.csv \
  --out_path results/experiment_results.csv

# Experiment 3 — with IQR outlier removal
python scripts/experiments_without_outliers.py \
  --data_path data/Wholesale_customers_data_scaled.csv \
  --out_path results/results_no_outliers.csv \
  --k 1.5
```

## Results

The full analysis including visualizations and interpretation is available in `main_notebook.ipynb`. Cluster solutions are compared using intrinsic metrics and interpreted through the lens of categorical variables (Channel, Region) and spending profiles.

## Author

Andrei Kostin
