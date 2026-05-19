# Keystroke Authentication — Behavioral Biometrics

A machine learning pipeline that authenticates users by their **typing rhythm** (keystroke dynamics). The system clusters typing patterns and uses the clusters as user profiles for identification.

## Dataset

**DSL-StrongPasswordData** — keystroke timing data (hold times and latencies between key pairs) from 51 users typing the password `.tie5Roanl` 400 times each.

## Pipeline

```
Raw CSV
   │
   ▼
Preprocessing (StandardScaler, LabelEncoder, 80/20 split)
   │
   ▼
Clustering experiments (K-Means / GMM / Agglomerative) for k = 2…N
   │
   ├── Silhouette score
   ├── ARI (Adjusted Rand Index)
   └── V-measure  ◀── primary selection criterion
         │
         ▼
Best K-Means model → User identification
         │
         ├── Map each cluster → majority user
         └── Evaluate: accuracy, confusion matrix
```

## Algorithms compared

| Algorithm | Class |
|-----------|-------|
| K-Means | `sklearn.cluster.KMeans` |
| Gaussian Mixture Model | `sklearn.mixture.GaussianMixture` |
| Agglomerative Clustering | `sklearn.cluster.AgglomerativeClustering` |

## Tech stack

- **Python 3.9+**
- **scikit-learn** — clustering, metrics, preprocessing
- **pandas / numpy** — data handling

## Quick start

```bash
pip install numpy pandas scikit-learn

# Run the full pipeline
python keystroke_auth.py --mode all --csv-path DSL-StrongPasswordData.csv

# Run only clustering (Task 1)
python keystroke_auth.py --mode tarea1 --csv-path DSL-StrongPasswordData.csv
```

## Results output

- `clustering_results.csv` — metrics for every `(algorithm, k)` combination
- Console output: accuracy, classification report, and confusion matrix for the best K-Means model

## Project structure

```
├── keystroke_auth.py         # Main script (Tasks 0, 1, 2)
├── CIN_P3_Alberto_Lia.ipynb  # Jupyter notebook version
├── README.md
└── requirements.txt
```
