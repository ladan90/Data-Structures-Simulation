# Single-Range-Cover Search on Spatial and Temporal Data: Experiments

Code, data samples, query workloads and results of our experimental study of overlapping indexes for
single-range-cover search.

We compare a tree index with two overlapping DAGs built on top of it, in time (1D) and in space (2D):

| Dimension | Tree index | DAGs |
|---|---|---|
| 1D (pickup time) | Tree | 3-DAG, 5-DAG |
| 2D (pickup location) | 2D-Tree (kd-tree with median splits) | 3-2D-DAG, 5-2D-DAG |

Every query is answered by randomized exhaustive single-range-cover search (SRC-search, Algorithm 1 of the
paper), which returns one node whose canonical range contains the query, chosen uniformly at random among the
nodes with the fewest elements. We measure accuracy (accuracy `A = |D_v| / |D ∩ Q|` and accuracy ratio
`AR = |D_vTree| / |D_vG|`), privacy (entropy of the returned node, `log2 |C(Q)|` bits) and efficiency (number of
visited nodes and search time).

## Data

| Dataset | Source | Domain |
|---|---|---|
| NYC Taxi | NYC TLC yellow-cab trips, January 2015, from the Azure Open Datasets copy (`prep_data.py nyc-download`) | the month; the box [40.48, 40.92) × [-74.27, -73.68) |
| Porto Taxi | ECML/PKDD 2015 taxi data, UCI Machine Learning Repository, doi:10.24432/C55W25 (`train.csv`) | July 2013 to June 2014; the box [41.0, 41.3) × [-8.75, -8.45) |
| Uniform | synthetic, over the NYC month and the NYC box | as NYC |

Each dataset and dimension is a set `D` of `N = 2^19 = 524,288` elements drawn with a fixed seed from the distinct pickup seconds (1D) or distinct pickup locations (2D). The raw files are not in the repository; the sampled sets (`data/processed/`) and the query workloads (`data/queries/`) are.

## Repository layout


SpatioTemporal/
  src/
    structures1d.py     Tree, 3-DAG, 5-DAG and SRC-search on them
    structures2d.py     2D-Tree, 3-2D-DAG, 5-2D-DAG and SRC-search on them
    prep_data.py        download and sample the datasets -> data/processed/
    queries.py          10,000 queries per dataset, dimension and size -> data/queries/
    run_1d.py           1D experiments -> results/<dataset>_1d_<size>.npz
    run_2d.py           2D experiments -> results/<dataset>_2d_<size>.npz
    plots.py            figures and summary table of the paper -> figures/
    stats_for_paper.py  every dataset number quoted in the paper (prints only)
    tests.py            checks against an independent brute-force implementation
  data/processed/       the sets D (6 files)
  data/queries/         the query workloads (18 files)
  results/              one file per dataset, dimension and size (18 files)
  figures/              figures (PDF, PNG), summary.csv, table_summary.tex
  logs/                 output of stats_for_paper.py


Query sizes are a share `p` of the domain (length in 1D, area in 2D): `p0001` = 0.01%, `p001` = 0.1%,
`p01` = 1%. A results file stores, for every query and index, the fields `<index>|level`, `level_deep`, `size`
(= |D_v|), `fp`, `acc` (= A), `ncand` (= |C(Q)|), `entropy`, `visited`, `tested` and `time_us`, plus the queries
and `nin` (= |D ∩ Q|).

## Reproducing the results

Python 3.14 with the packages in `requirements.txt`. From the repository root:

pip install -r SpatioTemporal/requirements.txt
python3 SpatioTemporal/src/tests.py                       # prints ALL TESTS PASSED
python3 SpatioTemporal/src/prep_data.py nyc-download      # once, about 400 MB
python3 SpatioTemporal/src/prep_data.py all               # needs data/raw/porto/train.csv
python3 SpatioTemporal/src/queries.py
python3 SpatioTemporal/src/run_1d.py
python3 SpatioTemporal/src/run_2d.py                      # several hours for the 5-2D-DAG at 0.01%
python3 SpatioTemporal/src/plots.py
python3 SpatioTemporal/src/stats_for_paper.py | tee SpatioTemporal/logs/stats_for_paper.txt

All random choices use fixed seeds, so every step reproduces the committed files. `run_2d.py` saves a checkpoint every 250 queries and resumes from it when restarted with the same command.
