# Impact of Donor Meter Loss on Building Load Imputation

Phung Nguyen-Van, Duc Tran-Thanh, and Lam Mai

This repository accompanies the study comparing ten methods for reconstructing missing active-power readings in the Honda building dataset. The paired experiment holds the target gap and the number of withheld observations fixed while changing which supporting meters are masked. The main evaluation covers 2023, with backtests in 2021 and 2022.

## Repository contents

| Path | Contents |
| --- | --- |
| [code/](code/) and [run.py](run.py) | Data preparation, model training, and evaluation |
| [data/](data/) | Honda power readings, issue logs, and the input manifest ([original dataset on Dryad](https://doi.org/10.5061/dryad.73n5tb363)) |
| [results/](results/runs/donor_imputation_20261126_180754_145233/) | Archived results for run `donor_imputation_20261126_180754_145233` |
| [analysis/](analysis/) | Statistical analysis, plotting code, and archived figures |

## Check the results

- [Benchmark counts](results/runs/donor_imputation_20261126_180754_145233/evidence/benchmark.csv) and [model errors](results/runs/donor_imputation_20261126_180754_145233/evidence/point.csv)
- [Paired donor-loss comparisons](results/runs/donor_imputation_20261126_180754_145233/tables/donor_power.csv), with confidence intervals and adjusted p-values
- [Figures](analysis/generated/donor_imputation_20261126_180754_145233/figures/) and [plot data](analysis/generated/donor_imputation_20261126_180754_145233/figure_data/)

From the repository root, verify the archived files against [checksums.json](checksums.json). This check needs only Python.

```text
python -B run.py --verify
```

If Git converts line endings, use `git -c core.autocrlf=false clone <repository-url>` to keep the archived files byte-for-byte.
