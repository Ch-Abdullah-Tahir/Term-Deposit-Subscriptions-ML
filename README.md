# Predicting term deposit subscriptions

Can a model identify the customers who subscribed after a bank marketing call? This project reproduces the six earlier studies in **Table I** of [Lerdpraserdpakorn et al. (IEEE, 2025)](https://doi.org/10.1109/iSAI-NLP66160.2025.11320777), using telephone campaign records from a Portuguese bank. The paper also evaluates 48 configurations of its own. Our scope is the six literature benchmarks.

**Why accuracy alone is misleading:** our neural network came within 0.09 percentage points of the published accuracy. It still missed 925 of the 1,587 subscribers in its test set. Its subscriber recall was 41.71%, compared with the paper’s 62.20%.

## Published benchmarks and our runs

| Study and implementation | Evaluation | Measure | Paper | Our run | Contributor |
| --- | --- | --- | ---: | ---: | --- |
| 1 · [SMOTE + Random Forest](AT_ML_project.ipynb) | 5 stratified folds | Accuracy | 92.61% | 90.83% | Abdullah Tahir |
| 6 · [HybridDA + polynomial SVM](AT_ML_project.ipynb) | 10 stratified folds | Accuracy | 96.73% | 87.64% | Abdullah Tahir |
| 2 · [ROSE + Random Forest](Umar_ROSE_SMOTE_Comparison.ipynb) | 70/30 holdout | Accuracy | 91.00% | 90.79% | Muhammad Umar |
| 5 · [SMOTE + XGBoost](Part5_bank_full_results.ipynb) | 10 stratified folds | Accuracy | 91.07% | 91.06% | Muhammad Umar |
| 3 · [Multilayer perceptron](Aoun_Bank_Marketing.ipynb) | 70/30 holdout | Accuracy | 90.49% | 90.40% | Aoun Naqvi |
| 4 · [Undersampling + feature selection + tree](Aoun_Bank_Marketing.ipynb) | 10 folds on a balanced subset | ROC AUC | 0.9560 | 0.9306 | Aoun Naqvi |

[View the full comparison with every published metric, additional runs and team credits](results/paper-vs-team.png).

- **Study 1.** Random Forest imputers filled six categorical features containing the literal value `unknown`. The subscription forest was a separate model. Weighted recall was 90.83%, while recall for subscribers alone was 57.80%.
- **Study 6.** The primary run resampled only training rows. Tuning inside training gave 86.82% accuracy. Resampling before splitting gave 95.09% on a different test population, where synthetic and original records can share information across folds.
- **Study 2.** The same holdout predictions gave 49.14% subscriber recall and 90.79% class-weighted recall. The paper’s summary leaves the published averaging convention unspecified.
- **Study 5.** The linked final run uses the 45,211-row file. Umar’s [earlier experiment](Umar_ROSE_SMOTE_Comparison.ipynb) used the 41,188-row file and achieved 91.45% accuracy.
- **Study 4.** The local classifier approximates C4.5 with an entropy-based CART tree. The paper reports a **92.14% true positive rate**. The notebook records **86.71% overall accuracy** and a separate ROC AUC. Only ROC AUC supports a direct score comparison here.

## Run the notebooks

1. Clone this repository and open a terminal in its root. Create a Python environment. The checked runs used Python 3.13.

   ```sh
   python -m venv .venv
   ```

   Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS/Linux, then install the Python packages:

   ```sh
   python -m pip install -r requirements.txt
   ```

2. Download [bank+marketing.zip from UCI](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip). Place it in the repository root and run:

   ```sh
   python prepare_data.py
   ```

   If you already have the archive elsewhere, pass its path, for example `python prepare_data.py "/path/to/bank+marketing.zip"`. The script extracts the original semicolon-delimited CSVs beside the notebooks.

   | File | Rows | Inputs | Studies |
   | --- | ---: | ---: | --- |
   | `bank-additional-full.csv` | 41,188 | 20 | 1, 2, 4 |
   | `bank-full.csv` | 45,211 | 16 | 3, 5 |
   | `bank-additional.csv` | 4,119 | 20 | 6 |

3. Launch `python -m notebook`, open a linked notebook and run the cells in order. To run **Study 2**, install R with `Rscript` on your PATH, run `Rscript -e "install.packages('ROSE', repos='https://cloud.r-project.org')"`, and install the bridge with `python -m pip install rpy2`. The other studies run with the Python dependencies alone. Study 5 can be run directly from its standalone notebook.

### Reproducing the saved Study 5 scores

The saved Windows run used the CPU build of XGBoost 3.4.1. Set the following environment variables **before starting Jupyter** in a fresh terminal. On the same CSV and package versions, the two-thread OpenMP setting reproduced the saved 91.06% ten-fold accuracy. A one-thread verification run gave 90.96%.

```powershell
$env:OMP_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m notebook
```

On macOS/Linux, the equivalent launch command is `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m notebook`.

## Data and interpretation

The target `y` records whether a customer subscribed to a term deposit. In the full additional dataset, only 4,640 of 41,188 records have `y = yes`. The inputs include call duration, which becomes available after the call. Pre-call customer targeting would require a separate evaluation that excludes this feature.

- **Dataset:** S. Moro, P. Rita and P. Cortez, [Bank Marketing](https://doi.org/10.24432/C5K306), UCI Machine Learning Repository (2014), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Reference paper:** N. Lerdpraserdpakorn, J. Deesrisuk, Y. Hiangyotha and P. Songmuang, [“A Data-Driven Approach for Predicting Term Deposit Subscriptions While Handling Missing and Extremely Imbalanced Bank Telemarketing Data”](https://doi.org/10.1109/iSAI-NLP66160.2025.11320777), 2025.
