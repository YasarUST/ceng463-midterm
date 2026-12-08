# CENG 463 Take-Home Midterm

## Data
This repository does not include the dataset. Download **Diabetes 130-US Hospitals for Years 1999–2008**:
- UCI: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
- Kaggle copy: https://www.kaggle.com/datasets/brandao/diabetes

Place `diabetic_data.csv` (and `IDs_mapping.csv`) into `data/`.

Question 3 (regression) uses **California Housing** (Pace & Barry, 1997), downloaded automatically by
`sklearn.datasets.fetch_california_housing` on first use and cached in `~/scikit_learn_data`.

Reference: Strack, B. et al. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates:
Analysis of 70,000 Clinical Database Patient Records. *BioMed Research International*, 781670.

## Setup
    pip install -r requirements.txt

## Run
    cd notebooks
    jupyter nbconvert --to notebook --execute --inplace 01_data_audit.ipynb
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 02_splits.ipynb
    jupyter nbconvert --to notebook --execute --inplace 03_preprocessing.ipynb
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 04_leakage_demo.ipynb
    jupyter nbconvert --to notebook --execute --inplace 05_protocol.ipynb
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 06_classifiers.ipynb
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 07_regression.ipynb
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 08_trees_ensembles.ipynb
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 09_model_selection.ipynb

Record the hardware/software environment (writes `results/tables/environment.csv` and `.tex`):

    python src/environment.py

Run the notebooks in order. `02_splits.ipynb` (~6 min) writes the fixed train/val/test split to
`results/splits/split_assignment.csv`; all later notebooks read the split from that file.

`09_model_selection.ipynb` freezes the selection (`results/configs/q5_frozen.json`, SHA-256 in
`results/tables/q5_frozen_sha256.txt`) before it reads the test set; the test set is used only there, once.

Outputs are written to `results/tables`, `results/figures`, `results/splits`, `results/configs` and
`results/predictions`.

## Report
    python report/make_tables.py     # builds report/tables/*.tex and copies figures into report/figures
    python report/make_figures.py    # redraws the report figures at print size (readable fonts) from results/

Then compile `report/main.tex` with pdfLaTeX (e.g. upload the `report/` folder to Overleaf).
