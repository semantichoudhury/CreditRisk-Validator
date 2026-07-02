# Data directory

The pipeline **auto-detects** its data source (`src/credit_risk/datasets.py`):

1. If a recognised **Lending Club** file is present here, it is used.
2. Otherwise the cached synthetic `loan_portfolio.csv` is used.
3. Otherwise a fresh synthetic portfolio is generated.

So the project runs out-of-the-box on synthetic data, and "upgrades" to the
real Lending Club dataset the moment you drop the file in.

## Using the real Lending Club data (recommended)

Download the Kaggle dataset **"Lending Club" by *wordsforthewise***
(<https://www.kaggle.com/datasets/wordsforthewise/lending-club>) and place the
accepted-loans file in this folder. Recognised filenames:

```
accepted_2007_to_2018Q4.csv.gz     # as shipped by Kaggle (preferred)
accepted_2007_to_2018q4.csv
lending_club.csv
loan.csv
```

### Option A — Kaggle CLI

```bash
pip install kaggle
# Put your kaggle.json API token in ~/.kaggle/ (Account → Create New API Token)
kaggle datasets download -d wordsforthewise/lending-club -f accepted_2007_to_2018Q4.csv.gz -p data/
```

### Option B — manual

Download from the dataset page and move the `.csv.gz` into this `data/` folder
(no need to unzip — pandas reads `.gz` directly).

Then rebuild everything against the real data:

```bash
python scripts/train.py        # auto-uses Lending Club if the file is here
streamlit run app/dashboard.py
```

By default the loader samples 150,000 resolved loans for speed
(`load_lending_club(..., sample_size=...)`); set it to `None` to use the full
book.

> The raw file is ~2 GB and is git-ignored — it is never committed.
