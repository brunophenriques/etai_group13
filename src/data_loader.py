"""Stage 01 - Configuration and data loading.

Load configuration and raw datasets relative to the project root.
"""

from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config():
    """Read the root configuration used to reproduce a pipeline run.

    Returns:
        dict: Parsed config.yaml.

    Notes:
        Resolves from PROJECT_ROOT rather than the current working directory; does not
        mutate configuration.
    """
    config_path = PROJECT_ROOT / "config.yaml"

    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_development_data(config):
    """Load only transactions allowed in development experiments.

    Parameters:
        config: Mapping with training path, source date column, and holdout year.

    Returns:
        DataFrame: Training rows dated before the holdout year, plus undated rows.

    Notes:
        Never opens competition test data. Undated rows are left for prepare_rows;
        filtering before learned preprocessing protects the holdout.
    """
    date = config["preprocessing"]["date_features"]["source_column"]
    holdout_year = config["validation"]["holdout_year"]
    train = pd.read_csv(PROJECT_ROOT / config["paths"]["train"])
    years = pd.to_datetime(train[date], errors="coerce").dt.year
    return train.loc[years.lt(holdout_year) | years.isna()].copy()



def load_data(config):
    """Load the complete configured datasets for explicit full-data analysis.

    Parameters:
        config: Mapping containing train, test, and customer CSV paths.

    Returns:
        tuple: Raw training transactions, test transactions, and customer metadata.

    Notes:
        All three CSVs are opened. Use load_development_data instead for ordinary
        development evaluation; this loader does not perform a join or holdout split.
    """
    paths = config["paths"]

    train = pd.read_csv(PROJECT_ROOT / paths["train"])
    test = pd.read_csv(PROJECT_ROOT / paths["test"])
    customers = pd.read_csv(PROJECT_ROOT / paths["customers"])

    return train, test, customers


if __name__ == "__main__":
    config = load_config()
    train, test, customers = load_data(config)

    print(f"Train: {train.shape}")
    print(f"Test: {test.shape}")
    print(f"Customers: {customers.shape}")
    train_dates = pd.to_datetime(train["purchase_date"], errors="coerce")
    test_dates = pd.to_datetime(test["purchase_date"], errors="coerce")

    print("\nTRAIN")
    print("Earliest:", train_dates.min())
    print("Latest:", train_dates.max())
    print("Missing dates:", train_dates.isna().sum())

    print("\nTEST")
    print("Earliest:", test_dates.min())
    print("Latest:", test_dates.max())
    print("Missing dates:", test_dates.isna().sum())

    print("\nTRAIN OBSERVATIONS PER YEAR")
    print(train_dates.dt.year.value_counts().sort_index())
