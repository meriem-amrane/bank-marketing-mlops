"""Découpage en trois jeux : chacun son rôle."""

import pandas as pd
from sklearn.model_selection import train_test_split

from mlops_projet.data.load import load_bank_data
from mlops_projet.features.build import build_features, build_target

SEED = 42
TEST_SIZE = 0.2   # 20 % du fichier
VAL_SIZE = 0.25   # 25 % du reste = 20 % du fichier


def charger_et_decouper() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series
]:
    """60 % train (fit), 20 % validation (seuil et choix du modèle), 20 % test (chiffre final)."""
    df = load_bank_data()
    X, y = build_features(df), build_target(df)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VAL_SIZE, random_state=SEED, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test