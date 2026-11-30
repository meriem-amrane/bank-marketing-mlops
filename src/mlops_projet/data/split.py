import pandas as pd  # pour annoter les types renvoyés
from sklearn.model_selection import train_test_split  # coupe X et y au hasard, en deux

from mlops_projet.data.load import load_bank_data  # ← séance 2 : lit bank-full.csv
from mlops_projet.features.build import build_features, build_target  # ← features et cible

SEED = 42  # graine : le même découpage à chaque lancement
TEST_SIZE = 0.2  # 20 % du fichier pour le test
VAL_SIZE = 0.25  # 25 % du reste (80 %) = 20 % du fichier pour la validation


def charger_et_decouper() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series
]:
    """60 % train (apprendre), 20 % validation (choisir), 20 % test (annoncer)."""
    df = load_bank_data()  # ← charge les 45 211 clients
    X = build_features(df)  # ← les 19 colonnes d'entrée
    y = build_target(df)  # ← la cible : 1 si le client a souscrit, 0 sinon
    # 1er découpage : tout le fichier → 80 % (temp) + 20 % (test)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y  # ← on découpe X, y
    )
    # 2e découpage : temp (80 %) → train (60 % du fichier) + validation (20 %)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VAL_SIZE, random_state=SEED, stratify=y_temp  # ← le reste
    )
    return X_train, X_val, X_test, y_train, y_val, y_test  # dans cet ordre




from mlops_projet.data.load import load_bank_data
from mlops_projet.features.build import build_features, build_target
from mlops_projet.models.pipeline import build_preprocessing
df = load_bank_data()
print(build_preprocessing('robust').fit_transform(build_features(df), build_target(df)).shape)