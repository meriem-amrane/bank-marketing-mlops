"""Recherche des hyperparamètres : une petite grille par modèle, sur le train seulement.

Usage : uv run python -m mlops_projet.models.tuning --model knn --scaler robust
"""

import argparse

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from mlops_projet.models.pipeline import MODELES, SCALERS, build_pipeline
from mlops_projet.models.split import charger_et_decouper

# "modele__C" = le paramètre C de l'étape "modele" du pipeline
GRILLES: dict[str, dict[str, list[float | int | None]]] = {
    "logreg": {"modele__C": [0.01, 0.1, 1.0]},
    "hgb": {"modele__learning_rate": [0.05, 0.1], "modele__max_depth": [3, None]},
    "rf": {"modele__max_depth": [10, None], "modele__min_samples_leaf": [1, 5]},
    "knn": {"modele__n_neighbors": [25, 50, 100]},
}


def rechercher(model: str, scaler: str, X: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    """Essaie chaque combinaison de la grille en validation croisée (3 plis) sur X, y."""
    recherche = GridSearchCV(
        build_pipeline(model, scaler),
        GRILLES[model],
        scoring="average_precision",
        cv=StratifiedKFold(3, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    return recherche.fit(X, y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="logreg", choices=MODELES)
    parser.add_argument("--scaler", default="standard", choices=list(SCALERS))
    args = parser.parse_args()

    X_train, _, _, y_train, _, _ = charger_et_decouper()
    recherche = rechercher(args.model, args.scaler, X_train, y_train)
    resultats = pd.DataFrame(recherche.cv_results_)[["params", "mean_test_score"]]
    print(resultats.sort_values("mean_test_score", ascending=False).to_string(index=False))
    print(f"Meilleur : {recherche.best_params_}  PR AUC (CV) = {recherche.best_score_:.3f}")


if __name__ == "__main__":
    main()