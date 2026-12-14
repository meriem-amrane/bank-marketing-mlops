"""Recherche des hyperparamètres : une petite grille par modèle, sur le train seulement."""

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from mlops_projet.models.pipeline import build_pipeline

# "modele__C" = le paramètre C de l'étape "modele" du pipeline
GRILLES = {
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