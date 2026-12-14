"""Entraîne un modèle, choisit son seuil, note tout dans MLflow.

Usage : uv run python -m mlops_projet.models.train --model hgb [--register]
"""

import argparse
import hashlib
import subprocess
from pathlib import Path

import mlflow
import numpy as np
from sklearn.metrics import average_precision_score

from mlops_projet.data.load import DATA_PATH
from mlops_projet.data.split import SEED, charger_et_decouper
from mlops_projet.models.evaluate import cout_metier, meilleur_seuil
from mlops_projet.models.pipeline import MODELES, SCALERS
from mlops_projet.models.tuning import rechercher

MODEL_NAME = "bank-marketing"  # le nom du modèle dans le registre
SEUILS = np.round(np.arange(0.05, 0.55, 0.05), 2)  # 0.05, 0.10, …, 0.50
TRUSTED_TYPES = [  # types que MLflow doit accepter pour enregistrer nos modèles (skops)
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.model_selection._split.StratifiedKFold",
    "sklearn.tree._tree.Tree",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="logreg", choices=MODELES)
    parser.add_argument("--scaler", default="standard", choices=list(SCALERS))
    parser.add_argument("--register", action="store_true")  # inscrire au registre ?
    args = parser.parse_args()

    X_train, X_val, X_test, y_train, y_val, y_test = charger_et_decouper()
    md5 = hashlib.md5(Path(DATA_PATH).read_bytes()).hexdigest()  # empreinte des données
    dirty = subprocess.run(["git", "status", "--porcelain"],
                           check=False, capture_output=True, text=True).stdout != ""
    if args.register and dirty:  # un candidat à la prod vient d'un code commité
        raise SystemExit("Refusé : commitez d'abord vos modifications avant --register.")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("bank-marketing")
    with mlflow.start_run(run_name=f"{args.model}-{args.scaler}"):
        recherche = rechercher(args.model, args.scaler, X_train, y_train)
        pipeline = recherche.best_estimator_
        proba_val = pipeline.predict_proba(X_val)[:, 1]
        seuil, cout_val = meilleur_seuil(y_val, proba_val, SEUILS)  # choisi en validation
        proba_test = pipeline.predict_proba(X_test)[:, 1]

        mlflow.log_params({"model": args.model, "scaler": args.scaler, "seuil": seuil,
                           "seed": SEED, **recherche.best_params_})
        mlflow.log_metrics({
            "cv_pr_auc": recherche.best_score_,
            "pr_auc": average_precision_score(y_test, proba_test),
            "cout_val": cout_val,  # pour CHOISIR le modèle
            "cout_test": cout_metier(y_test, proba_test, seuil),  # pour l'ANNONCER
        })
        mlflow.set_tags({"data_md5": md5, "git_dirty": dirty, "candidat": args.register})
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            skops_trusted_types=TRUSTED_TYPES,
            registered_model_name=MODEL_NAME if args.register else None,  # → une version
        )
        print(f"{args.model}-{args.scaler} : seuil={seuil}, cout_val={cout_val:.0f} €")


if __name__ == "__main__":
    main()