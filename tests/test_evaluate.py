import numpy as np
import pytest

from mlops_projet.models.evaluate import cout_metier, meilleur_seuil

# 4 clients : le 1er et le 3e ont souscrit
Y = np.array([1, 0, 1, 0])
PROBA = np.array([0.9, 0.4, 0.2, 0.05])


@pytest.mark.parametrize(
    ("seuil", "attendu"), [(0.5, 55.0), (0.3, 60.0), (0.1, 15.0), (0.0, 20.0)]
)
def test_cout_metier(seuil, attendu):
    assert cout_metier(Y, PROBA, seuil) == attendu


def test_seuil_invalide():
    with pytest.raises(ValueError):
        cout_metier(Y, PROBA, 1.5)


def test_meilleur_seuil():
    assert meilleur_seuil(Y, PROBA, [0.5, 0.3, 0.1]) == (0.1, 15.0)
