"""
Tests unitaires pour le pipeline de Machine Learning (Atelier 3 ESPRIT MLOps)
"""

import os
import pytest
import pandas as pd
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model
)


@pytest.fixture
def sample_csv_path():
    """Chemin vers un fichier CSV de test."""
    if os.path.exists("Churn_Modelling_sample.csv"):
        return "Churn_Modelling_sample.csv"
    elif os.path.exists("Churn_Modelling.csv"):
        return "Churn_Modelling.csv"
    else:
        pytest.skip("Aucun fichier CSV trouvé pour les tests.")


def test_prepare_data(sample_csv_path):
    """Vérifie que prepare_data charge et divise correctement les données."""
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(
        data_path=sample_csv_path,
        target_col="Exited",
        test_size=0.2,
        random_state=42
    )
    assert len(X_train) > 0, "X_train ne doit pas être vide"
    assert len(X_test) > 0, "X_test ne doit pas être vide"
    assert len(y_train) == len(X_train), "y_train doit avoir la même taille que X_train"
    assert len(y_test) == len(X_test), "y_test doit avoir la même taille que X_test"
    assert preprocessor is not None, "Le preprocessor doit être défini"


def test_train_model(sample_csv_path):
    """Vérifie que train_model produit un modèle entraîné capable de prédire."""
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(
        data_path=sample_csv_path,
        target_col="Exited",
        test_size=0.2,
        random_state=42
    )
    model = train_model(
        X_train=X_train,
        y_train=y_train,
        preprocessor=preprocessor,
        n_estimators=10,
        random_state=42
    )
    assert model is not None, "Le modèle entraîné ne doit pas être None"
    
    predictions = model.predict(X_test)
    assert len(predictions) == len(X_test), "Le nombre de prédictions doit correspondre à X_test"


def test_evaluate_model(sample_csv_path):
    """Vérifie que evaluate_model calcule les métriques standards."""
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(
        data_path=sample_csv_path,
        target_col="Exited",
        test_size=0.2,
        random_state=42
    )
    model = train_model(X_train, y_train, preprocessor, n_estimators=10)
    metrics = evaluate_model(model, X_test, y_test)
    
    assert "accuracy" in metrics, "La métrique accuracy doit être présente"
    assert "precision" in metrics, "La métrique precision doit être présente"
    assert "recall" in metrics, "La métrique recall doit être présente"
    assert "f1_score" in metrics, "La métrique f1_score doit être présente"
    assert 0.0 <= metrics["accuracy"] <= 1.0, "L'accuracy doit être comprise entre 0 et 1"


def test_save_and_load_model(sample_csv_path, tmp_path):
    """Vérifie que save_model et load_model fonctionnent avec joblib."""
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(
        data_path=sample_csv_path,
        target_col="Exited",
        test_size=0.2,
        random_state=42
    )
    model = train_model(X_train, y_train, preprocessor, n_estimators=10)
    
    temp_model_path = str(tmp_path / "test_model.joblib")
    save_model(model, filepath=temp_model_path)
    assert os.path.exists(temp_model_path), "Le fichier sauvegardé doit exister"
    
    loaded_model = load_model(filepath=temp_model_path)
    assert loaded_model is not None, "Le modèle chargé ne doit pas être None"
    
    preds_original = model.predict(X_test)
    preds_loaded = loaded_model.predict(X_test)
    assert (preds_original == preds_loaded).all(), "Les prédictions du modèle rechargé doivent être identiques"
