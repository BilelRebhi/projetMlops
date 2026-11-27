"""
Pipeline de Machine Learning Modulaire
Atelier 2 : Modularisation du Code (ESPRIT MLOps)
"""

import os
import joblib
import pandas as pd
from typing import Tuple, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


def prepare_data(
    data_path: str,
    target_col: str = "Exited",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[Any, Any, Any, Any, Any]:
    """
    Charge et prétraite les données.

    Args:
        data_path (str): Chemin vers le fichier CSV.
        target_col (str): Nom de la colonne cible (par défaut: 'Exited').
        test_size (float): Proportion de données de test (par défaut: 0.2).
        random_state (int): Graine aléatoire pour la reproductibilité.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ColumnTransformer]:
            X_train, X_test, y_train, y_test, preprocessor
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Le fichier de données '{data_path}' n'a pas été trouvé."
        )

    df = pd.read_csv(data_path)

    # Suppression des colonnes d'identifiants non pertinentes si présentes
    cols_to_drop = [
        col for col in ["RowNumber", "CustomerId", "Surname"] if col in df.columns
    ]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    if target_col not in df.columns:
        raise ValueError(f"La colonne cible '{target_col}' est absente des données.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Séparation des colonnes catégorielles et numériques
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    # Création du préprocesseur
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                categorical_cols,
            ),
        ]
    )

    # Division train / test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test, preprocessor


def train_model(
    X_train: Any,
    y_train: Any,
    preprocessor: ColumnTransformer = None,
    n_estimators: int = 100,
    random_state: int = 42,
) -> Pipeline:
    """
    Entraîne le modèle de Machine Learning encapsulé dans un Pipeline avec le préprocesseur.

    Args:
        X_train: Données d'entraînement des variables explicatives.
        y_train: Variable cible d'entraînement.
        preprocessor (ColumnTransformer): Préprocesseur de colonnes.
        n_estimators (int): Nombre d'arbres pour le RandomForest.
        random_state (int): Graine aléatoire.

    Returns:
        Pipeline: Modèle complet entraîné.
    """
    classifier = RandomForestClassifier(
        n_estimators=n_estimators, random_state=random_state
    )

    if preprocessor is not None:
        model = Pipeline(
            steps=[("preprocessor", preprocessor), ("classifier", classifier)]
        )
    else:
        model = classifier

    model.fit(X_train, y_train)
    return model


def evaluate_model(model: Any, X_test: Any, y_test: Any) -> Dict[str, Any]:
    """
    Évalue les performances du modèle sur les données de test.

    Args:
        model: Modèle entraîné.
        X_test: Données de test explicatives.
        y_test: Vraies valeurs de la variable cible.

    Returns:
        Dict[str, Any]: Dictionnaire contenant les métriques d'évaluation.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
    }

    print("\n" + "=" * 40)
    print(" RÉSULTATS DE L'ÉVALUATION ")
    print("=" * 40)
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-Score  : {metrics['f1_score']:.4f}")
    print("\nRapport de classification :")
    print(metrics["classification_report"])
    print("=" * 40 + "\n")

    return metrics


def save_model(model: Any, filepath: str = "model.joblib") -> None:
    """
    Sauvegarde le modèle entraîné avec joblib.

    Args:
        model: Modèle ou Pipeline à sauvegarder.
        filepath (str): Chemin du fichier de destination.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"[+] Modèle sauvegardé avec succès dans : {filepath}")


def load_model(filepath: str = "model.joblib") -> Any:
    """
    Charge un modèle sauvegardé depuis un fichier joblib.

    Args:
        filepath (str): Chemin du fichier du modèle.

    Returns:
        Any: Modèle chargé.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Le fichier modèle '{filepath}' n'existe pas.")

    model = joblib.load(filepath)
    print(f"[+] Modèle chargé avec succès depuis : {filepath}")
    return model
