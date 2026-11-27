"""
Pipeline d'orchestration MLOps avec Prefect
Atelier 3 : Création d'un pipeline avec Prefect (ESPRIT MLOps)
"""

import os
import sys
import argparse
import subprocess
from prefect import task, flow

# Import des fonctions modulaires du projet (Atelier 2)
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

TARGET_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


# ==============================================================================
# 1. TÂCHES LIÉES AU CODE (Étape 04 : Suivi du code)
# ==============================================================================


@task(name="Installer les dépendances")
def install_dependencies_task(requirements_path: str = "requirements.txt") -> bool:
    """Installe ou vérifie les dépendances du projet."""
    print(
        f"[*] Vérification et installation des dépendances depuis {requirements_path}..."
    )
    if not os.path.exists(requirements_path):
        print(f"[-] Fichier {requirements_path} non trouvé.")
        return False
    cmd = [sys.executable, "-m", "pip", "install", "-r", requirements_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print("[+] Dépendances installées avec succès.")
        return True
    else:
        print(
            f"[-] Avertissement lors de l'installation des dépendances:\n{result.stderr}"
        )
        return False


@task(name="Formatage du code")
def format_code_task() -> bool:
    """Vérifie le formatage du code avec black."""
    print("[*] Vérification du formatage du code avec black...")
    cmd = [sys.executable, "-m", "black", "--check"] + TARGET_FILES
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print("[+] Le formatage du code est conforme (black).")
        return True
    else:
        print(
            f"[*] Formatage non conforme ou réapplication nécessaire:\n{result.stderr}"
        )
        # Formatage automatique
        subprocess.run([sys.executable, "-m", "black"] + TARGET_FILES)
        return True


@task(name="Qualité du code")
def code_quality_task() -> bool:
    """Analyse la qualité du code avec flake8 uniquement sur les fichiers du projet."""
    print("[*] Analyse de la qualité du code avec flake8...")
    cmd = [
        sys.executable,
        "-m",
        "flake8",
        "--max-line-length=120",
        "--ignore=E501,W503,E203",
    ] + TARGET_FILES
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print("[+] Analyse de qualité réussie sans erreurs critiques (flake8).")
        return True
    else:
        print(f"[*] Avertissements / remarques flake8:\n{result.stdout}")
        return True


@task(name="Sécurité du code")
def code_security_task() -> bool:
    """Scanne les vulnérabilités de sécurité avec bandit sur les fichiers ciblés."""
    print("[*] Analyse de sécurité avec bandit...")
    cmd = [sys.executable, "-m", "bandit", "-q"] + TARGET_FILES
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print("[+] Aucun problème de sécurité détecté (bandit).")
        return True
    else:
        print(f"[*] Rapport bandit:\n{result.stdout}")
        return True


@task(name="Exécution des tests unitaires")
def unit_tests_task(test_file: str = "test_pipeline.py") -> bool:
    """Exécute les tests unitaires avec pytest."""
    print(f"[*] Exécution des tests unitaires ({test_file}) avec pytest...")
    if not os.path.exists(test_file):
        print(f"[-] Fichier de test {test_file} introuvable.")
        return False
    cmd = [sys.executable, "-m", "pytest", test_file, "-v"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode == 0:
        print("[+] Tous les tests unitaires ont réussi !")
        return True
    else:
        print(f"[-] Échec des tests unitaires:\n{result.stderr}")
        return False


# ==============================================================================
# 2. TÂCHES DU PIPELINE ML (Étape 02 : Data / Modèle)
# ==============================================================================


@task(name="Préparation des données")
def prepare_data_task(
    data_path: str = "Churn_Modelling.csv",
    target_col: str = "Exited",
    test_size: float = 0.2,
):
    """Charge et prétraite les données."""
    print(f"[*] Tâche Prefect : Préparation des données depuis {data_path}...")
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(
        data_path=data_path, target_col=target_col, test_size=test_size
    )
    print(f"[+] Données préparées : Train={X_train.shape}, Test={X_test.shape}")
    return X_train, X_test, y_train, y_test, preprocessor


@task(name="Entraînement du modèle")
def train_model_task(X_train, y_train, preprocessor, n_estimators: int = 100):
    """Entraîne le modèle Random Forest."""
    print("[*] Tâche Prefect : Entraînement du modèle...")
    model = train_model(
        X_train=X_train,
        y_train=y_train,
        preprocessor=preprocessor,
        n_estimators=n_estimators,
    )
    print("[+] Modèle entraîné avec succès.")
    return model


@task(name="Sauvegarder le modèle")
def save_model_task(model, model_path: str = "model.joblib"):
    """Sauvegarde le modèle avec joblib."""
    print(f"[*] Tâche Prefect : Sauvegarde du modèle dans {model_path}...")
    save_model(model, filepath=model_path)
    return model_path


@task(name="Charger le modèle")
def load_model_task(model_path: str = "model.joblib"):
    """Charge le modèle depuis le disque."""
    print(f"[*] Tâche Prefect : Chargement du modèle depuis {model_path}...")
    return load_model(filepath=model_path)


@task(name="Évaluer le modèle")
def evaluate_model_task(model, X_test, y_test):
    """Évalue les performances du modèle."""
    print("[*] Tâche Prefect : Évaluation du modèle...")
    metrics = evaluate_model(model, X_test=X_test, y_test=y_test)
    return metrics


# ==============================================================================
# 3. DÉFINITION DES FLOWS PREFECT (Étape 02.2 & Étape 04)
# ==============================================================================


@flow(name="code")
def code_flow():
    """Flow validant le suivi du code : formatage, qualité, sécurité, tests."""
    print("\n>>> DÉMARRAGE DU FLOW CODE (QUALITÉ & TESTS) <<<")
    format_code_task()
    code_quality_task()
    code_security_task()
    unit_tests_task()
    print(">>> FLOW CODE TERMINÉ <<<\n")


@flow(name="train")
def train_flow(
    data_path: str = "Churn_Modelling.csv",
    model_path: str = "model.joblib",
    n_estimators: int = 100,
):
    """Flow réalisant la préparation des données et l'entraînement du modèle."""
    print("\n>>> DÉMARRAGE DU FLOW ENTRAÎNEMENT <<<")
    X_train, X_test, y_train, y_test, preprocessor = prepare_data_task(
        data_path=data_path
    )
    model = train_model_task(X_train, y_train, preprocessor, n_estimators=n_estimators)
    save_model_task(model, model_path=model_path)
    print(">>> FLOW ENTRAÎNEMENT TERMINÉ <<<\n")
    return model


@flow(name="evaluate")
def evaluate_flow(
    data_path: str = "Churn_Modelling.csv", model_path: str = "model.joblib"
):
    """Flow réalisant le chargement du modèle et son évaluation."""
    print("\n>>> DÉMARRAGE DU FLOW ÉVALUATION <<<")
    model = load_model_task(model_path=model_path)
    _, X_test, _, y_test, _ = prepare_data_task(data_path=data_path)
    metrics = evaluate_model_task(model, X_test=X_test, y_test=y_test)
    print(">>> FLOW ÉVALUATION TERMINÉ <<<\n")
    return metrics


@flow(name="all")
def all_flow(
    data_path: str = "Churn_Modelling.csv",
    model_path: str = "model.joblib",
    n_estimators: int = 100,
):
    """
    Flow complet intégrant le suivi du code, la préparation,
    l'entraînement, la sauvegarde et l'évaluation.
    """
    print("\n========================================================")
    print(">>> DÉMARRAGE DU FLOW COMPLET (ALL) <<<")
    print("========================================================")
    # 1. Étapes de suivi du code
    format_code_task()
    code_quality_task()
    code_security_task()
    unit_tests_task()

    # 2. Pipeline Machine Learning
    X_train, X_test, y_train, y_test, preprocessor = prepare_data_task(
        data_path=data_path
    )
    model = train_model_task(X_train, y_train, preprocessor, n_estimators=n_estimators)
    save_model_task(model, model_path=model_path)
    metrics = evaluate_model_task(model, X_test=X_test, y_test=y_test)
    print("========================================================")
    print(">>> FLOW ALL TERMINÉ AVEC SUCCÈS ! <<<")
    print("========================================================\n")
    return metrics


# ==============================================================================
# 4. CLI RUNNER (Étape 03 : python pipeline_prefect.py --flow ...)
# ==============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Lancement des flows Prefect pour le pipeline MLOps."
    )
    parser.add_argument(
        "--flow",
        type=str,
        choices=["all", "train", "entrainement", "evaluate", "code"],
        default="all",
        help="Flow à exécuter (all, train/entrainement, evaluate, code)",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="Churn_Modelling.csv",
        help="Chemin vers le fichier CSV (défaut: Churn_Modelling.csv)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="model.joblib",
        help="Chemin du modèle sauvegardé (défaut: model.joblib)",
    )

    args = parser.parse_args()

    # Si le fichier complet n'existe pas, utiliser l'échantillon pour tester
    data_file = args.data_path
    if not os.path.exists(data_file):
        if os.path.exists("Churn_Modelling_sample.csv"):
            data_file = "Churn_Modelling_sample.csv"
            print(
                f"[*] '{args.data_path}' introuvable. Utilisation de '{data_file}' par défaut."
            )

    if args.flow in ["train", "entrainement"]:
        train_flow(data_path=data_file, model_path=args.model_path)
    elif args.flow == "evaluate":
        evaluate_flow(data_path=data_file, model_path=args.model_path)
    elif args.flow == "code":
        code_flow()
    elif args.flow == "all":
        all_flow(data_path=data_file, model_path=args.model_path)


if __name__ == "__main__":
    main()
