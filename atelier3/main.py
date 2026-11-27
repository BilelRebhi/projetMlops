"""
Script principal d'exécution du pipeline de Machine Learning via CLI
Atelier 2 : Modularisation du Code (ESPRIT MLOps)
"""

import argparse
import sys
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline MLOps modulaire pour l'entraînement et l'évaluation de modèle."
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default="Churn_Modelling.csv",
        help="Chemin vers le fichier de données CSV (ex: Churn_Modelling.csv)",
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default="Exited",
        help="Nom de la colonne cible (ex: Exited)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="model.joblib",
        help="Chemin de sauvegarde / chargement du modèle joblib",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion de l'échantillon de test (ex: 0.2)",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Nombre d'estimateurs pour le RandomForest",
    )

    # Actions CLI
    parser.add_argument(
        "--action",
        type=str,
        choices=["prepare", "train", "evaluate", "pipeline"],
        default="pipeline",
        help="Action à exécuter : 'prepare', 'train', 'evaluate', ou 'pipeline' complet (défaut: pipeline)",
    )

    args = parser.parse_args()

    print(f"[*] Démarrage de l'action : {args.action}")

    if args.action == "prepare":
        print(f"[*] Préparation des données depuis : {args.data_path}")
        X_train, X_test, y_train, y_test, preprocessor = prepare_data(
            data_path=args.data_path,
            target_col=args.target_col,
            test_size=args.test_size,
        )
        print(f"[+] Données préparées avec succès.")
        print(f"    - Dimensions X_train : {X_train.shape}")
        print(f"    - Dimensions X_test  : {X_test.shape}")

    elif args.action == "train":
        print(f"[*] Entraînement du modèle...")
        X_train, X_test, y_train, y_test, preprocessor = prepare_data(
            data_path=args.data_path,
            target_col=args.target_col,
            test_size=args.test_size,
        )
        model = train_model(
            X_train=X_train,
            y_train=y_train,
            preprocessor=preprocessor,
            n_estimators=args.n_estimators,
        )
        save_model(model, filepath=args.model_path)

    elif args.action == "evaluate":
        print(f"[*] Chargement et évaluation du modèle : {args.model_path}")
        model = load_model(filepath=args.model_path)
        _, X_test, _, y_test, _ = prepare_data(
            data_path=args.data_path,
            target_col=args.target_col,
            test_size=args.test_size,
        )
        evaluate_model(model, X_test=X_test, y_test=y_test)

    elif args.action == "pipeline":
        print(
            "[*] Exécution du pipeline complet (prepare -> train -> evaluate -> save)..."
        )
        # 1. Préparation
        X_train, X_test, y_train, y_test, preprocessor = prepare_data(
            data_path=args.data_path,
            target_col=args.target_col,
            test_size=args.test_size,
        )
        # 2. Entraînement
        model = train_model(
            X_train=X_train,
            y_train=y_train,
            preprocessor=preprocessor,
            n_estimators=args.n_estimators,
        )
        # 3. Évaluation
        evaluate_model(model, X_test=X_test, y_test=y_test)
        # 4. Sauvegarde
        save_model(model, filepath=args.model_path)
        print("[+] Pipeline terminé avec succès !")


if __name__ == "__main__":
    main()
