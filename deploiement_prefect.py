"""
Script de déploiement et de planification des flows Prefect
Atelier 3 : Création d'un pipeline avec Prefect (ESPRIT MLOps - Étape 05)
"""

import sys
from pipeline_prefect import all_flow, train_flow, evaluate_flow

def deploy():
    print("[*] Configuration et création des déploiements Prefect...")

    try:
        # Méthode moderne Prefect (Prefect 2.14+ / Prefect 3.x)
        # Déploiement planifié une fois par jour à 02:00 AM ("0 2 * * *")
        deploy_all = all_flow.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",
            tags=["full-pipeline", "mlops"],
            description="Exécute l'intégralité du pipeline MLOps une fois par jour."
        )

        deploy_train = train_flow.to_deployment(
            name="ml-pipeline-train",
            tags=["train", "mlops"],
            description="Entraîne le modèle sur demande."
        )

        deploy_evaluate = evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate",
            tags=["evaluation", "mlops"],
            description="Évalue le modèle courant."
        )

        print("[+] Déploiements configurés :")
        print("    - all/ml-pipeline-all (Planifié tous les jours à 02:00)")
        print("    - train/ml-pipeline-train")
        print("    - evaluate/ml-pipeline-evaluate")
        print("[*] Lancement du service / worker Prefect (en écoute des exécutions)...")
        print("[*] Appuyez sur Ctrl+C pour arrêter le worker.")

        # Lancement simultané des déploiements pour écouter les déclenchements
        from prefect import serve
        serve(deploy_all, deploy_train, deploy_evaluate)

    except Exception as e:
        print(f"[*] Alternative standard Prefect Deployment: {e}")
        try:
            from prefect.deployments import Deployment
            from prefect.server.schemas.schedules import CronSchedule

            d_all = Deployment.build_from_flow(
                flow=all_flow,
                name="ml-pipeline-all",
                schedule=CronSchedule(cron="0 2 * * *"),
                tags=["full-pipeline", "mlops"]
            )
            d_all.apply()

            d_train = Deployment.build_from_flow(
                flow=train_flow,
                name="ml-pipeline-train",
                tags=["train", "mlops"]
            )
            d_train.apply()

            d_eval = Deployment.build_from_flow(
                flow=evaluate_flow,
                name="ml-pipeline-evaluate",
                tags=["evaluation", "mlops"]
            )
            d_eval.apply()

            print("[+] Déploiements enregistrés avec succès sur le serveur Prefect.")
        except Exception as err:
            print(f"[-] Erreur lors du déploiement : {err}")
            sys.exit(1)


if __name__ == "__main__":
    deploy()
