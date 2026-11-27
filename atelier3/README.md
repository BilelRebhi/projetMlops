# Atelier 3 : Création d'un Pipeline MLOps avec Prefect

Ce projet implémente l'orchestration complète d'un pipeline MLOps avec **Prefect**, incluant le suivi de la qualité du code, la sécurité, les tests unitaires, l'entraînement, l'évaluation et la planification (déploiement).

---

## 📁 Fichiers du Projet

```text
atelier3/ (ou Mlops/)
│
├── model_pipeline.py          # Fonctions ML modulaires (prepare_data, train_model, evaluate_model, ...)
├── main.py                    # Script CLI de base (Atelier 2)
├── pipeline_prefect.py        # Définition des @task et @flow Prefect (all, train, evaluate, code)
├── test_pipeline.py           # Tests unitaires avec pytest
├── deploiement_prefect.py     # Automatisation et planification quotidienne (Étape 05)
├── requirements.txt           # Dépendances (prefect, pytest, black, flake8, bandit, scikit-learn, ...)
├── Churn_Modelling.csv        # Données complètes
└── .gitignore                 # Exclusion des fichiers venv, cache, etc.
```

---

## 🛠️ Étape 01 : Installer l'environnement

Activez votre environnement virtuel puis installez les outils de l'Atelier 3 :

```cmd
venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🚀 Étape 02, 03 & 04 : Exécution des Flows Prefect

Le fichier `pipeline_prefect.py` permet d'exécuter différents flows via l'argument `--flow` :

### 1. Flow complet (`all`) :
Exécute le suivi du code (formatage, qualité, sécurité, tests) puis le pipeline ML (préparation, entraînement, sauvegarde, évaluation) :
```cmd
python pipeline_prefect.py --flow all
```

### 2. Flow entraînement (`train` ou `entrainement`) :
Prépare les données, entraîne le modèle et le sauvegarde sous `model.joblib` :
```cmd
python pipeline_prefect.py --flow train
```

### 3. Flow évaluation (`evaluate`) :
Charge le modèle sauvegardé et évalue ses performances :
```cmd
python pipeline_prefect.py --flow evaluate
```

### 4. Flow suivi du code seul (`code`) :
Lance uniquement les vérifications de formatage (`black`), qualité (`flake8`), sécurité (`bandit`) et tests unitaires (`pytest`) :
```cmd
python pipeline_prefect.py --flow code
```

---

## ⏰ Étape 05 : Automatisation et Planification (3 Terminaux)

Pour tester l'automatisation avec Prefect Server et son UI :

### 🖥️ Terminal 1 : Démarrer le serveur et l'interface Prefect
```cmd
prefect server start
```
👉 Accédez à l'interface web dans votre navigateur : **http://localhost:4200**

### 🖥️ Terminal 2 : Démarrer le worker / service de déploiement
Configurez l'API locale et lancez le script de déploiement :
```cmd
prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
python deploiement_prefect.py
```
*(Ce terminal reste ouvert et attend les ordres d'exécution).*

### 🖥️ Terminal 3 : Déclencher les exécutions manuellement
Affichez les déploiements enregistrés :
```cmd
prefect deployment ls
```

Déclenchez un déploiement :
```cmd
prefect deployment run "all/ml-pipeline-all"
```
ou :
```cmd
prefect deployment run "train/ml-pipeline-train"
```

---

## 🌐 Étape 06 : Création d'un Repo Git Remote

Pour versionner le projet sur GitHub ou GitLab :

```bash
git init
git add .
git commit -m "Atelier 3: Pipeline Prefect complet avec tests et déploiements"
git branch -M main
git remote add origin <URL_DE_VOTRE_REPO_GITHUB>
git push -u origin main
```
