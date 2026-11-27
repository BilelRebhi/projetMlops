# Atelier 2 : Modularisation du Code Machine Learning (MLOps)

Ce projet permet de transformer un script Jupyter interactif en code Python modulaire, réutilisable et prêt pour l'intégration CI/CD.

---

## 📁 Structure du Projet

```text
Mlops/
│
├── model_pipeline.py         # Fonctions modulaires (prepare_data, train_model, evaluate_model, save_model, load_model)
├── main.py                   # Point d'entrée avec arguments CLI (argparse)
├── requirements.txt          # Dépendances du projet
├── Churn_Modelling.csv       # Dataset (à copier depuis votre machine / cours)
└── model.joblib              # Modèle entraîné et sauvegardé (généré automatiquement)
```

---

## 🚀 Guide d'installation et d'exécution

### 1. Préparation de l'environnement virtuel

**Sous Linux / WSL :**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Sous Windows (PowerShell) :**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

### 2. Copier le dataset dans votre environnement (Étape 02 du TP)

Si vous travaillez sous WSL :
```bash
cp /mnt/c/Users/<Votre_Nom_Utilisateur>/Desktop/MlOps/Churn_Modelling.csv ~/ml_project/
```

---

### 3. Exécution avec les arguments CLI (`main.py`)

Le script `main.py` accepte plusieurs arguments via le terminal :

#### A. Exécuter le pipeline complet (Préparation + Entraînement + Évaluation + Sauvegarde)
```bash
python main.py --action pipeline --data-path Churn_Modelling.csv
```

#### B. Tester uniquement la préparation des données
```bash
python main.py --action prepare --data-path Churn_Modelling.csv
```

#### C. Entraîner et sauvegarder le modèle
```bash
python main.py --action train --data-path Churn_Modelling.csv --model-path model.joblib --n-estimators 100
```

#### D. Évaluer un modèle déjà existant
```bash
python main.py --action evaluate --data-path Churn_Modelling.csv --model-path model.joblib
```

#### E. Afficher l'aide CLI
```bash
python main.py --help
```

---

## 🛠️ Fonctions définies dans `model_pipeline.py`

1. **`prepare_data(data_path, target_col, test_size, random_state)`** :
   - Charge le fichier CSV.
   - Supprime les identifiants inutiles (`RowNumber`, `CustomerId`, `Surname`).
   - Sépare variables catégorielles et numériques.
   - Applique le One-Hot Encoding et le StandardScaler via un `ColumnTransformer`.
   - Divise le jeu de données en sous-ensembles Train et Test.

2. **`train_model(X_train, y_train, preprocessor, n_estimators, random_state)`** :
   - Instancie un classifieur `RandomForestClassifier`.
   - Encapsule le préprocesseur et le modèle dans un `Pipeline` scikit-learn.
   - Entraîne le modèle sur le jeu d'entraînement.

3. **`evaluate_model(model, X_test, y_test)`** :
   - Prédit les classes sur `X_test`.
   - Calcule et affiche l'Accuracy, Precision, Recall, F1-Score et la matrice de confusion.

4. **`save_model(model, filepath)`** :
   - Sauvegarde l'objet pipeline complet avec `joblib.dump()`.

5. **`load_model(filepath)`** :
   - Charge un modèle sauvegardé avec `joblib.load()`.
