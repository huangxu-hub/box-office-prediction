# Prédiction du revenu au box-office

**Module Python for AI — Université de Tours, Master 1 Informatique (ISA)**

> Reconstruction pédagogique créée le 20 décembre 2026 avec assistance IA, à partir de la présentation fournie de Huang Xu et Guo Zhihao. Le notebook historique n'a pas été retrouvé. Le travail de reconstruction est distinct des contributions d'origine.

## Objectif et méthode

Prédire le revenu au box-office avant la sortie d'un film. Il s'agit d'une régression supervisée à partir de trois variables : budget, durée et genre principal.

```mermaid
flowchart LR
    A[Movies Metadata CSV] --> B[Nettoyage et genre principal]
    B --> C[Train 80% / test 20%]
    C --> D[Imputation et standardisation]
    C --> E[Encodage one-hot]
    D --> F[Random Forest Regressor]
    E --> F
    F --> G[MAE / RMSE / R²]
```

La reproduction suit la présentation : conversion des champs numériques, suppression des budgets et revenus non positifs, extraction du premier genre, imputation médiane de la durée, StandardScaler, OneHotEncoder et RandomForestRegressor. Les transformations apprises sont ajustées uniquement sur le train, afin d'éviter une fuite entre entraînement et test.

Choix nouveaux documentés : durée non positive traitée comme manquante, genre manquant classé Unknown, 200 arbres, graine aléatoire 42 et comparaison supplémentaire à une référence médiane. Les hyperparamètres historiques ne sont pas connus.

## Résultats des diapositives d'origine

| MAE | RMSE | R² |
| ---: | ---: | ---: |
| ≈ 10,3 millions USD | ≈ 49,3 millions USD | ≈ 0,55 |

Ces chiffres sont **ceux de la diapositive 7** de la présentation fournie. Ils n'ont pas été reproduits dans l'environnement actuel ; le fichier Kaggle original et le notebook historique ne sont pas inclus.

**Contributions mentionnées sur la diapositive 9 :**

- Huang Xu : nettoyage des données, analyse exploratoire, rédaction du rapport.
- Guo Zhihao : construction du pipeline, modélisation et évaluation.

## Installation et reproduction

Python 3.10+ avec les dépendances suivantes :

```bash
python -m pip install -r requirements.txt
```

Le jeu annoncé dans les diapositives est [The Movies Dataset (Rounak Banik, Kaggle)](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset), qui contient environ 45 000 films. Télécharger le fichier movies_metadata.csv depuis cette source et le placer dans data/ ; il n'est pas redistribué ici.

```bash
python boxoffice.py --data data/movies_metadata.csv
```

Le script produit dans outputs/real/ :

- métriques MAE, RMSE, R², effectifs train/test, statistiques de nettoyage et empreinte SHA-256 du CSV ;
- modèle ajusté, prédictions hors échantillon et résidus ;
- figures de dispersion, revenu moyen par genre, prédictions et résidus ;
- importances des variables et résumé par genre.

Un notebook de présentation, [boxoffice_reconstruction.ipynb](boxoffice_reconstruction.ipynb), illustre également les étapes. Il peut être ouvert dans Jupyter après l'installation facultative de JupyterLab. Le mode de démonstration y est explicitement activé par défaut ; passer MODE_DEMO à False pour les données réelles.

## Vérification sans Kaggle

```bash
python boxoffice.py --demo
python -m unittest discover -s tests -v
```

Le mode --demo crée 400 lignes de données **fictives** pour tester le fonctionnement du pipeline, dont deux lignes volontairement invalides. Le 20 décembre 2026, les 8 tests unitaires ont réussi ; le script a également produit les graphiques, les prédictions, les métriques et le modèle sur ces données synthétiques. Le nettoyage a conservé 398 lignes ; le découpage en a attribué 318 à l'entraînement et 80 au test. Les résultats synthétiques ne sont **pas** des performances démontrées sur des films réels.

## Organisation

| Fichier | Fonction |
| --- | --- |
| [boxoffice.py](boxoffice.py) | Nettoyage, analyse, pipeline, entraînement, métriques, export |
| [boxoffice_reconstruction.ipynb](boxoffice_reconstruction.ipynb) | Notebook pédagogique reconstruit |
| [tests/test_boxoffice.py](tests/test_boxoffice.py) | 8 vérifications, notamment les genres inconnus et l'imputation |
| [requirements.txt](requirements.txt) | Dépendances d'exécution |

## Limites

Peu de variables explicatives, dispersion des revenus, données brutes hétérogènes, biais possibles dus à l'exclusion des revenus inconnus et à la division aléatoire. La pré-validation temporelle (séparation par date de sortie) n'a pas été effectuée dans cette reconstruction. Les pistes de la présentation sont l'ajout du casting et des dates, Gradient Boosting et log(revenue). Ces améliorations ne sont pas présentées comme déjà évaluées.

Les résultats historiques ne doivent être attribués qu'à la présentation du groupe, et non à ce nouveau code.
