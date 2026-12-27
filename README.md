# Supply Chain Analytics — Pilotage, prévision et optimisation des stocks

[![Application Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://supply-chain-analytics-by-msja.streamlit.app/)

**Application en ligne : [supply-chain-analytics-by-msja.streamlit.app](https://supply-chain-analytics-by-msja.streamlit.app/)** (KPIs, matrice ABC/XYZ, prévisions backtestées et simulateur de politique de stock)

Ce projet exploite le jeu de données DataCo (~180 519 lignes de commandes), complété par un simulateur de stocks journaliers, pour piloter le service, prévoir la demande hebdomadaire par produit et dimensionner les stocks. La chaîne repose sur Polars, DuckDB, StatsForecast, LightGBM, Great Tables et Streamlit.

L'objectif initial est de réduire 15 % de ruptures et 30 % de surstocks, pour un impact estimé à 5 M€/an, avec un taux de service cible de 95 %. Les résultats ci-dessous viennent d'une simulation : ils ne démontrent pas l'atteinte de cet objectif en conditions réelles.

## Résultats

Les chiffres proviennent des artefacts de `reports/`, produits par les notebooks. La ligne « 9 séries actives » est recalculée à partir de `reports/forecast_predictions.parquet`.

### Prévision de la demande

Backtest à origine glissante, horizon de 4 semaines, test sur 12 semaines (du 3 juillet au 24 septembre 2017), 54 produits couvrant 92,8 % de la demande future.

| Modèle | WAPE (54 séries) | MAE (54 séries) | WAPE (9 séries actives) | MAE (9 séries actives) |
|---|---:|---:|---:|---:|
| SeasonalNaive (baseline) | 25,2 % | 10,21 | 11,0 % | 26,66 |
| Moyenne mobile 4 semaines | 8,8 % | 3,56 | 8,8 % | 21,34 |
| AutoETS | 11,1 % | 4,49 | 7,3 % | 17,84 |
| AutoARIMA | 12,0 % | 4,85 | 7,3 % | 17,77 |
| LightGBM | 11,7 % | 4,73 | 11,7 % | 28,37 |
| TSB (intermittent) | 8,5 % | 3,46 | 7,8 % | 18,86 |
| ADIDA (intermittent) | 9,8 % | 3,96 | 7,4 % | 17,88 |
| CrostonOptimized (intermittent) | 21,5 % | 8,70 | 7,4 % | 17,88 |
| **Sélection par segment** | **8,7 %** | **3,51** | **8,7 %** | **21,07** |

Les 9 séries actives sont les segments AX et BX. Les 45 séries CX n'ont aucune demande sur la période de test.

### Par segment ABC/XYZ (calculé sur le train)

| Segment | Produits | Modèle retenu en validation | WAPE / MAE retenu | WAPE / MAE SeasonalNaive |
|---|---:|---|---:|---:|
| AX | 7 | Moyenne mobile | 9,0 % / 23,54 | 10,3 % / 26,79 |
| BX | 2 | AutoARIMA | 6,8 % / 12,44 | 14,4 % / 26,21 |
| CX | 45 | LightGBM | non défini / 0,00 | non défini / 6,91 |

Aucun produit n'est classé Z sur le train : les modèles intermittents sont évalués à titre de comparaison, sans être candidats à la sélection.

### KPIs supply chain

| Indicateur (commandes avant octobre 2017) | Valeur |
|---|---:|
| OTIF (proxy) | 40,9 % |
| Taux de retard | 57,3 % |
| Taux de marge | 12,0 % |

| Mode d'expédition | Taux de retard | OTIF |
|---|---:|---:|
| Standard Class | 39,9 % | 57,5 % |
| Same Day | 47,8 % | 49,9 % |
| Second Class | 79,9 % | 19,2 % |
| First Class | 100,0 % | 0,0 % |

### Politique de stock simulée

| Indicateur (54 produits, z = 1,645) | Référence | Optimisée |
|---|---:|---:|
| Jours-produit en rupture | 0,0 % | 0,0 % |
| Jours-produit en surstock | 3,0 % | 83,3 % |
| Fill rate | 100,0 % | 100,0 % |
| Coût annualisé | 156 186 € | 77 697 € |

| Dimensionnement au début du test | Valeur |
|---|---:|
| Stock de sécurité total | 1 240 unités |
| ROP cumulé | 4 380 unités |
| EOQ médiane (54 produits) | 1 unité |
| EOQ médiane (9 produits actifs) | 256 unités |
| Économies annuelles simulées | 78 489 € (50,3 %) |

| Délai d'approvisionnement | Économies annuelles simulées |
|---|---:|
| Observé (proxy d'expédition client) | 78 489 € |
| 7 jours | 89 948 € |
| 14 jours | 92 468 € |
| 28 jours | 101 985 € |

Appliqué aux 5 M€/an, le taux de 50,3 % donnerait 2,5 M€. Cette extrapolation est illustrative et ne constitue pas une estimation d'économies.

### Analyse des écarts

- **Gain face à la baseline :** la réduction de WAPE de 65,6 % sur 54 séries est gonflée par les 45 produits sans demande, que SeasonalNaive continue de prévoir. Sur les 9 produits actifs, elle est d'environ 21 %. Face à la moyenne mobile, le gain global n'est que de 1,2 %.
- **Choix des modèles :** sur les produits actifs en test, AutoARIMA et AutoETS font mieux que la sélection retenue en validation. LightGBM ne bat pas la baseline.
- **Surstock :** le taux de 83,3 % vient entièrement des 45 produits CX (45 sur 54), pour lesquels la politique conserve un petit stock sans demande. Sur les 9 produits actifs, le surstock simulé passe de 18,1 % à 0,0 %.
- **Économies :** elles viennent des 9 produits actifs (80 615 €), moins un surcoût de 2 126 € sur les CX. La référence commande 56 jours de demande : le gain dépend fortement de ce choix.
- **Niveau de service :** aucune rupture dans les deux politiques à `z = 1,645`. Sur la grille testée, le coût simulé le plus bas est obtenu à `z = 1,0` (70 106 €).
- **Expédition :** First Class et Second Class concentrent les retards. Il faut vérifier les délais planifiés de DataCo avant d'en tirer une conclusion opérationnelle.

## Architecture

```
DataCo CSV (Kaggle)
        |
        v
Polars / DuckDB  ──>  KPIs (OTIF, retards, marge) + simulation de stocks
        |
        v
ABC/XYZ (train)  +  StatsForecast / LightGBM (backtest glissant)
        |
        v
Stock de sécurité / ROP / EOQ  ──>  simulation de politique
        |
        v
Great Tables (rapport HTML)  /  Streamlit + Plotly (application)
```

## Structure du dépôt

```
supply-chain-analytics/
├── app/
│   ├── app.py
│   └── requirements.txt
├── data/                  # non versionné
├── notebooks/             # 01 à 05
├── reports/               # métriques, exports parquet, rapport exécutif
├── src/
│   ├── metrics.py
│   ├── forecasting.py
│   ├── inventory.py
│   └── reporting.py
├── tests/
├── pyproject.toml
├── LICENSE
└── README.md
```

## Utilisation

Application en ligne : https://supply-chain-analytics-by-msja.streamlit.app/

### Installation avec `uv`

```bash
git clone https://github.com/Andyjr29/supply-chain-analytics.git
cd supply-chain-analytics
uv sync
uv run streamlit run app/app.py
```

### Installation avec `pip`

```bash
git clone https://github.com/Andyjr29/supply-chain-analytics.git
cd supply-chain-analytics
python -m venv .venv
source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install polars duckdb pyarrow numpy pandas statsforecast lightgbm great-tables plotly streamlit kaggle pytest ruff
streamlit run app/app.py
```

### Contrôle qualité

```bash
ruff check . && pytest -q
```

Avec `uv` : `uv run ruff check . && uv run pytest -q`.

### Notebooks

Sur Google Colab, ajouter les secrets `GITHUB_TOKEN`, `KAGGLE_USERNAME` et `KAGGLE_KEY`, puis exécuter les notebooks dans l'ordre des étapes.

## Méthodologie

- **Découpage temporel :** validation puis test, 3 origines chacun, en backtesting glissant. Chaque prévision n'utilise que les semaines antérieures à son origine.
- **Segmentation :** ABC sur le chiffre d'affaires cumulé (80 % / 95 %), XYZ sur le coefficient de variation mensuel (0,5 / 1,0), recalculés uniquement sur `train`.
- **Demande intermittente :** Croston, TSB et ADIDA deviennent candidats pour les segments Z dont l'intervalle moyen entre demandes atteint 1,32.
- **Stock de sécurité :** `SS = z × √((L + R)/7 × σ² + d² × σ_L²)`, avec `z = 1,645`, `L` le délai et `R = 7` jours la période de revue. `σ` est la RMSE hebdomadaire en validation, `d` la demande journalière prévue et `σ_L` l'écart-type du délai.
- **Point de commande :** `ROP = d × (L + R) + SS`.
- **Quantité économique :** `EOQ = √(2 × D × S / H)`, avec `D` la demande annuelle, `S = 50 €` par commande et `H = 25 %` du coût unitaire par an.
- **Hypothèses économiques :** coût unitaire égal à 70 % du prix de vente, coût de rupture égal à la marge unitaire, montants DataCo lus en euros (1:1).
- **Référence simulée :** moyenne mobile sur 28 jours, sans stock de sécurité, commandes de 56 jours de demande.

## Limites 

- Les stocks journaliers sont simulés : DataCo ne contient aucun stock physique.
- Le délai « observé » est celui de l'expédition vers le client, pas le délai fournisseur.
- Les coûts de commande, de possession et de rupture sont des hypothèses.
- L'OTIF est un proxy : « In-Full » signifie commande ni annulée ni suspectée de fraude.
- Les 45 produits sans demande en test ne sont pas détectés comme inactifs. Une règle de fin de vie doit précéder le calcul du stock.
- Le test ne couvre que 12 semaines et 9 produits actifs, et les coûts sont annualisés.
- Les produits lancés après le début de la validation sont exclus.
- À collecter en priorité : stocks journaliers par entrepôt, délais fournisseurs réels et coûts complets de commande, de possession et de rupture.

## Auteur

**Anderson SIMO**
- GitHub : [@Andyjr29](https://github.com/Andyjr29)
- LinkedIn : [Anderson SIMO](https://www.linkedin.com/in/anderson-simo-987b7a227/)

## Licence

MIT

Données utilisées :
- **DataCo Smart Supply Chain for Big Data Analysis** (via Kaggle) : jeu de données historique de commandes (~180 519 lignes, 53 variables) complété par une simulation Python de niveaux de stock journaliers et réapprovisionnements.
