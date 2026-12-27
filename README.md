# supply-chain-analytics

<!-- run:start -->
## Exécution sur Google Colab
1. Ajouter les secrets `GITHUB_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`.
2. Exécuter les notebooks 01 à 05 dans l'ordre (conservés hors Git).

## Dashboard
En local, depuis la racine : `pip install -r app/requirements.txt` puis `streamlit run app/app.py`.

Sur Streamlit Community Cloud :
1. Créer une application à partir de ce dépôt, fichier principal `app/app.py`.
2. Dans les paramètres avancés, choisir Python 3.13.
3. Déployer : les dépendances viennent de `app/requirements.txt`, les données de `reports/`.

Les stocks sont simulés à partir de DataCo : valider sur des données réelles avant usage.
<!-- run:end -->
