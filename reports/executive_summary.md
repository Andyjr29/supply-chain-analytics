# Résumé exécutif

## Service (historique DataCo)
- OTIF (proxy) : 40.9% ; taux de retard : 57.3%
- Taux de marge : 12.0%

## Prévision (test, horizon 4 semaines)
- Sélection ABC/XYZ : WAPE 8.7%, MAE 3.51
- SeasonalNaive : WAPE 25.2%, MAE 10.21
- Réduction du WAPE vs SeasonalNaive : +65.6%
- Réduction du WAPE vs meilleure baseline simple (WindowAverage) : +1.2%

## Inventaire (simulation)
- Stock de sécurité total : 1,240 unités ; ROP cumulé : 4,380 ; EOQ médiane : 1
- Jours-SKU en rupture : 0.0% → 0.0%
- Jours-SKU en surstock : 3.0% → 83.3%
- Gain annuel simulé : 78,489 € (+50.3%) ; négatif = surcoût
- Extrapolation illustrative sur 5 M€/an : 2,512,682 €

Le gain est mesuré face à une référence construite. Il ne démontre pas une économie réelle sur les 5 M€.

## Données réelles à collecter
- [ ] **Stocks** : Stock physique, réservé et en transit (Jour × SKU × entrepôt)
- [ ] **Demande** : Demande non servie et reliquats (Jour × SKU × entrepôt)
- [ ] **Fournisseurs** : Dates de commande, promesse et réception, quantités reçues (Ligne de commande d'achat)
- [ ] **Coût de commande** : Passation, transport, réception, contrôle (Commande × fournisseur)
- [ ] **Coût de possession** : Capital, entreposage, assurance, obsolescence, casse (SKU × an)
- [ ] **Coût de rupture** : Marge perdue, pénalités, expédition urgente, clients perdus (Événement de rupture)
- [ ] **Contraintes** : Quantités minimales, colisage, capacité, péremption (SKU × fournisseur × entrepôt)
- [ ] **Politique actuelle** : Règles de réapprovisionnement et commandes passées (SKU × entrepôt)
