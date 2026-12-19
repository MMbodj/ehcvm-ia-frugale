# Synthèse des résultats (EHCVM 2021/22)

## Ce que l'enquête donne déjà
- Taux de pauvreté national : 37.5 % (CV 3.0 %)
- 14 régions : CV médian 8.5 % ; 28 domaines région x milieu : CV médian 12.5 %, 3 au-delà de 20 %

## Gros modèles vs petit modèle (toutes les variables)
- Régression logistique : AUC 0.886, 5 Ko, 93 paramètres, entraînement 0.05 s
- Random Forest : AUC 0.878, 19,106 Ko, 243,344 paramètres, entraînement 0.85 s
- Gradient Boosting : AUC 0.889, 475 Ko, 7,754 paramètres, entraînement 0.63 s
- Réseau de neurones : AUC 0.878, 201 Ko, 8,065 paramètres, entraînement 0.40 s

## Le questionnaire court (10 questions)
- AUC avec région et milieu seulement : 0.736 ; avec 10 questions : 0.885 ; meilleur modèle complet : 0.889
1. Combien de personnes vivent dans le ménage ?
2. Le ménage possède-t-il un ventilateur ?
3. Quel est le matériau principal du sol ?
4. Le ménage possède-t-il une télévision ?
5. Le ménage possède-t-il une voiture ?
6. Quel est le matériau principal du toit ?
7. Le ménage possède-t-il une bouteille de gaz ?
8. Quel est le statut d'occupation du logement ?
9. Le ménage possède-t-il un réfrigérateur ?
10. Le ménage possède-t-il un congélateur ?

## L'enquêteur IA (questionnaire adaptatif, ménages jamais vus)
- Arrêt à 90% de certitude : 9.7 questions en moyenne (ordre fixe : 10.5), exactitude 77 % (ordre fixe : 80 %)
- AUC après 10 questions : adaptatif 0.864, ordre fixe 0.873 ; 14,950 paramètres

## Robustesse des taux régionaux prédits (écart moyen avec le taux officiel)
- Grappes mises de côté : 0.2 points en moyenne, 0.6 au maximum, 14/14 régions dans l'IC à 90 %
- Région jamais vue : 3.5 points en moyenne, 8.6 au maximum, 12/14 régions dans l'IC à 90 %
- Vague 1 → vague 2 : 7.2 points en moyenne, 25.6 au maximum, 8/14 régions dans l'IC à 90 %

## Ciblage et équité (autant de personnes ciblées que de pauvres)
- Pauvres non retenus : 26 % au niveau national, 18 % en rural, 50 % en urbain, 88 % à Dakar