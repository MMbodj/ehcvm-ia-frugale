# Mesurer la pauvreté avec 10 questions

**Atelier IndabaX Sénégal 2026** · Mamadou Mbodj · IA et modélisation statistique : combler le *gap* de données pour de meilleures décisions de politiques publiques.
Thème de la conférence : *L'IA frugale pour la souveraineté technologique de l'Afrique*.

L'EHCVM mesure la pauvreté avec précision, mais elle est longue, coûteuse et rare. Entre deux éditions, les décideurs manquent de chiffres à jour.
Ce pipeline apprend de l'EHCVM 2021/22 un **petit modèle** qui estime le risque de pauvreté à partir de **10 questions simples**.
Il vérifie ensuite si ce modèle est assez fiable pour décider, et pour qui il se trompe.

Puis une petite IA va plus loin : un **enquêteur adaptatif** qui choisit lui-même, ménage par ménage, la question la plus informative.

Tout tourne en environ une minute sur un ordinateur portable : pas de GPU, pas de cloud, uniquement des outils libres.

## Lancer

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MMbodj/ehcvm-ia-frugale/blob/main/lancer_dans_colab.ipynb)
&nbsp; **Démo en ligne :** https://mmbodj.github.io/ehcvm-ia-frugale/demo/enqueteur_ia.html

En local :
```bash
pip install -r requirements.txt
python run_pipeline.py                 # tout le pipeline (~1 min)
python run_pipeline.py --etapes 4 5    # seulement certaines étapes
```

Sur Google Colab :
```
!git clone https://github.com/MMbodj/ehcvm-ia-frugale.git
%cd ehcvm-ia-frugale
!python run_pipeline.py
```

## Le pipeline

| Étape | Script | Ce qu'il fait | Sorties |
|---|---|---|---|
| 1 | `pipeline/s01_preparer.py` | Charge les fichiers ménage et individus, ajoute grappe, poids et vague, contrôle le taux national (37,5 %) | `data/intermediaire/menages.csv` |
| 2 | `pipeline/s02_estimations_directes.py` | Taux de pauvreté national, régional et région × milieu, avec leur précision (plan de sondage) | `resultats/02_*.csv`, `figures/02_*.png` |
| 3 | `pipeline/s03_comparer_modeles.py` | Régression logistique, Random Forest, Gradient Boosting, réseau de neurones : performance, temps, taille | `resultats/03_*.csv`, `figures/03_*.png` |
| 4 | `pipeline/s04_selection_questions.py` | Sélection pas à pas des questions les plus utiles, courbe performance / nombre de questions | `resultats/04_*`, `figures/04_*.png` |
| 5 | `pipeline/s05_modele_court.py` | Modèle à 10 questions traduit en **grille de score** sur une page | `resultats/05_grille_score.md`, `05_modele_court.json` |
| 6 | `pipeline/s06_enqueteur_ia.py` | **Enquêteur IA** : entraînement par masquage, choix des questions par gain d'information, comparaison avec l'ordre fixe, génération de la démo | `resultats/06_*`, `figures/06_*.png`, `demo/enqueteur_ia.html` |
| 7 | `pipeline/s07_robustesse.py` | Taux régionaux prédits vs officiels : grappes mises de côté, région jamais vue, vague 1 → vague 2 | `resultats/07_*.csv`, `figures/07_*.png` |
| 8 | `pipeline/s08_equite_ciblage.py` | Erreurs de ciblage par milieu et par région | `resultats/08_*.csv`, `figures/08_*.png` |
| 9 | `pipeline/s09_synthese.py` | Chiffres clés réunis dans un seul fichier | `resultats/synthese.md` |

`pipeline/enqueteur.py` contient le cœur de l'enquêteur IA (codage des réponses, passe avant du réseau, gain d'information).
`config.py` regroupe les paramètres (nombre de questions, graine aléatoire…). `pipeline/commun.py` contient le catalogue des questions et les fonctions partagées.

## La démo : l'enquêteur IA

Ouvrez `demo/enqueteur_ia.html` dans un navigateur : aucune installation, aucune connexion.
Choisissez une région et un milieu, puis répondez. À chaque étape, l'IA affiche la probabilité que le ménage soit pauvre et explique pourquoi elle pose la question suivante.

- Un **devin** (réseau de neurones, 64 neurones cachés) prédit les réponses encore inconnues ; un **juge** (régression logistique) estime le risque de pauvreté. Tous deux sont entraînés sur des réponses masquées au hasard, comme les modèles de langage.
- La question suivante est celle qui maximise le **gain d'information** attendu. L'entretien s'arrête à 90 % de certitude.
- Résultat honnête : l'IA tranche plus vite les cas faciles, mais ne bat pas un ordre fixe bien choisi, et près de la moitié des ménages restent ambigus même après 15 questions.

## Données

`data/brut/ehcvm2_hh.dta` (7 120 ménages) et `data/brut/ehcvm2_ind.dta` (63 530 individus) : EHCVM 2021/22, ANSD.
Ces fichiers sont partagés publiquement avec autorisation, pour cet atelier. Citez la source (ANSD, EHCVM 2021/22) en cas de réutilisation.

## À savoir pour bien lire les résultats

- La validation se fait toujours par **grappes entières** mises de côté, pour ne pas surestimer la performance.
- La sélection des questions (étape 4) utilise les mêmes données que l'évaluation : l'AUC du questionnaire court est donc légèrement optimiste.
- À l'étape 6, le test « grappes mises de côté » est presque parfait par construction : le modèle connaît la région. Les deux autres tests sont plus exigeants.
- Les équipements du ménage évoluent lentement. Un tel modèle ne capte pas bien les chocs rapides (prix, soudure) : il doit être recalibré à chaque nouvelle enquête.

## Références

- Banque mondiale, SWIFT (Survey of Well-being via Instant and Frequent Tracking) : estimer la pauvreté avec 10 à 15 questions.
- ANSD (2024). Rapport final EHCVM 2021-2022 Sénégal.
