"""Paramètres du pipeline : chemins, graine aléatoire, choix de modélisation."""
from pathlib import Path

RACINE = Path(__file__).resolve().parent
BRUT = RACINE / "data" / "brut"                 # fichiers EHCVM (.dta) fournis pour l'atelier
INTER = RACINE / "data" / "intermediaire"       # données préparées par l'étape 1
RESULTATS = RACINE / "resultats"                # tableaux CSV et grille de score
FIGURES = RACINE / "figures"                    # graphiques

FICHIER_MENAGES = "ehcvm2_hh.dta"
FICHIER_INDIVIDUS = "ehcvm2_ind.dta"

GRAINE = 2026
N_PLIS = 5                 # validation croisée par grappes
N_QUESTIONS = 10           # taille du questionnaire court retenu
MAX_QUESTIONS = 15         # longueur maximale explorée par la sélection pas à pas
N_PRESELECTION = 25        # questions candidates gardées avant la sélection pas à pas
PART_CIBLEE = 0.375        # ciblage : autant de personnes que de pauvres (37,5 %)

for d in (INTER, RESULTATS, FIGURES):
    d.mkdir(parents=True, exist_ok=True)
