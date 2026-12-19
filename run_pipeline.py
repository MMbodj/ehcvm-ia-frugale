"""
Lance tout le pipeline :   python run_pipeline.py
Une ou plusieurs étapes :  python run_pipeline.py --etapes 3 4
"""
import argparse
import importlib
import time
import warnings

warnings.filterwarnings("ignore")

ETAPES = {
    1: ("s01_preparer", "Préparer les données EHCVM"),
    2: ("s02_estimations_directes", "Estimations directes et précision"),
    3: ("s03_comparer_modeles", "Gros modèles vs petit modèle : performance et frugalité"),
    4: ("s04_selection_questions", "Combien de questions faut-il ?"),
    5: ("s05_modele_court", "Le modèle court et sa grille de score"),
    6: ("s06_enqueteur_ia", "L'enquêteur IA : questionnaire adaptatif"),
    7: ("s07_robustesse", "Peut-on décider avec ? Régions, région inconnue, vagues"),
    8: ("s08_equite_ciblage", "Équité entre régions et ciblage"),
    9: ("s09_synthese", "Synthèse des résultats"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--etapes", type=int, nargs="+", default=list(ETAPES), help="numéros des étapes à lancer")
    args = p.parse_args()
    debut = time.time()
    for n in args.etapes:
        module, titre = ETAPES[n]
        print(f"\n[{n}/{len(ETAPES)}] {titre}")
        t = time.time()
        importlib.import_module(f"pipeline.{module}").main()
        print(f"  ({time.time() - t:.1f} s)")
    print(f"\nTerminé en {time.time() - debut:.0f} s. Résultats : resultats/  Figures : figures/")


if __name__ == "__main__":
    main()
