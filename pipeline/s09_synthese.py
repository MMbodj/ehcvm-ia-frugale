"""Étape 9 · Rassembler les chiffres clés dans resultats/synthese.md."""
import json
import pandas as pd
import config
from pipeline.commun import QUESTIONS


def main():
    R = config.RESULTATS
    nat = pd.read_csv(R / "02_direct_national.csv").iloc[0]
    reg = pd.read_csv(R / "02_direct_region.csv")
    dom = pd.read_csv(R / "02_direct_region_milieu.csv")
    mod = pd.read_csv(R / "03_comparaison_modeles.csv").set_index("modele")
    courbe = pd.read_csv(R / "04_courbe_questions.csv").set_index("k")
    qs = json.load(open(R / "04_questions_retenues.json", encoding="utf-8"))
    rob = pd.read_csv(R / "07_robustesse_synthese.csv").set_index("test")
    eq = pd.read_csv(R / "08_equite_ciblage.csv", index_col=0)
    ia = json.load(open(R / "06_enqueteur_evaluation.json"))["resume"]
    k = config.N_QUESTIONS

    lignes = [
        "# Synthèse des résultats (EHCVM 2021/22)", "",
        "## Ce que l'enquête donne déjà",
        f"- Taux de pauvreté national : {100 * nat.estimation:.1f} % (CV {nat.cv_pct:.1f} %)",
        f"- 14 régions : CV médian {reg.cv_pct.median():.1f} % ; 28 domaines région x milieu : CV médian "
        f"{dom.cv_pct.median():.1f} %, {(dom.cv_pct > 20).sum()} au-delà de 20 %", "",
        "## Gros modèles vs petit modèle (toutes les variables)",
        *[f"- {m} : AUC {r.auc:.3f}, {r.taille_ko:,.0f} Ko, {int(r.n_parametres):,} paramètres, "
          f"entraînement {r.temps_entrainement_s:.2f} s" for m, r in mod.iterrows()], "",
        f"## Le questionnaire court ({k} questions)",
        f"- AUC avec région et milieu seulement : {courbe.auc[0]:.3f} ; avec {k} questions : {courbe.auc[k]:.3f} ; "
        f"meilleur modèle complet : {mod.auc.max():.3f}",
        *[f"{i}. {QUESTIONS[q][1]}" for i, q in enumerate(qs, 1)], "",
        "## L'enquêteur IA (questionnaire adaptatif, ménages jamais vus)",
        f"- Arrêt à {ia['seuil']:.0%} de certitude : {ia['n_questions_moyen']:.1f} questions en moyenne "
        f"(ordre fixe : {ia['n_questions_moyen_fixe']:.1f}), exactitude {100 * ia['exactitude_arret_anticipe']:.0f} % "
        f"(ordre fixe : {100 * ia['exactitude_arret_anticipe_fixe']:.0f} %)",
        f"- AUC après 10 questions : adaptatif {ia['auc_10_adaptatif']:.3f}, ordre fixe {ia['auc_10_fixe']:.3f} ; "
        f"{ia['n_parametres']:,} paramètres", "",
        "## Robustesse des taux régionaux prédits (écart moyen avec le taux officiel)",
        *[f"- {t} : {r.ecart_moyen_abs_pts:.1f} points en moyenne, {r.ecart_max_pts:.1f} au maximum, "
          f"{int(r.regions_dans_ic90)}/14 régions dans l'IC à 90 %" for t, r in rob.iterrows()], "",
        "## Ciblage et équité (autant de personnes ciblées que de pauvres)",
        f"- Pauvres non retenus : {eq.loc['Sénégal', 'erreur_exclusion_pct']:.0f} % au niveau national, "
        f"{eq.loc['Rural', 'erreur_exclusion_pct']:.0f} % en rural, {eq.loc['Urbain', 'erreur_exclusion_pct']:.0f} % "
        f"en urbain, {eq.loc['Dakar', 'erreur_exclusion_pct']:.0f} % à Dakar",
    ]
    (R / "synthese.md").write_text("\n".join(lignes), encoding="utf-8")
    print("\n".join("  " + l for l in lignes if l))


if __name__ == "__main__":
    main()
