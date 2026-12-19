"""Étape 5 · Le modèle court : une régression logistique sur 10 questions, traduite en grille de score."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import config
from pipeline.commun import QUESTIONS, REPONSES as REPONSES_COMMUN, charger, matrice, poids_individus
from pipeline.s01_preparer import REGIONS

REPONSES = {**REPONSES_COMMUN, "region": REGIONS}
ECHELLE = 10          # 1 point = 0,1 en log-odds


def main():
    df = charger()
    questions = json.load(open(config.RESULTATS / "04_questions_retenues.json", encoding="utf-8"))
    X = matrice(df, questions)
    m = LogisticRegression(C=1.0, max_iter=5000).fit(X, df.pauvre, sample_weight=poids_individus(df))
    coef = pd.Series(m.coef_[0], index=X.columns)

    lignes = []
    for q in questions + ["region", "milieu"]:
        t, texte = QUESTIONS.get(q, ("cat", "Région (connue)" if q == "region" else "Milieu (connu)"))
        if q == "taille":
            for n in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]:
                lignes.append((texte, f"{n} personnes", ECHELLE * coef[q] * np.log(n)))
        elif t == "bin":
            lignes += [(texte, "Non", 0.0), (texte, "Oui", ECHELLE * coef[q])]
        else:
            for code in sorted(df[q].unique()):
                lab = REPONSES.get(q, {}).get(code, str(code))
                lignes.append((texte, lab, ECHELLE * coef.get(f"{q}_{code}", 0.0)))
    grille = pd.DataFrame(lignes, columns=["question", "reponse", "points"])
    grille["points"] = grille.points.round().astype(int)
    grille.to_csv(config.RESULTATS / "05_grille_score.csv", index=False)

    # Correspondance score total -> probabilité d'être pauvre
    s_menages = ECHELLE * (X.to_numpy() @ coef.to_numpy())
    bas, haut = np.percentile(s_menages, [1, 99])
    scores = np.arange(10 * np.floor(bas / 10), 10 * np.ceil(haut / 10) + 1, 10).astype(int)
    proba = 1 / (1 + np.exp(-(m.intercept_[0] + scores / ECHELLE)))
    table = pd.DataFrame({"score_total": scores, "probabilite_pauvre_pct": (100 * proba).round(0).astype(int)})
    table.to_csv(config.RESULTATS / "05_score_vers_probabilite.csv", index=False)

    with open(config.RESULTATS / "05_grille_score.md", "w", encoding="utf-8") as f:
        f.write("# Grille de score : 10 questions pour estimer le risque de pauvreté\n\n")
        f.write("Additionnez les points des réponses, puis lisez la probabilité dans le tableau final.\n\n")
        for q, g in grille.groupby("question", sort=False):
            f.write(f"**{q}**\n\n" + "\n".join(f"- {r.reponse} : {r.points:+d}" for r in g.itertuples()) + "\n\n")
        f.write("| Score total | Probabilité d'être pauvre |\n|---|---|\n")
        f.write("\n".join(f"| {s:+d} | {p} % |" for s, p in zip(table.score_total, table.probabilite_pauvre_pct)))

    modele = {"intercept": float(m.intercept_[0]), "coefficients": coef.round(5).to_dict(), "questions": questions}
    chemin = config.RESULTATS / "05_modele_court.json"
    chemin.write_text(json.dumps(modele, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  {len(questions)} questions, {coef.size + 1} paramètres, modèle de {chemin.stat().st_size / 1024:.1f} Ko")
    print(f"  Grille de score : resultats/05_grille_score.md")


if __name__ == "__main__":
    main()
