"""Étape 4 · Combien de questions faut-il ? Sélection pas à pas des questions les plus utiles."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import config
from pipeline.commun import QUESTIONS, charger, matrice, poids_individus, sauver_figure, COULEURS


def auc_cv(df, questions, w):
    """AUC hors échantillon d'une régression logistique sur ces questions (+ région et milieu)."""
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    p = cross_val_predict(m, matrice(df, questions), df.pauvre, cv=GroupKFold(config.N_PLIS),
                          groups=df.grappe, method="predict_proba")[:, 1]
    return roc_auc_score(df.pauvre, p, sample_weight=w)


def main():
    df = charger()
    w = poids_individus(df)

    # 1) Présélection rapide : pouvoir prédictif de chaque question prise seule
    seule = {q: auc_cv(df, [q], w) for q in QUESTIONS}
    candidats = sorted(seule, key=seule.get, reverse=True)[:config.N_PRESELECTION]

    # 2) Sélection pas à pas : à chaque tour, on ajoute la question qui améliore le plus l'AUC
    choisies, lignes = [], [{"k": 0, "question_ajoutee": "(région et milieu seulement)",
                             "auc": auc_cv(df, [], w)}]
    for k in range(1, config.MAX_QUESTIONS + 1):
        scores = {q: auc_cv(df, choisies + [q], w) for q in candidats if q not in choisies}
        meilleure = max(scores, key=scores.get)
        choisies.append(meilleure)
        lignes.append({"k": k, "question_ajoutee": meilleure, "auc": scores[meilleure]})
        print(f"  {k:2d} questions : AUC {scores[meilleure]:.3f}  + {QUESTIONS[meilleure][1]}")

    courbe = pd.DataFrame(lignes)
    courbe.to_csv(config.RESULTATS / "04_courbe_questions.csv", index=False)
    with open(config.RESULTATS / "04_candidats.json", "w", encoding="utf-8") as f:
        json.dump(choisies + [q for q in candidats if q not in choisies], f, ensure_ascii=False, indent=1)
    with open(config.RESULTATS / "04_questions_retenues.json", "w", encoding="utf-8") as f:
        json.dump(choisies[:config.N_QUESTIONS], f, ensure_ascii=False, indent=1)

    complet = pd.read_csv(config.RESULTATS / "03_comparaison_modeles.csv").auc.max()
    plt.figure(figsize=(7.5, 4.2))
    plt.plot(courbe.k, courbe.auc, "o-", color=COULEURS["modele"])
    plt.axhline(complet, ls="--", color=COULEURS["ia"], lw=1)
    plt.text(config.MAX_QUESTIONS, complet + .003, f"meilleur modèle, toutes les variables ({complet:.3f})",
             ha="right", fontsize=8, color=COULEURS["ia"])
    k = config.N_QUESTIONS
    plt.scatter([k], [courbe.auc[k]], s=160, facecolors="none", edgecolors="k", zorder=3)
    plt.annotate(f"{k} questions : {courbe.auc[k]:.3f}", (k, courbe.auc[k]), xytext=(10, -18),
                 textcoords="offset points", fontsize=9)
    plt.xlabel("Nombre de questions posées au ménage")
    plt.ylabel("AUC hors échantillon")
    plt.title("Combien de questions pour reconnaître un ménage pauvre ?")
    sauver_figure("04_courbe_questions.png")


if __name__ == "__main__":
    main()
