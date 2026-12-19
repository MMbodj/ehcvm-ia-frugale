"""Étape 7 · Peut-on décider avec ? Taux régionaux prédits vs officiels, région jamais vue, autre vague."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import config
from pipeline.commun import charger, matrice, poids_individus, estimation_directe, sauver_figure, COULEURS


def modele():
    return LogisticRegression(C=1.0, max_iter=5000)


def taux_predits(df, proba, domaine):
    w = poids_individus(df)
    return (proba * w).groupby(df[domaine]).sum() / w.groupby(df[domaine]).sum()


def comparer(direct, predit, nom):
    d = direct.set_index("region_nom").join(predit.rename("predit"))
    d["ecart_pts"] = 100 * (d.predit - d.estimation)
    d["dans_ic90"] = (d.ecart_pts.abs() <= 100 * 1.645 * d.erreur_type)
    d["test"] = nom
    return d.reset_index()


def main():
    df = charger()
    qs = json.load(open(config.RESULTATS / "04_questions_retenues.json", encoding="utf-8"))
    w = poids_individus(df)
    direct = estimation_directe(df, "pauvres_ind", "taille", "region_nom")

    # A) Prédictions hors échantillon (grappes mises de côté), agrégées par région
    X = matrice(df, qs)
    proba = pd.Series(0.0, index=df.index)
    for tr, te in GroupKFold(config.N_PLIS).split(X, df.pauvre, df.grappe):
        m = modele().fit(X.iloc[tr], df.pauvre.iloc[tr], sample_weight=w.iloc[tr])
        proba.iloc[te] = m.predict_proba(X.iloc[te])[:, 1]
    a = comparer(direct, taux_predits(df, proba, "region_nom"), "Grappes mises de côté")

    # B) Région jamais vue : on entraîne sur 13 régions, on prédit la 14e (sans indicatrice de région)
    Xs = pd.concat([matrice(df, qs, contexte=False), (df.milieu == 2).astype(float).rename("rural")], axis=1)
    proba_b = pd.Series(0.0, index=df.index)
    for r in df.region_nom.unique():
        te = df.region_nom == r
        m = modele().fit(Xs[~te], df.pauvre[~te], sample_weight=w[~te])
        proba_b[te] = m.predict_proba(Xs[te])[:, 1]
    b = comparer(direct, taux_predits(df, proba_b, "region_nom"), "Région jamais vue")

    # C) Autre période : on entraîne sur la vague 1, on prédit la vague 2
    v1, v2 = df.vague == 1, df.vague == 2
    m = modele().fit(X[v1], df.pauvre[v1], sample_weight=w[v1])
    d2 = df[v2]
    p2 = pd.Series(m.predict_proba(X[v2])[:, 1], index=d2.index)
    c = comparer(estimation_directe(d2, "pauvres_ind", "taille", "region_nom"), taux_predits(d2, p2, "region_nom"),
                 "Vague 1 → vague 2")
    nat_v2 = estimation_directe(d2.assign(p="SN"), "pauvres_ind", "taille", "p")
    nat_pred = np.average(p2, weights=poids_individus(d2))

    res = pd.concat([a, b, c])
    res.to_csv(config.RESULTATS / "07_robustesse_regions.csv", index=False)
    synth = res.groupby("test", sort=False).agg(ecart_moyen_abs_pts=("ecart_pts", lambda e: e.abs().mean()),
                                                 ecart_max_pts=("ecart_pts", lambda e: e.abs().max()),
                                                 regions_dans_ic90=("dans_ic90", "sum"))
    synth.to_csv(config.RESULTATS / "07_robustesse_synthese.csv")
    print(synth.round(1).to_string())
    print(f"  Vague 2, national : officiel {100 * nat_v2.estimation[0]:.1f} % | prédit {100 * nat_pred:.1f} %")

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3), sharex=True, sharey=True)
    for a_, (nom, g) in zip(ax, res.groupby("test", sort=False)):
        a_.errorbar(100 * g.estimation, 100 * g.predit, xerr=100 * 1.645 * g.erreur_type, fmt="o",
                    color=COULEURS["modele"], ecolor=COULEURS["gris"], ms=5, capsize=2)
        a_.plot([0, 80], [0, 80], "k--", lw=.8)
        a_.set(title=f"{nom}\n{int(g.dans_ic90.sum())}/14 régions dans l'IC à 90 %", xlabel="Taux officiel EHCVM (%)")
    ax[0].set_ylabel("Taux prédit par le modèle court (%)")
    sauver_figure("07_robustesse_regions.png")


if __name__ == "__main__":
    main()
