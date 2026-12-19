"""Étape 8 · Équité : le modèle court se trompe-t-il davantage dans certaines régions ? Et pour cibler ?"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import config
from pipeline.commun import charger, matrice, poids_individus, sauver_figure, COULEURS


def main():
    df = charger()
    qs = json.load(open(config.RESULTATS / "04_questions_retenues.json", encoding="utf-8"))
    X, y, w = matrice(df, qs), df.pauvre, poids_individus(df)
    score = pd.Series(0.0, index=df.index)
    for tr, te in GroupKFold(config.N_PLIS).split(X, y, df.grappe):
        m = LogisticRegression(C=1.0, max_iter=5000).fit(X.iloc[tr], y.iloc[tr], sample_weight=w.iloc[tr])
        score.iloc[te] = m.predict_proba(X.iloc[te])[:, 1]

    # Ciblage national : on retient les personnes au score le plus élevé, autant que de pauvres
    ordre = np.argsort(-score.to_numpy())
    cumul = np.cumsum(w.to_numpy()[ordre]) / w.sum()
    cible = pd.Series(False, index=df.index)
    cible.iloc[ordre[cumul <= config.PART_CIBLEE]] = True
    df = df.assign(score=score, cible=cible, w=w)

    def indicateurs(g):
        pauvres = g.pauvre == 1
        return pd.Series({
            "auc": roc_auc_score(g.pauvre, g.score, sample_weight=g.w) if g.pauvre.nunique() > 1 else np.nan,
            "erreur_exclusion_pct": 100 * g.w[pauvres & ~g.cible].sum() / g.w[pauvres].sum(),
            "erreur_inclusion_pct": 100 * g.w[~pauvres & g.cible].sum() / max(g.w[g.cible].sum(), 1e-9),
            "part_ciblee_pct": 100 * g.w[g.cible].sum() / g.w.sum()})

    nat = indicateurs(df).rename("Sénégal")
    reg = df.groupby("region_nom").apply(indicateurs)
    mil = df.groupby("milieu_nom").apply(indicateurs)
    res = pd.concat([nat.to_frame().T, mil, reg])
    res.to_csv(config.RESULTATS / "08_equite_ciblage.csv")
    print(res.round(2).to_string())

    r = reg.sort_values("erreur_exclusion_pct")
    plt.figure(figsize=(7.5, 4.6))
    plt.barh(r.index, r.erreur_exclusion_pct, color=COULEURS["direct"])
    plt.axvline(nat.erreur_exclusion_pct, color="k", ls="--", lw=.8)
    plt.text(nat.erreur_exclusion_pct + 1, -0.9, f"Sénégal : {nat.erreur_exclusion_pct:.0f} %", fontsize=8)
    plt.xlabel("Pauvres non retenus par le score (%)")
    plt.title("Ciblage avec le questionnaire court : qui est oublié ?")
    sauver_figure("08_exclusion_regions.png")


if __name__ == "__main__":
    main()
