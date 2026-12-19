"""Étape 3 · Gros modèles vs petit modèle : même performance ? quel coût (temps, taille, lisibilité) ?"""
import pickle
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import config
from pipeline.commun import QUESTIONS, charger, matrice, poids_individus, sauver_figure, COULEURS

MODELES = {
    "Régression logistique": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1,
                                                    random_state=config.GRAINE),
    "Gradient Boosting": lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=4,
                                                                random_state=config.GRAINE),
    "Réseau de neurones": lambda: make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=500, early_stopping=True, random_state=config.GRAINE)),
}


def n_parametres(m):
    est = m.steps[-1][1] if hasattr(m, "steps") else m
    if isinstance(est, LogisticRegression):
        return est.coef_.size + 1
    if isinstance(est, MLPClassifier):
        return sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_)
    if isinstance(est, RandomForestClassifier):
        return sum(t.tree_.node_count for t in est.estimators_)
    return sum(p.nodes.size for arbres in est._predictors for p in arbres)   # boosting : nœuds


def main():
    df = charger()
    X, y, w = matrice(df, list(QUESTIONS)), df.pauvre, poids_individus(df)
    lignes = []
    for nom, f in MODELES.items():
        proba = cross_val_predict(f(), X, y, cv=GroupKFold(config.N_PLIS), groups=df.grappe,
                                  method="predict_proba")[:, 1]
        m = f()
        t = time.perf_counter(); m.fit(X, y); t_fit = time.perf_counter() - t
        lignes.append({"modele": nom, "auc": roc_auc_score(y, proba, sample_weight=w),
                       "temps_entrainement_s": t_fit, "taille_ko": len(pickle.dumps(m)) / 1024,
                       "n_parametres": n_parametres(m)})
    res = pd.DataFrame(lignes)
    res.to_csv(config.RESULTATS / "03_comparaison_modeles.csv", index=False)
    print(res.round(3).to_string(index=False))

    plt.figure(figsize=(7.5, 4.2))
    for _, r in res.iterrows():
        c = COULEURS["modele"] if r.modele.startswith("Régression") else COULEURS["ia"]
        plt.scatter(r.taille_ko, r.auc, s=120, color=c)
        plt.annotate(r.modele, (r.taille_ko, r.auc), xytext=(8, 6), textcoords="offset points", fontsize=9)
    plt.xscale("log")
    plt.ylim(res.auc.min() - .02, res.auc.max() + .015)
    plt.xlabel("Taille du modèle sauvegardé (Ko, échelle log)")
    plt.ylabel("AUC hors échantillon")
    plt.title(f"Même performance, des tailles très différentes ({X.shape[1]} variables)")
    sauver_figure("03_performance_vs_taille.png")


if __name__ == "__main__":
    main()
