"""Étape 6 · L'enquêteur IA : entraîner le réseau masqué, puis comparer questionnaire adaptatif et fixe."""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import config
from pipeline.commun import charger, poids_individus, sauver_figure, COULEURS
from pipeline.enqueteur import dictionnaire, coder, entrees, cibles, propager, meilleure_question

N_COPIES = 8        # chaque ménage est vu 8 fois, avec des réponses masquées différentes
K_MAX = 15          # nombre maximal de questions simulées
SEUIL = 0.90        # l'enquêteur s'arrête quand il est sûr à 90 %


def main():
    df = charger()
    questions = json.load(open(config.RESULTATS / "04_candidats.json", encoding="utf-8"))
    meta = dictionnaire(df, questions)
    rep, y = coder(df, meta), df.pauvre.to_numpy()
    reg, mil = df.region.to_numpy(), df.milieu.to_numpy()
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=config.GRAINE).split(df, groups=df.grappe))

    # 1) Entraînement par masquage
    rng = np.random.default_rng(config.GRAINE)
    idx = np.repeat(tr, N_COPIES)
    nq = len(meta)
    k = rng.integers(0, nq + 1, len(idx))
    observe = (rng.random((len(idx), nq)).argsort(1) < k[:, None]).astype(float)
    X = entrees(rep[idx], observe, reg[idx], mil[idx], meta)
    t = time.time()
    reseau = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=200, early_stopping=True,
                           random_state=config.GRAINE).fit(X, cibles(rep[idx], meta))
    logit = LogisticRegression(C=1.0, max_iter=3000).fit(X, y[idx])
    devin = (reseau.coefs_, reseau.intercepts_)
    juge = ([logit.coef_.T], [logit.intercept_])
    n_param = sum(w.size for w in devin[0]) + sum(v.size for v in devin[1]) + logit.coef_.size + 1
    print(f"  Devin (réseau) + juge (logistique) : {X.shape[1]} entrées, {n_param:,} paramètres ({time.time() - t:.0f} s)")

    # 2) Simulation d'entretiens sur les ménages jamais vus
    ordre_fixe = list(range(nq))   # ordre de l'étape 4 (meilleures questions d'abord)
    traj_ada, traj_fixe = np.zeros((len(te), K_MAX + 1)), np.zeros((len(te), K_MAX + 1))
    premieres = []
    for i, h in enumerate(te):
        obs = np.zeros(nq)
        for s in range(K_MAX + 1):
            p, gains = meilleure_question(juge, devin, rep[h], obs, reg[h], mil[h], meta)
            traj_ada[i, s] = p
            if s < K_MAX:
                j = max(gains, key=gains.get)
                obs[j] = 1
                if s < 3:
                    premieres.append({"milieu": df.milieu_nom.iloc[h], "rang": s + 1, "question": meta[j]["texte"]})
        obs = np.zeros(nq)
        for s in range(K_MAX + 1):
            x = entrees(rep[h][None], obs[None], reg[h:h + 1], mil[h:h + 1], meta)
            traj_fixe[i, s] = propager(*juge, x)[0, 0]
            if s < K_MAX:
                obs[ordre_fixe[s]] = 1

    w = poids_individus(df).to_numpy()[te]
    auc = lambda p: roc_auc_score(y[te], p, sample_weight=w)
    courbe = [{"k": s, "auc_adaptatif": auc(traj_ada[:, s]), "auc_ordre_fixe": auc(traj_fixe[:, s])}
              for s in range(K_MAX + 1)]

    # 3) Arrêt anticipé : on s'arrête dès que la probabilité dépasse 90 % ou tombe sous 10 %
    def arreter(traj):
        sur = np.maximum(traj, 1 - traj) >= SEUIL
        arret = np.where(sur.any(1), sur.argmax(1), K_MAX)
        return arret, traj[np.arange(len(te)), arret]
    arret, p_final = arreter(traj_ada)
    arret_f, p_final_f = arreter(traj_fixe)
    resume = {"n_questions_moyen": float(np.average(arret, weights=w)),
              "n_questions_moyen_fixe": float(np.average(arret_f, weights=w)),
              "part_arret_avant_5": float(np.average(arret <= 5, weights=w)),
              "part_jamais_sur": float(np.average(~(np.maximum(traj_ada, 1 - traj_ada) >= SEUIL).any(1), weights=w)),
              "part_arret_avant_5_fixe": float(np.average(arret_f <= 5, weights=w)),
              "auc_arret_anticipe": auc(p_final), "auc_arret_anticipe_fixe": auc(p_final_f),
              "exactitude_arret_anticipe": float(np.average((p_final >= .5) == y[te], weights=w)),
              "exactitude_arret_anticipe_fixe": float(np.average((p_final_f >= .5) == y[te], weights=w)),
              "auc_10_fixe": courbe[10]["auc_ordre_fixe"], "auc_10_adaptatif": courbe[10]["auc_adaptatif"],
              "n_parametres": int(n_param), "seuil": SEUIL}
    json.dump({"courbe": courbe, "resume": resume}, open(config.RESULTATS / "06_enqueteur_evaluation.json", "w"),
              indent=1)
    pq = pd.DataFrame(premieres)
    top = (pq.groupby(["milieu", "rang"]).question.agg(lambda q: q.value_counts().index[0]).unstack("milieu"))
    top.to_csv(config.RESULTATS / "06_premieres_questions.csv")
    print("  Question la plus souvent choisie à chaque rang :\n" + top.to_string())
    for c in courbe:
        print(f"  {c['k']:2d} questions : adaptatif {c['auc_adaptatif']:.3f} | ordre fixe {c['auc_ordre_fixe']:.3f}")
    print(f"  Arrêt à {SEUIL:.0%} de certitude : {resume['n_questions_moyen']:.1f} questions en moyenne, "
          f"AUC {resume['auc_arret_anticipe']:.3f}, exactitude {resume['exactitude_arret_anticipe']:.1%}")
    print(f"  Même règle, ordre fixe : {resume['n_questions_moyen_fixe']:.1f} questions en moyenne, "
          f"AUC {resume['auc_arret_anticipe_fixe']:.3f}, exactitude {resume['exactitude_arret_anticipe_fixe']:.1%}")

    # 4) Modèle exporté pour la démo (poids + questions)
    exporter = lambda m: {"W": [w_.round(5).tolist() for w_ in m[0]], "b": [b_.round(5).tolist() for b_ in m[1]]}
    modele = {"juge": exporter(juge), "devin": exporter(devin),
              "questions": [{"id": m["id"], "texte": m["texte"], "reponses": m["reponses"]} for m in meta],
              "seuil": SEUIL}
    texte = json.dumps(modele, ensure_ascii=False)
    (config.RESULTATS / "06_enqueteur_modele.json").write_text(texte, encoding="utf-8")
    gabarit = (config.RACINE / "demo" / "modele_page.html").read_text(encoding="utf-8")
    (config.RACINE / "demo" / "enqueteur_ia.html").write_text(gabarit.replace("__MODELE__", texte), encoding="utf-8")
    print("  Démo interactive : demo/enqueteur_ia.html (à ouvrir dans un navigateur, fonctionne hors ligne)")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ks = [c["k"] for c in courbe]
    ax[0].plot(ks, [c["auc_adaptatif"] for c in courbe], "o-", color=COULEURS["ia"], label="Enquêteur IA (adaptatif)")
    ax[0].plot(ks, [c["auc_ordre_fixe"] for c in courbe], "o-", color=COULEURS["gris"], label="Ordre fixe")
    ax[0].set(xlabel="Nombre de questions posées", ylabel="AUC (ménages jamais vus)",
              title="Questions choisies par l'IA ou ordre fixe optimisé")
    ax[0].legend()
    ax[1].hist(arret, bins=np.arange(K_MAX + 2) - .5, weights=w / w.sum() * 100, color=COULEURS["ia"])
    ax[1].axvline(resume["n_questions_moyen"], color="k", ls="--", lw=.8)
    ax[1].set(xlabel="Questions posées avant d'être sûr à 90 % (15 = jamais sûr)", ylabel="% des personnes",
              title=f"Quand l'IA est-elle sûre ? (moyenne : {resume['n_questions_moyen']:.1f})".replace(".", ","))
    sauver_figure("06_enqueteur_ia.png")


if __name__ == "__main__":
    main()
