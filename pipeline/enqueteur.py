"""
L'enquêteur IA : un petit réseau de neurones qui raisonne avec des réponses manquantes.

Entraînement « par masquage » (comme les modèles de langage) : on cache au hasard une partie des
réponses de chaque ménage. Deux petits modèles apprennent sur ces données masquées :
  - le « devin » (réseau de neurones) prédit les réponses cachées à partir des réponses connues ;
  - le « juge » (régression logistique) prédit si le ménage est pauvre à partir des réponses connues.
Ensemble, ils permettent de choisir à chaque étape la question qui apporte le plus d'information.
"""
import numpy as np
from pipeline.commun import QUESTIONS, REPONSES
from pipeline.s01_preparer import REGIONS

BINS = {  # questions numériques découpées en classes de réponses
    "taille": ([2, 4, 6, 9, 14], ["1 ou 2", "3 ou 4", "5 ou 6", "7 à 9", "10 à 14", "15 ou plus"]),
    "dem_emp_rate": ([0, 0.499, 0.999], ["Aucun", "Moins de la moitié", "La moitié ou plus", "Tous"]),
    "a_living_n": ([0, 1], ["Aucun", "Un", "Deux ou plus"]),
}
ELEVAGE = ([0, 4], ["Aucun", "1 à 4", "5 ou plus"])


def dictionnaire(df, questions):
    """Pour chaque question : texte, réponses possibles et fonction de codage (valeur -> indice)."""
    meta = []
    for q in questions:
        t, texte = QUESTIONS[q]
        if t == "num":
            seuils, libelles = BINS.get(q, ELEVAGE)
            code = lambda v, s=seuils: np.searchsorted(s, v, side="left")
        else:
            valeurs = sorted(df[q].unique())
            noms = REPONSES.get(q, {0: "Non", 1: "Oui"})
            libelles = [noms.get(v, f"Autre ({v})") for v in valeurs]
            code = lambda v, vals=np.array(valeurs): np.searchsorted(vals, v)
        meta.append({"id": q, "texte": texte, "reponses": libelles, "code": code})
    return meta


def coder(df, meta):
    """Matrice (n_menages, n_questions) des indices de réponse."""
    return np.column_stack([m["code"](df[m["id"]].to_numpy()) for m in meta]).astype(int)


def entrees(rep, observe, region, milieu, meta):
    """Construit l'entrée du réseau : réponses connues (one-hot), indicateurs « question posée », contexte."""
    blocs = []
    for j, m in enumerate(meta):
        oh = np.zeros((len(rep), len(m["reponses"])))
        oh[np.arange(len(rep)), rep[:, j]] = 1
        blocs += [oh * observe[:, [j]], observe[:, [j]]]
    reg = np.zeros((len(rep), len(REGIONS))); reg[np.arange(len(rep)), region - 1] = 1
    mil = np.zeros((len(rep), 2)); mil[np.arange(len(rep)), milieu - 1] = 1
    return np.hstack(blocs + [reg, mil])


def cibles(rep, meta):
    """Sorties du devin : réponses à toutes les questions (one-hot)."""
    blocs = []
    for j, m in enumerate(meta):
        oh = np.zeros((len(rep), len(m["reponses"]))); oh[np.arange(len(rep)), rep[:, j]] = 1
        blocs.append(oh)
    return np.hstack(blocs)


def propager(W, b, X):
    """Passe avant du réseau (ReLU puis sigmoïde), identique à celle de la démo web."""
    h = X
    for Wi, bi in zip(W[:-1], b[:-1]):
        h = np.maximum(h @ Wi + bi, 0)
    return 1 / (1 + np.exp(-(h @ W[-1] + b[-1])))


def entropie(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def meilleure_question(juge, devin, rep_connues, observe, region, milieu, meta):
    """Gain d'information attendu de chaque question non posée. Retourne (p_pauvre, gains).
    juge et devin sont des couples (poids, biais)."""
    x = entrees(rep_connues[None], observe[None], np.array([region]), np.array([milieu]), meta)
    p, sortie = propager(*juge, x)[0, 0], propager(*devin, x)[0]
    debut, gains = 0, {}
    lignes, index = [], []
    for j, m in enumerate(meta):
        k = len(m["reponses"])
        if not observe[j]:
            pa = sortie[debut:debut + k] / sortie[debut:debut + k].sum()       # P(réponse | ce qu'on sait)
            for a in range(k):
                r = rep_connues.copy(); r[j] = a
                o = observe.copy(); o[j] = 1
                lignes.append((r, o)); index.append((j, a, pa[a]))
        debut += k
    if lignes:
        R, O = map(np.array, zip(*lignes))
        py = propager(*juge, entrees(R, O, np.full(len(R), region), np.full(len(R), milieu), meta))[:, 0]
        for (j, a, pa), pya in zip(index, py):
            gains[j] = gains.get(j, entropie(p)) - pa * entropie(pya)
    return p, gains
