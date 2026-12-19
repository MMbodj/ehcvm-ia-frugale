"""Outils partagés : catalogue des questions, matrices de variables, estimation directe, graphiques."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config

COULEURS = {"direct": "#C8553D", "modele": "#2E86AB", "ia": "#6A4C93", "gris": "#8D99AE"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

# Catalogue : variable -> (type, question posée au ménage)
# type : "num" (nombre), "bin" (oui/non), "cat" (choix multiple)
QUESTIONS = {
    "taille": ("num", "Combien de personnes vivent dans le ménage ?"),
    "dem_emp_rate": ("num", "Parmi les adultes de 15 à 64 ans, quelle part travaille ?"),
    "a_living_n": ("num", "Combien de salons compte le logement ?"),
    "dem_hgender": ("bin", "Le chef de ménage est-il une femme ?"),
    "dem_heduc": ("cat", "Quel est le niveau d'instruction du chef de ménage ?"),
    "dem_hmstat": ("cat", "Quelle est la situation matrimoniale du chef de ménage ?"),
    "dem_branch": ("cat", "Dans quelle branche travaille le chef de ménage ?"),
    "c_typehousing": ("cat", "Quel est le type de logement ?"),
    "c_housingocup": ("cat", "Quel est le statut d'occupation du logement ?"),
    "c_walls": ("cat", "Quel est le matériau principal des murs ?"),
    "c_roof": ("cat", "Quel est le matériau principal du toit ?"),
    "c_floor": ("cat", "Quel est le matériau principal du sol ?"),
    "c_water_dry": ("cat", "D'où vient l'eau de boisson en saison sèche ?"),
    "c_water_rainy": ("cat", "D'où vient l'eau de boisson en saison des pluies ?"),
    "c_lighting": ("cat", "Quel est le mode d'éclairage principal ?"),
}
for v, nom in {"a_iron": "un fer électrique", "a_charcoaliron": "un fer à charbon", "a_gastank": "une bouteille de gaz",
               "a_oven": "un four ou micro-ondes", "a_fridge": "un réfrigérateur", "a_freezer": "un congélateur",
               "a_fan": "un ventilateur", "a_radio": "une radio", "a_tv": "une télévision", "a_washer": "un lave-linge",
               "a_ac": "un climatiseur", "a_generator": "un groupe électrogène", "a_car": "une voiture",
               "a_bike": "un vélo", "a_homephone": "un téléphone fixe", "a_computer": "un ordinateur",
               "a_printer": "une imprimante", "ar_motor_canoe": "une pirogue motorisée"}.items():
    QUESTIONS[v] = ("bin", f"Le ménage possède-t-il {nom} ?")
for v, nom in {"l_bovines_n": "bovins", "l_sheep_n": "moutons", "l_goats_n": "chèvres", "l_camels_n": "chameaux",
               "l_horses_n": "chevaux", "l_donkeys_n": "ânes", "l_pigs_n": "porcs", "l_rabbits_n": "lapins",
               "l_chickens_n": "volailles"}.items():
    QUESTIONS[v] = ("num", f"Combien de {nom} le ménage possède-t-il ?")

# Libellés français des réponses (les fichiers EHCVM mélangent anglais et français)
EAU = {1: "Robinet (logement, cour, voisin)", 2: "Borne-fontaine publique", 3: "Puits couvert", 4: "Puits ouvert",
       5: "Forage", 6: "Eau en sachet ou bouteille", 7: "Fleuve ou source", 8: "Autre", 15: "Autre"}
REPONSES = {
    "c_housingocup": {1: "Propriétaire avec titre", 2: "Propriétaire sans titre", 3: "Locataire", 4: "Autre (logé gratuitement…)"},
    "c_roof": {1: "Dalle en ciment", 2: "Tuiles", 3: "Tôles", 4: "Paille", 5: "Autre (banco, chaume, nattes)"},
    "c_floor": {1: "Ciment", 2: "Carreaux", 3: "Terre battue ou sable", 4: "Autre"},
    "c_walls": {1: "Ciment, béton, briques cuites", 2: "Banco amélioré, semi-dur", 3: "Paille, planches, tôles", 4: "Autre"},
    "c_typehousing": {1: "Maison basse", 2: "Maison à étage", 3: "Baraque ou case", 4: "Appartement"},
    "c_lighting": {1: "Électricité (réseau)", 2: "Solaire", 3: "Lampe à pétrole", 4: "Lampe rechargeable",
                   5: "Bois, paraffine", 6: "Autre", 7: "Non renseigné"},
    "c_water_dry": EAU, "c_water_rainy": EAU,
    "dem_heduc": {1: "Aucun", 2: "Primaire", 3: "Secondaire", 4: "Supérieur"},
    "dem_hmstat": {1: "Marié(e), monogame", 2: "Veuf ou veuve", 3: "Célibataire, divorcé(e), séparé(e)",
                   4: "Marié(e) polygame ou union libre"},
    "dem_branch": {1: "Agriculture", 2: "Élevage, forêt, pêche", 3: "Industrie, BTP", 4: "Commerce",
                   5: "Autres services", 6: "Non renseigné"},
    "dem_hgender": {1: "Non", 2: "Oui"},
    "milieu": {1: "Urbain", 2: "Rural"},
}

CONTEXTE = ["region", "milieu"]   # connus sans poser de question (lieu de l'entretien)


def matrice(df, questions, contexte=True):
    """Construit la matrice X pour une liste de questions (+ région et milieu)."""
    blocs = []
    for q in questions:
        t = QUESTIONS[q][0]
        if t == "cat":
            blocs.append(pd.get_dummies(df[q].astype(int), prefix=q, drop_first=True, dtype=float))
        elif t == "num" and q.startswith("l_"):
            blocs.append(np.log1p(df[[q]].astype(float)))
        elif q == "taille":
            blocs.append(np.log(df[[q]].astype(float)))
        elif q == "dem_hgender":
            blocs.append((df[[q]] == 2).astype(float))          # 1 = homme, 2 = femme
        else:
            blocs.append(df[[q]].astype(float))
    if contexte:
        for c in CONTEXTE:
            blocs.append(pd.get_dummies(df[c].astype(int), prefix=c, drop_first=True, dtype=float))
    return pd.concat(blocs, axis=1) if blocs else pd.DataFrame(index=df.index)


def charger():
    return pd.read_csv(config.INTER / "menages.csv")


def poids_individus(df):
    """Poids pour raisonner en personnes : poids du ménage x taille."""
    return df.hhweight * df.taille


def estimation_directe(df, y, x, domaine):
    """Ratio sum(w*y)/sum(w*x) par domaine, variance par linéarisation (strates x grappes)."""
    out = []
    w = df.hhweight.to_numpy()
    for d in sorted(df[domaine].unique()):
        ind = (df[domaine] == d).to_numpy()
        X = np.sum(w * df[x].to_numpy() * ind)
        R = np.sum(w * df[y].to_numpy() * ind) / X
        z = pd.DataFrame({"z": w * ind * (df[y].to_numpy() - R * df[x].to_numpy()) / X,
                          "g": df.grappe.to_numpy(), "s": df.strate.to_numpy()})
        tot = z.groupby(["s", "g"]).z.sum().reset_index()
        var = sum(len(t) / (len(t) - 1) * np.sum((t.z - t.z.mean()) ** 2) for _, t in tot.groupby("s") if len(t) > 1)
        out.append({domaine: d, "estimation": R, "erreur_type": np.sqrt(var),
                    "n_menages": int(ind.sum()), "n_grappes": df.grappe[ind].nunique()})
    res = pd.DataFrame(out)
    res["cv_pct"] = 100 * res.erreur_type / res.estimation
    return res


def sauver_figure(nom):
    plt.tight_layout()
    plt.savefig(config.FIGURES / nom, dpi=200, bbox_inches="tight")
    plt.close()
