"""Étape 1 · Charger les fichiers EHCVM, les fusionner et construire la table d'analyse (un ménage par ligne)."""
import numpy as np
import pandas as pd
import config

REGIONS = {1: "Dakar", 2: "Ziguinchor", 3: "Diourbel", 4: "Saint-Louis", 5: "Tambacounda", 6: "Kaolack",
           7: "Thiès", 8: "Louga", 9: "Fatick", 10: "Kolda", 11: "Matam", 12: "Kaffrine", 13: "Kédougou",
           14: "Sédhiou"}


def main():
    hh = pd.read_stata(config.BRUT / config.FICHIER_MENAGES, convert_categoricals=False)
    ind = pd.read_stata(config.BRUT / config.FICHIER_INDIVIDUS, convert_categoricals=False)

    # Le fichier ménage n'a ni grappe, ni poids, ni vague : on les prend dans le fichier individus
    plan = ind.groupby("hhid").agg(grappe=("grappe", "first"), hhweight=("hhweight", "first"),
                                   vague=("vague", "first")).reset_index()
    df = hh.merge(plan, on="hhid", how="inner", validate="one_to_one")

    df["taille"] = np.exp(df.dem_logsize).round().astype(int)
    df["pauvre"] = df.pauvre.astype(int)
    df["pauvres_ind"] = df.pauvre * df.taille
    df["region_nom"] = df.region.map(REGIONS)
    df["milieu_nom"] = df.milieu.map({1: "Urbain", 2: "Rural"})
    df["strate"] = df.region * 10 + df.milieu          # plan de sondage : région x milieu
    df["domaine"] = df.region_nom + " · " + df.milieu_nom
    df = df.fillna({"l_goats_n": 0, "l_chickens_n": 0})

    manquants = df.isna().sum()
    assert manquants.sum() == 0, f"Valeurs manquantes : {manquants[manquants > 0].to_dict()}"
    df.to_csv(config.INTER / "menages.csv", index=False)

    taux = np.average(df.pauvre, weights=df.hhweight * df.taille)
    print(f"  {len(df):,} ménages, {df.grappe.nunique()} grappes, {df.strate.nunique()} strates")
    print(f"  Taux de pauvreté national (contrôle) : {100 * taux:.1f} %  (ANSD : 37,5 %)")


if __name__ == "__main__":
    main()
