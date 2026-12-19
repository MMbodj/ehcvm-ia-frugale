"""Étape 2 · Ce que l'EHCVM donne déjà : estimations directes et leur précision (CV)."""
import matplotlib.pyplot as plt
import config
from pipeline.commun import charger, estimation_directe, sauver_figure, COULEURS


def main():
    df = charger()
    nat = estimation_directe(df.assign(pays="Sénégal"), "pauvres_ind", "taille", "pays")
    reg = estimation_directe(df, "pauvres_ind", "taille", "region_nom")
    dom = estimation_directe(df, "pauvres_ind", "taille", "domaine")
    for nom, t in [("national", nat), ("region", reg), ("region_milieu", dom)]:
        t.to_csv(config.RESULTATS / f"02_direct_{nom}.csv", index=False)

    print(f"  National : {100 * nat.estimation[0]:.1f} % (CV {nat.cv_pct[0]:.1f} %)")
    print(f"  Régions : CV médian {reg.cv_pct.median():.1f} % | région x milieu : CV médian "
          f"{dom.cv_pct.median():.1f} %, {(dom.cv_pct > 20).sum()} domaines > 20 %")

    r = reg.sort_values("estimation")
    plt.figure(figsize=(7.5, 4.6))
    plt.barh(r.region_nom, 100 * r.estimation, xerr=100 * 1.645 * r.erreur_type, color=COULEURS["direct"],
             alpha=.85, capsize=2)
    plt.axvline(100 * nat.estimation[0], color="k", ls="--", lw=.8)
    plt.text(100 * nat.estimation[0] + 1, -0.9, "national", fontsize=8)
    plt.xlabel("Taux de pauvreté (%), intervalle de confiance à 90 %")
    plt.title("Pauvreté par région, EHCVM 2021/22")
    sauver_figure("02_pauvrete_regions.png")


if __name__ == "__main__":
    main()
