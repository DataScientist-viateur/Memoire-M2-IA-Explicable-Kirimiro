"""Étape 03 : indicateurs spectraux (NDVI MODIS). Fichier unique."""
# Partie 1 : Indicateurs NDVI : ndvi_max et ndvi_integre (notebook converti) [03_Donnees_Spectrales/3_indicateurs_ndvi.py]
def partie_1_indicateurs_ndvi():
    """Partie 1 : Indicateurs NDVI : ndvi_max et ndvi_integre (notebook converti)."""
    # Fichier généré à partir de final/memoire_github_v3/03_Donnees_Spectrales/3_indicateurs_ndvi.ipynb (cellules de code et commentaires de cellules markdown).

    # # Étape 03 — Indicateurs spectraux (NDVI) par province, saison et campagne
    # 
    # **Entrées** : NDVI MODIS MOD13Q1 (composites de 16 jours, 250 m), agrégés par province (pixels agricoles, MCD12Q1) ; fichiers `NDVI_17prov_*.csv`.
    # 
    # **Sorties** : `indicateurs_ndvi.csv` : `ndvi_integre` = 16 × somme des composites datés dans la fenêtre, `ndvi_max` = maximum des composites de la fenêtre.
    # 
    # **Règles** : composites retenus si leur date est dans la fenêtre de la saison (chapitre II). Le NDVI intégré est reproduit exactement avec le facteur 16 jours.

    # In[1]:


    import os, glob
    import numpy as np, pandas as pd
    # Dossier des données brutes (voir README du dossier) ; à défaut, le dossier parent
    DATA_DIR = os.environ.get("DONNEES_BRUTES", "../donnees_brutes")
    SEUIL_SEC = 1.0          # mm : jour sec si pluie < 1 mm (retenu : reproduit 431 valeurs sur 432 de la base)
    CAMPAGNES = range(2000, 2025)   # campagne = année de début de la saison A ; 2024 incomplète
    SAISONS = {"A": ((9, 15), (2, 14)), "B": ((2, 15), (6, 14)), "C": ((6, 15), (9, 14))}
    def fenetre(campagne, s):
        (m0, d0), (m1, d1) = SAISONS[s]
        if s == "A":
            return pd.Timestamp(campagne, m0, d0), pd.Timestamp(campagne + 1, m1, d1)
        return pd.Timestamp(campagne + 1, m0, d0), pd.Timestamp(campagne + 1, m1, d1)
    print("données :", os.path.abspath(DATA_DIR))


    # In[2]:


    def charger_ndvi():
        nd = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in sorted(glob.glob(os.path.join(DATA_DIR, "*NDVI_17prov_*.csv")))])
        return nd.rename(columns={"nom_standard": "province", "mean": "ndvi"})

    def indicateurs_ndvi(nd):
        rows = []
        for camp in CAMPAGNES:
            for s in "ABC":
                t0, t1 = fenetre(camp, s)
                for prov in sorted(nd.province.unique()):
                    n = nd[(nd.province == prov) & (nd.date >= t0) & (nd.date <= t1)]
                    rows.append({"campagne": camp, "province": prov, "saison": s, "n_composites": len(n),
                                 "ndvi_integre": round(16 * n.ndvi.sum(), 4), "ndvi_max": round(n.ndvi.max(), 4) if len(n) else np.nan})
        return pd.DataFrame(rows)


    # In[3]:


    nd = charger_ndvi()
    ndvi = indicateurs_ndvi(nd)
    ndvi.to_csv("indicateurs_ndvi.csv", index=False)
    print(ndvi.shape, "lignes ; composites par fenêtre :", ndvi.n_composites.min(), "à", ndvi.n_composites.max())
    ndvi.head()


    # ## Contrôle contre la base de référence

    # In[4]:


    base = pd.read_csv("../04_Fusion_Donnees/base_v2.csv").drop_duplicates(["campagne", "province", "saison"])
    base["province"] = base.province.replace({"Karusi": "Karuzi"})
    m = base.merge(ndvi, on=["campagne", "province", "saison"], suffixes=("_base", "_recalc"))
    for col in ["ndvi_integre", "ndvi_max"]:
        ok = np.isclose(m[col + "_base"], m[col + "_recalc"], atol=0.011)
        print(f"{col:12s} identiques : {ok.sum()}/{len(m)}")


# Exécution des parties, dans l'ordre
PARTIES = [
    partie_1_indicateurs_ndvi,
]

if __name__ == "__main__":
    for partie in PARTIES:
        partie()
