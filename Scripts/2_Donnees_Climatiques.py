Étape 02 : indicateurs climatiques (CHIRPS, NASA POWER). Fichier unique, une partie par script d'origine."""
# Partie 1 : Indicateurs climatiques par province, saison et campagne (notebook converti) [02_Donnees_Climatiques/2_indicateurs_climatiques.py]
def partie_1_indicateurs_climatiques():
    """Partie 1 : Indicateurs climatiques par province, saison et campagne (notebook converti)."""
    # Fichier généré à partir de final/memoire_github_v3/02_Donnees_Climatiques/2_indicateurs_climatiques.ipynb (cellules de code et commentaires de cellules markdown).

    # # Étape 02 — Indicateurs climatiques par province, saison et campagne
    # 
    # **Entrées** : CHIRPS (précipitations journalières, 17 provinces, 2000-2024) et NASA POWER (T2M et RH2M, 16 provinces, 2000-2024).
    # 
    # **Sorties** : `indicateurs_climat.csv` : pluie cumulée (`pluie_mm`), plus longue séquence sèche (`seche_max_jours`), température et humidité moyennes, par campagne, province et saison.
    # 
    # **Règles** (chapitre II du mémoire) : fenêtres A = 15 sep–14 fév, B = 15 fév–14 juin, C = 15 juin–14 sep ; campagne = année de début de la saison A. Le seuil de jour sec (1 mm) n'est pas précisé dans le texte : il a été déterminé par reproduction de la base de référence.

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


    def charger_climat():
        ch = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in sorted(glob.glob(os.path.join(DATA_DIR, "*CHIRPS_17prov_*.csv")))])
        ch = ch.rename(columns={"nom_standard": "province", "mean": "pluie"})
        pw = pd.read_csv(glob.glob(os.path.join(DATA_DIR, "*power_climat_16provinces_2000_2024.csv"))[0], parse_dates=["date"])
        return ch, pw

    def indicateurs_climat(ch, pw):
        rows = []
        for camp in CAMPAGNES:
            for s in "ABC":
                t0, t1 = fenetre(camp, s)
                for prov in sorted(pw.province.unique()):
                    c = ch[(ch.province == prov) & (ch.date >= t0) & (ch.date <= t1)].sort_values("date")
                    p = pw[(pw.province == prov) & (pw.date >= t0) & (pw.date <= t1)]
                    m = best = 0
                    for v in (c.pluie.values < SEUIL_SEC):
                        m = m + 1 if v else 0
                        best = max(best, m)
                    rows.append({"campagne": camp, "province": prov, "saison": s,
                                 "n_jours_chirps": len(c), "n_jours_power": len(p),
                                 "pluie_mm": round(c.pluie.sum(), 2), "seche_max_jours": best,
                                 "T2M_moy": round(p.T2M.mean(), 3), "RH2M_moy": round(p.RH2M.mean(), 2)})
        return pd.DataFrame(rows)


    # In[3]:


    ch, pw = charger_climat()
    clim = indicateurs_climat(ch, pw)
    clim.to_csv("indicateurs_climat.csv", index=False)
    print(clim.shape, "lignes ; provinces :", clim.province.nunique())
    jours = clim.apply(lambda r: (fenetre(r.campagne, r.saison)[1] - fenetre(r.campagne, r.saison)[0]).days + 1, axis=1)
    print("fenêtres incomplètes (jours CHIRPS < jours de la fenêtre) :", int((clim.n_jours_chirps < jours).sum()))
    clim.head()


    # ## Contrôle contre la base de référence

    # In[4]:


    # Contrôle contre la base de référence utilisée dans le mémoire (2011-2019)
    base = pd.read_csv("../04_Fusion_Donnees/base_v2.csv").drop_duplicates(["campagne", "province", "saison"])
    base["province"] = base.province.replace({"Karusi": "Karuzi"})
    m = base.merge(clim, on=["campagne", "province", "saison"], suffixes=("_base", "_recalc"))
    for col in ["pluie_mm", "seche_max_jours", "T2M_moy", "RH2M_moy"]:
        ok = np.isclose(m[col + "_base"], m[col + "_recalc"], atol=0.011)
        print(f"{col:16s} identiques : {ok.sum()}/{len(m)}")
        if (~ok).any():
            print(m.loc[~ok, ["campagne", "province", "saison", col + "_base", col + "_recalc"]].to_string(index=False))


# Partie 2 : Version autonome du calcul des indicateurs climat et NDVI (à vérifier, non appelée par les notebooks) [02_Donnees_Climatiques/build_features_02_03_autonome.py]
def partie_2_build_features():
    """Partie 2 : Version autonome du calcul des indicateurs climat et NDVI (à vérifier, non appelée par les notebooks)."""
    import glob, sys, pandas as pd, numpy as np
    A = './donnees_brutes/'
    SEUIL_SEC = 1.0   # mm : jour sec si pluie < 1 mm (valeur retenue dans le mémoire)
    SAISONS = {'A': ((9, 15), (2, 14)), 'B': ((2, 15), (6, 14)), 'C': ((6, 15), (9, 14))}

    def fenetre(campagne, s):
        (m0, d0), (m1, d1) = SAISONS[s]
        y0 = campagne if s == 'A' else (campagne + 1 if s == 'B' else campagne + 1)
        y1 = campagne + 1 if s == 'A' else y0
        return pd.Timestamp(y0, m0, d0), pd.Timestamp(y1, m1, d1)

    def charge():
        ch = pd.concat([pd.read_csv(f, parse_dates=['date']) for f in sorted(glob.glob(A + '*CHIRPS_17prov_*.csv'))])
        ch = ch.rename(columns={'nom_standard': 'province', 'mean': 'pluie'})
        pw = pd.read_csv(glob.glob(A + '*power_climat_16provinces_2000_2024.csv')[0], parse_dates=['date'])
        nd = pd.concat([pd.read_csv(f, parse_dates=['date']) for f in sorted(glob.glob(A + '*NDVI_17prov_*.csv'))])
        nd = nd.rename(columns={'nom_standard': 'province', 'mean': 'ndvi'})
        return ch, pw, nd

    def indicateurs(ch, pw, nd, campagnes, provinces):
        rows = []
        for camp in campagnes:
            for s in 'ABC':
                t0, t1 = fenetre(camp, s)
                for prov in provinces:
                    c = ch[(ch.province == prov) & (ch.date >= t0) & (ch.date <= t1)].sort_values('date')
                    p = pw[(pw.province == prov) & (pw.date >= t0) & (pw.date <= t1)]
                    n = nd[(nd.province == prov) & (nd.date >= t0) & (nd.date <= t1)]
                    dry = (c.pluie.values < SEUIL_SEC).astype(int); best = m = 0
                    for v in dry:
                        m = m + 1 if v else 0; best = max(best, m)
                    rows.append({'campagne': camp, 'province': prov, 'saison': s,
                                 'n_jours_chirps': len(c), 'n_jours_power': len(p), 'n_composites': len(n),
                                 'pluie_mm': round(c.pluie.sum(), 2), 'seche_max_jours': best,
                                 'T2M_moy': round(p.T2M.mean(), 3), 'RH2M_moy': round(p.RH2M.mean(), 2),
                                 'ndvi_integre': round(16 * n.ndvi.sum(), 4), 'ndvi_max': round(n.ndvi.max(), 4) if len(n) else np.nan})
        return pd.DataFrame(rows)


# Exécution des parties, dans l'ordre
PARTIES = [
    partie_1_indicateurs_climatiques,
    partie_2_build_features,
]

if __name__ == "__main__":
    for partie in PARTIES:
        partie()
