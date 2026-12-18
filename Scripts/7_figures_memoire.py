"""Étape 07 : figures du mémoire. Fichier unique, une partie par script de figure."""
# Partie 1 : Style commun des figures d'explicabilité (expl_style.py) [07_Figures_Memoire/expl_style.py]
def partie_1_expl_style():
    """Partie 1 : Style commun des figures d'explicabilité (expl_style.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np, pandas as pd, re
    BASE = "."
    OUT = BASE + "work_latex/figures/"
    from matplotlib.patches import Patch
    FAM = {"Province":"niv","Saison":"niv","Pluviométrie":"clim","Jours secs":"clim","Température":"clim","Humidité relative":"clim","Humidité":"clim","NDVI maximal":"ndvi","NDVI intégré":"ndvi"}
    COL = {"niv":"#1F4E79","clim":"#2A9D8F","ndvi":"#E9A23B"}
    LEG = [Patch(color=COL["niv"],label="Niveau (province, saison)"),Patch(color=COL["clim"],label="Climat"),Patch(color=COL["ndvi"],label="NDVI")]
    DARK, LIGHT, POS, NEG, GREY = "#1F4E79", "#9DB9D5", "#2A9D8F", "#D1495B", "#6B6B6B"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#444444", "axes.labelcolor": "#222222", "xtick.color": "#333333", "ytick.color": "#333333",
        "axes.titlesize": 10, "axes.titleweight": "bold", "savefig.dpi": 300, "figure.dpi": 100})
    def fr(v, d=1):
        return f"{v:,.{d}f}".replace(",", " ").replace(".", ",")
    def hbar(ax, items, dark, xlabel, fmt_d=1, xmax=None):
        items = sorted(items, key=lambda kv: kv[1])
        labels = [k for k,_ in items]; vals = [v for _,v in items]
        cols = [COL[FAM[k]] for k in labels]
        ax.barh(labels, vals, color=cols, height=0.62)
        m = xmax or max(vals)*1.16
        for y,v in enumerate(vals):
            ax.text(v + m*0.01, y, fr(v, fmt_d), va="center", fontsize=8, color="#222222")
        ax.set_xlim(0, m); ax.set_xlabel(xlabel, fontsize=8.5)
        ax.legend(handles=LEG, loc="lower right", fontsize=7, frameon=False)
        ax.grid(axis="x", color="#E5E5E5", lw=0.7); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, labelsize=8.5)
    def save(fig, name):
        fig.savefig(OUT + name, dpi=300, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

    # fig24 permutation maïs (hausse de RMSE, kg/ha)
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    perm = [("NDVI maximal",217.86),("Province",182.67),("Humidité relative",167.08),("Saison",124.03),
            ("Jours secs",102.40),("Pluviométrie",98.64),("Température",86.28),("NDVI intégré",84.50)]
    hbar(ax, perm, {"NDVI maximal","Province"}, "Hausse de RMSE après permutation (kg/ha)")
    save(fig, "fig24_importance_permutation.png")

    # fig26 SHAP global maïs
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    shap_m = [("Province",272.6),("Saison",226.4),("Humidité relative",173.4),("Pluviométrie",160.4),
              ("Température",159.5),("NDVI maximal",145.1),("Jours secs",83.0),("NDVI intégré",45.8)]
    hbar(ax, shap_m, {"Province","Saison"}, "Moyenne des valeurs absolues de SHAP (kg/ha)")
    save(fig, "fig26_shap_global.png")

    # fig31 SHAP global haricot
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    shap_h = [("Humidité relative",9.6),("NDVI maximal",9.5),("Pluviométrie",8.6),("NDVI intégré",7.2),
              ("Jours secs",6.4),("Saison",2.2),("Température",2.2),("Province",1.2)]
    hbar(ax, shap_h, {"Humidité relative","NDVI maximal","Pluviométrie","NDVI intégré","Jours secs"},
         "Moyenne des valeurs absolues de SHAP (kg/ha)")
    save(fig, "fig31_shap_haricot.png")

    # fig27 top 3 maïs / fig33 top 3 haricot (comptages, nombre de campagnes sur 9)
    for name, d, title in [("fig27_shap_top3.png", {"Province":9,"Saison":7,"Humidité relative":6,"NDVI maximal":2,"Pluviométrie":2,"Température":1,"Jours secs":0,"NDVI intégré":0}, "maïs"),
                           ("fig33_top3_haricot.png", {"NDVI maximal":8,"Humidité relative":6,"NDVI intégré":5,"Pluviométrie":4,"Jours secs":2,"Température":2,"Province":0,"Saison":0}, "haricot")]:
        fig, ax = plt.subplots(figsize=(6.3, 3.2))
        hbar(ax, list(d.items()), {"Province","Saison"}, "Nombre de campagnes (sur neuf) où la variable figure dans le top 3", fmt_d=0, xmax=10)
        ax.set_xticks(range(0, 10))
        save(fig, name)

    # fig28 / fig34 strates : cartes de chaleur par saison (kg/ha)
    lab = {"pluie_mm":"Pluviométrie","seche_max_jours":"Jours secs","T2M_moy":"Température","RH2M_moy":"Humidité","ndvi_integre":"NDVI intégré","ndvi_max":"NDVI maximal"}
    cols = list(lab)
    for csv, name in [("run_expl/strates_mais.csv","fig28_shap_province_saison.png"),("run_expl/strates_haricot.csv","fig34_shap_strates_haricot.png")]:
        m = pd.read_csv(BASE+csv)
        fig, axes = plt.subplots(1, 3, figsize=(6.6, 4.4), sharey=True, gridspec_kw={"wspace":0.06})
        vmax = m[cols].values.max()
        for ax, s in zip(axes, "ABC"):
            g = m[m.saison==s].set_index("province")[cols].sort_index()
            im = ax.imshow(g.values, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(cols))); ax.set_xticklabels([lab[c] for c in cols], rotation=90, fontsize=7)
            ax.set_yticks(range(len(g))); ax.set_yticklabels(g.index, fontsize=7)
            ax.set_title(f"Saison {s}", fontsize=9)
            ax.spines[:].set_visible(False); ax.tick_params(length=0)
            for i in range(g.shape[0]):
                for j in range(g.shape[1]):
                    v = g.values[i,j]
                    ax.text(j, i, fr(v,0 if vmax>100 else 1), ha="center", va="center", fontsize=5.8, color="white" if v > 0.55*vmax else "#1a1a1a")
        cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02); cb.ax.tick_params(labelsize=7); cb.set_label("kg/ha", fontsize=7.5); cb.outline.set_visible(False)
        save(fig, name)

    # fig29 / fig35 LIME : poids moyens, hachures si moins de six graines
    LAB = {"province":"Province","saison":"Saison","pluie_mm":"Pluviométrie","seche_max_jours":"Jours secs","T2M_moy":"Température","RH2M_moy":"Humidité","ndvi_integre":"NDVI intégré","ndvi_max":"NDVI maximal"}
    def parse(path):
        d = {}
        for l in open(path, encoding="utf-8"):
            m = re.match(r"LIMEW (\S+) (\S+) (-?[\d.]+) (-?[\d.]+) (\d+)", l)
            if m: d.setdefault(m.group(1), []).append((LAB[m.group(2)], float(m.group(3)), int(m.group(5))))
        return d
    for log, name, titles in [("run_expl/log_verif_mais_user_env.txt","fig29_lime.png",
            {"élevé":"Rendement élevé (2012, Kirundo, saison A)","médian":"Rendement médian (2013, Karusi, saison A)","faible":"Rendement faible (2011, Karusi, saison C)"}),
            ("run_expl/log_verif_har.txt","fig35_lime_haricot.png",
            {"élevé":"Rendement élevé (2019, 2 172 kg/ha)","médian":"Rendement médian (2015, 713 kg/ha)","faible":"Rendement faible (2011, 38 kg/ha)"})]:
        d = parse(BASE+log)
        fig, axes = plt.subplots(3, 1, figsize=(6.3, 7.2))
        for ax, obs in zip(axes, ["élevé","médian","faible"]):
            items = sorted(d[obs], key=lambda x: x[1])
            ys = range(len(items))
            for y,(v,w,n) in enumerate(items):
                col = POS if w > 0 else NEG
                ax.barh(y, w, color=col, height=0.62, hatch="///" if n < 6 else None, edgecolor="white" if n < 6 else col, lw=0)
                off = 0.025*max(abs(x[1]) for x in items)*2.2
                ax.text(w + (off if w>0 else -off), y, f"{fr(w,1)}  ({n}/10)", va="center", ha="left" if w>0 else "right", fontsize=7.5)
            ax.set_yticks(list(ys)); ax.set_yticklabels([v for v,_,_ in items], fontsize=8)
            ax.axvline(0, color="#333333", lw=0.8)
            lim = max(abs(w) for _,w,_ in items)*1.95
            ax.set_xlim(-lim, lim); ax.grid(axis="x", color="#E5E5E5", lw=0.7); ax.set_axisbelow(True)
            ax.set_title(titles[obs], loc="left", fontsize=9)
            ax.tick_params(axis="y", length=0)
        axes[-1].set_xlabel("Poids LIME moyen (kg/ha) ; entre parenthèses : graines où la variable figure (sur dix)", fontsize=8)
        from matplotlib.patches import Patch as _P
        plt.tight_layout(h_pad=1.0, rect=[0, 0.05, 1, 1])
        fig.legend(handles=[_P(color=POS,label="Effet positif"), _P(color=NEG,label="Effet négatif"), _P(facecolor="white", edgecolor="#555555", hatch="///", label="Présente dans moins de six graines (poids peu fiable)")], loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
        save(fig, name)
    print("bars, strates, LIME ok")


# Partie 2 : Figure de répartition des références (fig17_regen.py) [07_Figures_Memoire/fig17_regen.py]
def partie_2_fig17_regen():
    """Partie 2 : Figure de répartition des références (fig17_regen.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    MAIS = [  # nom, RMSE, IC bas, IC haut (ordre d'affichage = RMSE croissante)
     ("SVR",2160.8,1628,2645),("RandomForest",2177.8,1731,2592),("AdaBoost",2193.6,1689,2665),
     ("ElasticNet",2209.6,1707,2678),("HistGradientBoosting",2223.3,1715,2688),("ArbreDecision",2231.3,1739,2693),
     ("KNN",2239.5,1778,2663),("Ridge",2245.2,1758,2702),("PLS",2247.1,1793,2678),("Lasso",2266.6,1765,2742),
     ("GradientBoosting",2267.4,1755,2738),("LightGBM",2279.9,1805,2709),("XGBoost",2296.6,1803,2730),
     ("Référence",2326.4,1843,2786),("MLP",2679.9,2327,3001)]
    HAR = [
     ("PLS",291.5,211,387),("Lasso",293.6,208,394),("ElasticNet",294.1,209,394),("Référence",300.4,214,404),
     ("SVR",303.1,198,416),("KNN",304.8,214,406),("HistGradientBoosting",308.5,221,400),("AdaBoost",315.1,225,407),
     ("Ridge",318.4,228,403),("GradientBoosting",319.5,236,406),("LightGBM",322.6,231,418),("XGBoost",323.5,235,415),
     ("RandomForest",323.6,231,414),("ArbreDecision",343.9,259,423),("MLP",373.8,289,450)]
    RETENU_PAR = {"Maïs": {"SVR"}, "Haricot": {"PLS"}}
    BLEU, GRIS, GRIS_REF, ROUGE = "#2E75B6", "#BFBFBF", "#8C8C8C", "#C00000"

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={"wspace": 0.45})
    for ax, data, titre, cul in [(axes[0], MAIS, "Maïs : 14 modèles et référence", "Maïs"),
                            (axes[1], HAR, "Haricot : 14 modèles et référence", "Haricot")]:
        RETENU = RETENU_PAR[cul]
        names = [d[0] for d in data][::-1]
        vals = [d[1] for d in data][::-1]
        lo = [d[1]-d[2] for d in data][::-1]
        hi = [d[3]-d[1] for d in data][::-1]
        cols = []
        for n in names:
            if n in RETENU: cols.append(BLEU)
            elif n == "Référence": cols.append(GRIS_REF)
            else: cols.append(GRIS)
        y = range(len(names))
        ax.barh(y, vals, color=cols, height=0.72)
        ax.errorbar(vals, y, xerr=[lo, hi], fmt="none", ecolor="black", elinewidth=1, capsize=3)
        ref = [d[1] for d in data if d[0] == "Référence"][0]
        ax.axvline(ref, color=ROUGE, linestyle="--", linewidth=1.4)
        ax.set_yticks(list(y)); ax.set_yticklabels(names)
        ax.set_xlim(0, max(d[3] for d in data)*1.06)
        ax.set_title(titre, fontsize=12)
        ax.set_xlabel("RMSE hors campagne (kg/ha), IC 95 %")
        for s in ("top", "right"): ax.spines[s].set_visible(False)

    handles = [Patch(color=BLEU, label="Modèle retenu"), Patch(color=GRIS, label="Autres modèles"),
               Patch(color=GRIS_REF, label="Référence agrégée"),
               Line2D([0], [0], color=ROUGE, linestyle="--", label="Niveau de la référence")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=9)
    fig.savefig("figures/fig17_comparaison_modeles.png", dpi=200, bbox_inches="tight")
    print("OK")


# Partie 3 : Figure des facteurs du haricot (fig_har_new.py) [07_Figures_Memoire/fig_har_new.py]
def partie_3_fig_har_new():
    """Partie 3 : Figure des facteurs du haricot (fig_har_new.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    OUT = "./work_latex/figures/"
    lab = {"pluie_mm":"pluviométrie","seche_max_jours":"jours secs","T2M_moy":"température","RH2M_moy":"humidité","ndvi_integre":"NDVI intégré","ndvi_max":"NDVI maximal"}
    cols = list(lab)
    # top 3 counts (haricot, hors campagne)
    top3 = {"NDVI maximal":8,"humidité relative":6,"NDVI intégré":5,"pluviométrie":4,"jours secs maximaux":2,"température":2,"province":0,"saison":0}
    items = sorted(top3.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh([k for k,_ in items], [v for _,v in items], color=["#1f4e79" if k in ("province","saison") else "#b8c4d0" for k,_ in items])
    for y,(k,v) in enumerate(items): ax.text(v+0.15, y, str(v), va="center", fontsize=8)
    ax.set_xlabel("Nombre de campagnes (sur neuf) où la variable figure dans le top 3", fontsize=9)
    ax.tick_params(labelsize=8); ax.grid(axis="x", linestyle=":", alpha=0.5); ax.set_xlim(0, 9.5)
    fig.text(0.5, 0.01, "Barres foncées : province et saison. Contributions SHAP hors campagne, PLS du haricot.", ha="center", fontsize=7.5)
    plt.tight_layout(rect=[0,0.04,1,1]); plt.savefig(OUT+"fig33_top3_haricot.png", dpi=200); plt.close()
    # strata heatmap
    m = pd.read_csv(BASE := "./run_expl/strates_haricot.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 4.6), sharey=True, gridspec_kw={"wspace":0.08})
    vmax = m[cols].values.max()
    for ax, s in zip(axes, "ABC"):
        g = m[m.saison==s].set_index("province")[cols].sort_index()
        im = ax.imshow(g.values, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([lab[c] for c in cols], rotation=90, fontsize=6.5)
        ax.set_yticks(range(len(g))); ax.set_yticklabels(g.index, fontsize=6.5)
        ax.set_title(f"Saison {s}", fontsize=8.5)
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                v = g.values[i,j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.5, color="white" if v > 0.6*vmax else "black")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02); cb.ax.tick_params(labelsize=6.5); cb.set_label("kg/ha", fontsize=7)
    plt.savefig(OUT+"fig34_shap_strates_haricot.png", dpi=200, bbox_inches="tight"); plt.close()
    print("ok")


# Partie 4 : Figures LIME (fig_lime_all.py) [07_Figures_Memoire/fig_lime_all.py]
def partie_4_fig_lime_all():
    """Partie 4 : Figures LIME (fig_lime_all.py)."""
    import re, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BASE = "."
    OUT = BASE + "work_latex/figures/"
    LAB = {"province":"Province","saison":"Saison","pluie_mm":"Pluviométrie","seche_max_jours":"Jours secs",
           "T2M_moy":"Température","RH2M_moy":"Humidité relative","ndvi_integre":"NDVI intégré","ndvi_max":"NDVI maximal"}
    def parse(path):
        d = {}
        for l in open(path, encoding="utf-8"):
            m = re.match(r"LIMEW (\S+) (\S+) (-?[\d.]+) (-?[\d.]+) (\d+)", l)
            if m:
                d.setdefault(m.group(1), []).append((LAB[m.group(2)], float(m.group(3)), int(m.group(5))))
        return d
    def tex(d, obsnames):
        rows = []
        for obs in ["élevé","médian","faible"]:
            items = sorted(d[obs], key=lambda x: -abs(x[1]))
            for k,(v,w,n) in enumerate(items):
                star = "$^{\\ast}$" if n < 6 else ""
                sign = "+" if w > 0 else "-"
                val = f"${sign}{abs(w):.1f}$".replace(".", "{,}")
                first = (f"\\multirow{{{len(items)}}}{{4.6cm}}{{{obsnames[obs]}}}" if k == 0 else "")
                rows.append(f" {first} & {v}{star} & {val} & {n}\\\\")
            if obs != "faible": rows.append("\\midrule")
        return "\n".join(rows)
    def make_fig(d, obsnames, fname):
        fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.6))
        for ax, obs in zip(axes, ["élevé","médian","faible"]):
            items = sorted(d[obs], key=lambda x: x[1])
            labels = [f"{v} ({n}/10)" for v,_,n in items]
            ws = [w for _,w,_ in items]
            bars = ax.barh(labels, ws, color=["#1f4e79" if w>0 else "#b8c4d0" for w in ws])
            for b,(v,w,n) in zip(bars, items):
                if n < 6: b.set_hatch("///"); b.set_edgecolor("white")
            ax.axvline(0, color="black", lw=0.6); ax.tick_params(labelsize=7)
            ax.set_title(obsnames[obs], fontsize=8.5); ax.grid(axis="x", linestyle=":", alpha=0.5)
            ax.set_xlabel("Poids LIME moyen (kg/ha)", fontsize=7.5)
        plt.tight_layout(rect=[0,0.03,1,1])
        fig.text(0.5, 0.005, "Bleu : poids positif ; gris : poids négatif ; hachures : variable présente dans moins de six graines. Entre parenthèses : nombre de graines (sur dix).", ha="center", fontsize=7)
        plt.savefig(OUT+fname, dpi=200); plt.close()
    # maize
    dm = parse(BASE+"run_expl/log_mais2.txt")
    nm = {"élevé":"Élevé (2012, Kirundo, saison A)","médian":"Médian (2013, Karusi, saison A)","faible":"Faible (2011, Karusi, saison C)"}
    make_fig(dm, nm, "fig29_lime.png"); open(BASE+"lime_mais.tex","w",encoding="utf-8").write(tex(dm, nm))
    # haricot
    dh = parse(BASE+"run_expl/log_har_full.txt")
    nh = {"élevé":"Élevé (2019, 2\\,172 kg/ha)","médian":"Médian (2015, 713 kg/ha)","faible":"Faible (2011, 38 kg/ha)"}
    make_fig(dh, nh, "fig35_lime_haricot.png"); open(BASE+"lime_har.tex","w",encoding="utf-8").write(tex(dh, nh))
    print({k:len(v) for k,v in dm.items()}, {k:len(v) for k,v in dh.items()})


# Partie 5 : Figures du maïs (fig_maize_new.py) [07_Figures_Memoire/fig_maize_new.py]
def partie_5_fig_maize_new():
    """Partie 5 : Figures du maïs (fig_maize_new.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT = "./work_latex/figures/"
    def bars(d, fname, xlabel, note, xlim, dark, fmt="{:.1f}"):
        items = sorted(d.items(), key=lambda kv: kv[1])
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        cols = ["#1f4e79" if k in dark else "#b8c4d0" for k,_ in items]
        ax.barh([k for k,_ in items], [v for _,v in items], color=cols)
        for y,(k,v) in enumerate(items):
            ax.text(v+xlim*0.012, y, fmt.format(v).replace(".", ","), va="center", fontsize=8)
        ax.set_xlabel(xlabel, fontsize=9); ax.tick_params(labelsize=8)
        ax.grid(axis="x", linestyle=":", alpha=0.5); ax.set_xlim(0, xlim)
        fig.text(0.5, 0.01, note, ha="center", fontsize=7.5)
        plt.tight_layout(rect=[0,0.04,1,1]); plt.savefig(OUT+fname, dpi=200); plt.close()

    perm = {"NDVI maximal":217.86,"province":182.67,"humidité relative":167.08,"saison":124.03,
            "jours secs maximaux":102.40,"pluviométrie":98.64,"température":86.28,"NDVI intégré":84.50}
    bars(perm, "fig24_importance_permutation.png", "Hausse de RMSE après permutation (kg/ha)",
         "Modèle SVR ajusté sur les neuf campagnes ; lecture descriptive.", 250, [], fmt="{:.1f}")

    shap = {"province":272.6,"saison":226.4,"humidité relative":173.4,"pluviométrie":160.4,
            "température":159.5,"NDVI maximal":145.1,"jours secs maximaux":83.0,"NDVI intégré":45.8}
    bars(shap, "fig26_shap_global.png", "Moyenne des valeurs absolues de SHAP (kg/ha)",
         "Barres foncées : province et saison. SVR à noyau radial, ajusté sur les neuf campagnes.", 310, ["province","saison"], fmt="{:.1f}")

    top3 = {"province":9,"saison":7,"humidité relative":6,"NDVI maximal":2,"pluviométrie":2,"température":1,"jours secs maximaux":0,"NDVI intégré":0}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    items = sorted(top3.items(), key=lambda kv: kv[1])
    ax.barh([k for k,_ in items], [v for _,v in items], color=["#1f4e79" if k in ("province","saison") else "#b8c4d0" for k,_ in items])
    for y,(k,v) in enumerate(items): ax.text(v+0.15, y, str(v), va="center", fontsize=8)
    ax.set_xlabel("Nombre de campagnes (sur neuf) où la variable figure dans le top 3", fontsize=9)
    ax.tick_params(labelsize=8); ax.grid(axis="x", linestyle=":", alpha=0.5); ax.set_xlim(0, 10.5)
    fig.text(0.5, 0.01, "Barres foncées : province et saison. Contributions SHAP hors campagne, SVR du maïs.", ha="center", fontsize=7.5)
    plt.tight_layout(rect=[0,0.04,1,1]); plt.savefig(OUT+"fig27_shap_top3.png", dpi=200); plt.close()
    print("ok")


# Partie 6 : Figure SHAP du haricot (fig_shap_har.py) [07_Figures_Memoire/fig_shap_har.py]
def partie_6_fig_shap_har():
    """Partie 6 : Figure SHAP du haricot (fig_shap_har.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    imp = {"humidité relative":9.6,"NDVI maximal":9.5,"pluviométrie":8.6,"NDVI intégré":7.2,
           "jours secs maximaux":6.4,"saison":2.2,"température":2.2,"province":1.2}
    items = sorted(imp.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    cols = ["#1f4e79" if k in ("province","saison") else "#b8c4d0" for k,_ in items]
    ax.barh([k for k,_ in items], [v for _,v in items], color=cols)
    for y,(k,v) in enumerate(items):
        ax.text(v+0.15, y, f"{v:.1f}".replace(".", ","), va="center", fontsize=8)
    ax.set_xlabel("Moyenne des valeurs absolues de SHAP (kg/ha)", fontsize=9)
    ax.tick_params(labelsize=8); ax.grid(axis="x", linestyle=":", alpha=0.5); ax.set_xlim(0, 11)
    fig.text(0.5, 0.01, "Barres foncées : province et saison. PLS à une composante, ajusté sur les neuf campagnes.", ha="center", fontsize=7.5)
    plt.tight_layout(rect=[0,0.04,1,1])
    plt.savefig("./work_latex/figures/fig31_shap_haricot.png", dpi=200)
    print("ok")


# Partie 7 : Figure LIME par strates (fig_strates_lime.py) [07_Figures_Memoire/fig_strates_lime.py]
def partie_7_fig_strates_lime():
    """Partie 7 : Figure LIME par strates (fig_strates_lime.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np, pandas as pd
    OUT = "./work_latex/figures/"
    m = pd.read_csv("run_expl/strates_mais.csv")
    cols = ["pluie_mm","seche_max_jours","T2M_moy","RH2M_moy","ndvi_integre","ndvi_max"]
    lab = {"pluie_mm":"pluviométrie","seche_max_jours":"jours secs","T2M_moy":"température","RH2M_moy":"humidité","ndvi_integre":"NDVI intégré","ndvi_max":"NDVI maximal"}
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 4.6), sharey=True, gridspec_kw={"wspace":0.08})
    vmax = m[cols].values.max()
    for ax, s in zip(axes, "ABC"):
        g = m[m.saison==s].set_index("province")[cols].sort_index()
        im = ax.imshow(g.values, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([lab[c] for c in cols], rotation=90, fontsize=6.5)
        ax.set_yticks(range(len(g))); ax.set_yticklabels(g.index, fontsize=6.5)
        ax.set_title(f"Saison {s}", fontsize=8.5)
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                v = g.values[i,j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.5, color="white" if v > 0.6*vmax else "black")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02); cb.ax.tick_params(labelsize=6.5); cb.set_label("kg/ha", fontsize=7)
    plt.savefig(OUT+"fig28_shap_province_saison.png", dpi=200, bbox_inches="tight"); plt.close()

    W = {
     "Élevé (2012, Kirundo, saison A)": [("Province",589.0,10),("Saison",-279.7,10),("Jours secs",130.0,9),("NDVI intégré",113.7,10),("Température",96.7,7),("NDVI maximal",-90.6,10)],
     "Médian (2013, Karusi, saison A)": [("Province",-318.6,10),("Saison",-285.5,10),("Pluviométrie",269.1,10),("Humidité",132.8,9),("Jours secs",116.8,10),("NDVI intégré",112.4,8)],
     "Faible (2011, Karusi, saison C)": [("Pluviométrie",-482.1,10),("Province",-285.1,9),("Température",252.1,10),("NDVI intégré",-170.4,10),("Jours secs",-147.0,10),("NDVI maximal",-141.2,6)],
    }
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 7.4))
    for ax, (t, items) in zip(axes, W.items()):
        items = sorted(items, key=lambda x: x[1])
        ax.barh([f"{a} ({n}/10)" for a,_,n in items], [w for _,w,_ in items], color=["#1f4e79" if w>0 else "#b8c4d0" for _,w,_ in items])
        ax.axvline(0, color="black", lw=0.6); ax.set_title(t, fontsize=8.5); ax.tick_params(labelsize=7)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.set_xlabel("Poids LIME moyen (kg/ha)", fontsize=7.5)
    fig.text(0.5, 0.005, "Bleu foncé : poids positif ; gris : poids négatif. Entre parenthèses : nombre de graines (sur dix) où la variable figure.", ha="center", fontsize=7)
    plt.tight_layout(rect=[0,0.03,1,1]); plt.savefig(OUT+"fig29_lime.png", dpi=200); plt.close()
    print("ok")


# Partie 8 : Figure des temps de calcul (fig_temps.py) [07_Figures_Memoire/fig_temps.py]
def partie_8_fig_temps():
    """Partie 8 : Figure des temps de calcul (fig_temps.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Temps total par pli (apprentissage + prédiction), secondes, mesurés sur la même machine
    mais = {"Référence":0.004,"Ridge":0.367,"Lasso":0.297,"Elastic Net":0.730,"KNN":0.291,"SVR":0.700,
            "Forêt aléatoire":11.510,"Gradient Boosting":8.681,"MLP":17.511,"XGBoost":17.759,
            "LightGBM":2.550,"Hist. Gradient Boosting":3.837,"Arbre de décision":0.664,"AdaBoost":4.508,"PLS":0.262}
    hari = {"Référence":0.006,"Ridge":0.404,"Lasso":0.465,"Elastic Net":0.872,"KNN":0.238,"SVR":0.702,
            "Forêt aléatoire":11.583,"Gradient Boosting":8.775,"MLP":13.517,"XGBoost":17.861,
            "LightGBM":2.336,"Hist. Gradient Boosting":3.991,"Arbre de décision":0.671,"AdaBoost":4.691,"PLS":0.264}
    retenus = {"mais":["SVR","Forêt aléatoire","AdaBoost","Elastic Net"],
               "haricot":["PLS","Lasso","Elastic Net","SVR"]}

    fig, axes = plt.subplots(1, 2, figsize=(10, 6.2), sharex=True)
    for ax, (nom, data, key, titre) in zip(axes, [("mais", mais, "mais", "Maïs"), ("haricot", hari, "haricot", "Haricot")]):
        items = sorted(data.items(), key=lambda kv: kv[1])
        labels = [k for k, _ in items]
        vals = [v for _, v in items]
        cols = ["#1f4e79" if l in retenus[key] else "#b8c4d0" for l in labels]
        ax.barh(labels, vals, color=cols)
        ax.set_xscale("log")
        ax.set_title(titre, fontsize=11)
        ax.set_xlabel("Temps par pli (s, échelle logarithmique)", fontsize=9)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.tick_params(labelsize=8)
        for y, v in enumerate(vals):
            ax.text(v * 1.08, y, (f"{v:.3f}" if v < 0.01 else f"{v:.2f}").replace(".", ","), va="center", fontsize=7)
        ax.set_xlim(0.002, 60)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#1F4E79",label="Modèle retenu"), Patch(color="#B8C4D0",label="Autre modèle")], loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.24)
    fig.text(0.5, -0.03, "Machine : processeur Intel à 4 cœurs.", ha="center", fontsize=7.5)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig("./work_latex/figures/fig30_temps_reponse.png", dpi=200, bbox_inches="tight")
    print("ok")


# Exécution des parties, dans l'ordre
PARTIES = [
    partie_1_expl_style,
    partie_2_fig17_regen,
    partie_3_fig_har_new,
    partie_4_fig_lime_all,
    partie_5_fig_maize_new,
    partie_6_fig_shap_har,
    partie_7_fig_strates_lime,
    partie_8_fig_temps,
]

if __name__ == "__main__":
    for partie in PARTIES:
        partie()
