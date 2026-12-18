"""Étape 06 : interprétabilité (SHAP, LIME, PDP/ICE). Usage : python 06_interpretabilite_shap.py mais | haricot.
La bibliothèque pipeline_v3 est incluse. Les parties 6 (maïs), 7 et 8 (haricot) ne s'exécutent que pour leur culture."""
import sys, os

# Bibliothèque commune (pipeline_v3) : données, seuil d'implausibilité, candidats, validation, métriques.
# Usage : python FICHIER.py mais   |   python FICHIER.py haricot
P = sys.modules[__name__]   # alias utilisé par les parties ci-dessous
pm = P

"""Pipeline v3 : remplacement des rendements implausibles et sélection des variables
recalculés à l'intérieur de chaque pli (aucune information de la campagne évaluée).
Sans TabNet. Usage : python pipeline_v3.py mais|haricot
"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
CULT = sys.argv[1]  # culture : mais ou haricot
THR = {"mais": 15000, "haricot": 3000}[CULT]
Y = "rdt_source"; G = "campagne"
CLIM = ["pluie_mm", "seche_max_jours", "T2M_moy", "RH2M_moy", "ndvi_integre", "ndvi_max"]
CLIM_SEUL = ["pluie_mm", "seche_max_jours", "T2M_moy", "RH2M_moy"]
CAT = ["province", "saison"]
RHO_MAX = 0.8
OUT = f"resultats_v3_{CULT}"; os.makedirs(OUT, exist_ok=True)
RS = 0

raw = pd.read_csv("base_v2.csv")
d = raw[(raw.culture == CULT) & raw.motif_exclusion.isna()].dropna(subset=[Y] + CLIM).copy()
d = d.reset_index(drop=True)
CAMPS = sorted(d[G].unique())
IMP = d[Y] > THR                       # rendements implausibles (rdt_source)

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, AdaBoostRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.cross_decomposition import PLSRegression
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import r2_score

CANDIDATS = {
    "Ridge": (Ridge(), {"alpha": [0.1, 1, 10, 100]}),
    "Lasso": (Lasso(max_iter=20000), {"alpha": [0.01, 0.1, 1, 10]}),
    "ElasticNet": (ElasticNet(max_iter=20000), {"alpha": [0.1, 1, 10], "l1_ratio": [0.2, 0.5, 0.8]}),
    "KNN": (KNeighborsRegressor(), {"n_neighbors": [3, 5, 9]}),
    "SVR": (SVR(), {"C": [1, 10, 100], "gamma": ["scale", 0.1]}),
    "RandomForest": (RandomForestRegressor(n_estimators=300, random_state=RS), {"min_samples_leaf": [2, 3, 5]}),
    "GradientBoosting": (GradientBoostingRegressor(random_state=RS), {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1], "max_depth": [2, 3]}),
    "MLP": (MLPRegressor(max_iter=3000, random_state=RS), {"hidden_layer_sizes": [(16,), (32, 16)], "alpha": [1e-3, 1e-2]}),
    "XGBoost": (XGBRegressor(n_estimators=300, random_state=RS, verbosity=0), {"max_depth": [2, 3], "learning_rate": [0.03, 0.1], "subsample": [0.8, 1.0]}),
    "LightGBM": (LGBMRegressor(n_estimators=300, random_state=RS, verbose=-1, min_child_samples=5), {"max_depth": [2, 3], "learning_rate": [0.03, 0.1], "num_leaves": [4, 8]}),
    "HistGradientBoosting": (HistGradientBoostingRegressor(random_state=RS), {"max_depth": [2, 3], "learning_rate": [0.03, 0.1], "min_samples_leaf": [5, 10]}),
    "ArbreDecision": (DecisionTreeRegressor(random_state=RS), {"max_depth": [2, 3, 4], "min_samples_leaf": [3, 5, 10]}),
    "AdaBoost": (AdaBoostRegressor(random_state=RS), {"n_estimators": [50, 150], "learning_rate": [0.03, 0.1]}),
    "PLS": (PLSRegression(scale=False), {"n_components": [1, 2, 3]}),
}

def build_model(estimator, clim):
    pre = ColumnTransformer([
        ("num", StandardScaler(), clim),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_ACTIVE),
    ]) if CAT_ACTIVE else ColumnTransformer([("num", StandardScaler(), clim)])
    pipe = Pipeline([("pre", pre), ("m", estimator)])
    return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())

CAT_ACTIVE = CAT

def replaced_y(train_camps):
    """Cible : rendements implausibles remplacés par la médiane des rendements plausibles
    des campagnes d'entraînement (même province et saison ; à défaut même saison)."""
    m = d[G].isin(train_camps) & ~IMP
    base = d.loc[m]
    med_ps = base.groupby(["province", "saison"])[Y].median()
    med_s = base.groupby("saison")[Y].median()
    y = d[Y].astype(float).copy()
    for i in d.index[IMP]:
        k = (d.at[i, "province"], d.at[i, "saison"])
        y.at[i] = med_ps.get(k, med_s.get(k[1], base[Y].median()))
    return y

def select_clim(tr_idx, clim):
    """Sélection par corrélation (Spearman) sur le jeu d'entraînement : une variable est écartée
    si |rho| > RHO_MAX avec une variable déjà retenue (ordre de la liste)."""
    kept = []
    if len(tr_idx) < 5:
        return list(clim)
    c = d.loc[tr_idx, clim].corr(method="spearman").abs()
    for v in clim:
        if all(c.at[v, k] <= RHO_MAX for k in kept):
            kept.append(v)
    return kept

def reference_fit(y_tr, tr):
    moy = pd.Series(y_tr.loc[tr.index].values, index=pd.MultiIndex.from_frame(tr[["province", "saison"]])).groupby(level=[0, 1]).mean()
    g = float(y_tr.loc[tr.index].mean())
    return moy, g

def predict_ref(moy, g, te):
    return np.array([moy.get((p, s), g) for p, s in zip(te.province, te.saison)])

def fit_predict(name, train_camps, test_camps, clim=CLIM, cat=True):
    """Ajuste le modèle `name` sur train_camps (cible et sélection recalculées dans le pli) et prédit test_camps."""
    global CAT_ACTIVE
    y = replaced_y(train_camps)
    tr = d[d[G].isin(train_camps)]; te = d[d[G].isin(test_camps)]
    if name == "Référence":
        moy, g = reference_fit(y, tr)
        return predict_ref(moy, g, te), y.loc[te.index].values, None
    kept = select_clim(tr.index, clim)
    CAT_ACTIVE = CAT if cat else []
    est, grid = CANDIDATS[name]
    feats = kept + (CAT if cat else [])
    gs = GridSearchCV(build_model(est, kept), param_grid={f"regressor__m__{k}": v for k, v in grid.items()},
                      cv=GroupKFold(n_splits=min(4, len(train_camps))), scoring="neg_root_mean_squared_error")
    gs.fit(tr[feats], y.loc[tr.index], groups=tr[G])
    return gs.predict(te[feats]), y.loc[te.index].values, {"kept": kept, "params": {k.replace("regressor__m__", ""): v for k, v in gs.best_params_.items()}}

def metriques(y, p):
    e = np.asarray(y) - np.asarray(p)
    return {"R2": r2_score(y, p), "RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
            "MAPE_%": float(np.mean(np.abs(e) / np.asarray(y)) * 100), "biais": float(np.mean(e))}

def ic_rmse(err_by_camp, n_boot=1000, seed=RS):
    rng = np.random.default_rng(seed); camps = sorted(err_by_camp); vals = []
    for _ in range(n_boot):
        t = rng.choice(camps, size=len(camps), replace=True)
        vals.append(np.sqrt(np.mean(np.concatenate([err_by_camp[c] for c in t]) ** 2)))
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]

def loco(name, clim=CLIM, cat=True, camps=None):
    """Validation par campagne laissée de côté : prédictions hors campagne et détails."""
    camps = camps or CAMPS
    pred = pd.Series(index=d.index, dtype=float); yt = pd.Series(index=d.index, dtype=float); info = {}
    for c in camps:
        tr_c = [x for x in camps if x != c]
        p, yy, inf = fit_predict(name, tr_c, [c], clim, cat)
        te_idx = d.index[d[G] == c]
        pred.loc[te_idx] = p; yt.loc[te_idx] = yy
        info[str(c)] = inf
    return pred, yt, info

def nested_choice(train_camps):
    """Sélection interne : LOCO sur les campagnes d'entraînement, règle RMSE puis MAE, référence comprise."""
    scores = {}
    for name in ["Référence"] + list(CANDIDATS):
        p_all, y_all, idx_all = [], [], []
        for c in train_camps:
            tr_c = [x for x in train_camps if x != c]
            p, yy, _ = fit_predict(name, tr_c, [c])
            p_all += list(p); y_all += list(yy)
        e = np.array(y_all) - np.array(p_all)
        scores[name] = (float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e))))
    ref = scores["Référence"][0]
    cand = {k: v for k, v in scores.items() if k != "Référence"}
    best = min(cand, key=lambda k: (cand[k][0], cand[k][1]))
    return best if cand[best][0] < ref else "Référence"
# Partie 1 : SHAP par campagne laissée de côté (shap_loco.py) [06_Interpretabilite_SHAP/shap_loco.py]
def partie_1_shap_loco():
    """Partie 1 : SHAP par campagne laissée de côté (shap_loco.py)."""
    import os; os.makedirs("figures", exist_ok=True)
    import json, warnings, numpy as np, pandas as pd, matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt, shap
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.svm import SVR
    warnings.filterwarnings("ignore"); np.random.seed(0)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    CLIM = ["pluie_mm","seche_max_jours","T2M_moy","RH2M_moy","ndvi_integre","ndvi_max"]; CAT=["province","saison"]; COLS=CLIM+CAT
    d = pd.read_csv("base_v2.csv"); d = d[(d.culture=="mais") & d.motif_exclusion.isna()].dropna(subset=["rdt_retenu"]+CLIM).copy()
    d["saison"]=d["saison"].astype(str); d=d.reset_index(drop=True)
    def make():
        pre = ColumnTransformer([("num", StandardScaler(), CLIM), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
        return TransformedTargetRegressor(Pipeline([("pre", pre), ("m", SVR(C=1, gamma="scale"))]), transformer=StandardScaler())
    parts=[]; rows=[]
    for camp in sorted(d.campagne.unique()):
        tr = d[d.campagne!=camp]; te = d[d.campagne==camp]
        m = make().fit(tr[COLS], tr.rdt_retenu)
        bg = tr[COLS].sample(100, random_state=0)
        ex = shap.KernelExplainer(lambda z: m.predict(pd.DataFrame(z, columns=COLS)), bg.values)
        sv = pd.DataFrame(ex.shap_values(te[COLS].values, nsamples=300, silent=True), columns=COLS, index=te.index)
        sv["campagne"]=camp; parts.append(sv)
        imp = sv[COLS].abs().mean().sort_values(ascending=False)
        rows.append({"campagne": int(camp), "n": len(te), **{c: round(float(imp[c]),1) for c in COLS},
                     "top3": " > ".join(imp.index[:3])})
        print(camp, rows[-1]["top3"], flush=True)
    S = pd.concat(parts).sort_index()
    S.to_csv("shap_loco_mais.csv", index=False)
    T = pd.DataFrame(rows); T.to_csv("shap_loco_par_campagne.csv", index=False)
    A = S[COLS].abs().values
    rng = np.random.default_rng(42); camps = T.campagne.values
    boot=[]
    for _ in range(1000):
        c = rng.choice(camps, len(camps), replace=True)
        idx = np.concatenate([np.where(S.campagne.values==k)[0] for k in c])
        boot.append(A[idx].mean(0))
    boot=np.array(boot)
    glob = {c: {"moy": round(float(A[:,k].mean()),1), "ic": [round(float(np.percentile(boot[:,k],2.5)),1), round(float(np.percentile(boot[:,k],97.5)),1)]} for k,c in enumerate(COLS)}
    # frequence de la premiere place et des trois premieres places par campagne
    top1 = T.apply(lambda r: max(COLS, key=lambda c: r[c]), axis=1).value_counts().to_dict()
    top3_prov_sais = int(sum(set(r.split(" > ")) >= {"province","saison"} or ("province" in r.split(" > ") or "saison" in r.split(" > ")) for r in T.top3))
    res={"global_hors_echantillon": glob, "premiere_place_par_campagne": top1,
         "campagnes_ou_province_ou_saison_dans_top3": top3_prov_sais, "n_campagnes": len(T)}
    json.dump(res, open("shap_loco.json","w"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    # figure
    order = sorted(COLS, key=lambda c: -glob[c]["moy"])
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    y = np.arange(len(order))[::-1]
    vals=[glob[c]["moy"] for c in order]; lo=[glob[c]["moy"]-glob[c]["ic"][0] for c in order]; hi=[glob[c]["ic"][1]-glob[c]["moy"] for c in order]
    ax.barh(y, vals, color="#2E75B6", height=0.6)
    ax.errorbar(vals, y, xerr=[lo,hi], fmt="none", ecolor="black", lw=0.8, capsize=2)
    ax.set_yticks(y); ax.set_yticklabels(order); ax.set_xlabel("|SHAP| moyen hors échantillon (kg/ha), IC bootstrap par campagne 95 %")
    ax.set_title("Importance globale calculée sur prédictions hors campagne")
    plt.tight_layout(); plt.savefig("figures/fig_shap_loco_mais.png", dpi=200); plt.close()
    print("figure ok")


# Partie 2 : SHAP pour H3 : stabilité des classements par strate (shap_h3.py) [06_Interpretabilite_SHAP/shap_h3.py]
def partie_2_shap_h3():
    """Partie 2 : SHAP pour H3 : stabilité des classements par strate (shap_h3.py)."""
    import sys, json, warnings
    import numpy as np, pandas as pd
    import shap
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.svm import SVR
    from sklearn.linear_model import ElasticNet
    warnings.filterwarnings("ignore")
    np.random.seed(0)
    MODELS = {"mais": lambda: SVR(C=1, gamma="scale"),
              "haricot": lambda: ElasticNet(alpha=1, l1_ratio=0.2, max_iter=20000)}
    CLIM = ["pluie_mm", "seche_max_jours", "T2M_moy", "RH2M_moy", "ndvi_integre", "ndvi_max"]
    CAT = ["province", "saison"]
    d = pd.read_csv("base_v2.csv")
    d = d[(d.culture == CULT) & d.motif_exclusion.isna()].dropna(subset=["rdt_retenu"] + CLIM).copy()
    d["saison"] = d["saison"].astype(str)

    def fit(cols_cat):
        cols = CLIM + cols_cat
        cat_tr = [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cols_cat)] if cols_cat else []
        pre = ColumnTransformer([("num", StandardScaler(), CLIM)] + cat_tr)
        m = TransformedTargetRegressor(Pipeline([("pre", pre), ("m", MODELS[CULT]())]),
                                       transformer=StandardScaler())
        m.fit(d[cols], d["rdt_retenu"])
        return m, cols

    def shap_by_feature(m, cols):
        X = d[cols]
        bg = X.sample(40, random_state=0)
        f = lambda z: m.predict(pd.DataFrame(z, columns=cols))
        ex = shap.KernelExplainer(f, bg.values)
        sv = ex.shap_values(X.values, nsamples=150, silent=True)
        return pd.DataFrame(np.abs(sv), columns=cols, index=d.index)

    # stratified model: all features; aggregated: climate only (same estimator)
    m_s, cols_s = fit(CAT)
    S = shap_by_feature(m_s, cols_s)
    m_a, cols_a = fit([])
    A = shap_by_feature(m_a, cols_a)

    glob_s = S.mean().sort_values(ascending=False)
    glob_a = A[CLIM].mean().sort_values(ascending=False)
    out = {"culture": CULT, "importance_globale_stratifiee": S.mean().sort_values(ascending=False).round(3).to_dict(),
           "importance_globale_agregee": glob_a.round(3).to_dict(),
           "top3_agrege": list(glob_a.index[:3]), "note": "classement restreint aux 6 variables climatiques et spectrales communes aux deux modeles"}
    rows = []
    for (sais, prov), g in d.groupby(["saison", "province"]):
        idx = g.index
        top_s = S.loc[idx, CLIM].mean().sort_values(ascending=False)
        t3 = list(top_s.index[:3])
        rows.append({"saison": sais, "province": prov, "n": len(idx),
                     "top3_strate": " > ".join(t3),
                     "differe_agrege": t3 != out["top3_agrege"]})
    df = pd.DataFrame(rows)
    out["strates"] = len(df)
    moy_strates = pd.DataFrame({f"{s}|{p}": S.loc[g.index, CLIM].mean() for (s,p), g in d.groupby(["saison","province"])}).T
    moy_strates.to_csv(f"shap_strates_matrice_{CULT}.csv")
    out["strates_ou_classement_differe"] = int(df.differe_agrege.sum())
    out["part_differe"] = round(float(df.differe_agrege.mean()), 3)
    out["h3_validee_si_part_ge_0_5"] = bool(df.differe_agrege.mean() >= 0.5)
    df.to_csv(f"shap_h3_{CULT}.csv", index=False)
    json.dump(out, open(f"shap_h3_{CULT}.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


# Partie 3 : Explications SHAP et LIME du maïs (explic_mais.py) [06_Interpretabilite_SHAP/explic_mais.py]
def partie_3_explic_mais():
    """Partie 3 : Explications SHAP et LIME du maïs (explic_mais.py)."""
    import os; os.makedirs("figures", exist_ok=True)
    import json, warnings, numpy as np, pandas as pd, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt, shap
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.svm import SVR
    from sklearn.inspection import PartialDependenceDisplay
    from lime.lime_tabular import LimeTabularExplainer
    warnings.filterwarnings("ignore"); np.random.seed(0)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    CLIM = ["pluie_mm","seche_max_jours","T2M_moy","RH2M_moy","ndvi_integre","ndvi_max"]
    CAT = ["province","saison"]; COLS = CLIM + CAT
    d = pd.read_csv("base_v2.csv")
    d = d[(d.culture=="mais") & d.motif_exclusion.isna()].dropna(subset=["rdt_retenu"]+CLIM).copy()
    d["saison"] = d["saison"].astype(str)
    X = d[COLS].reset_index(drop=True); y = d["rdt_retenu"].reset_index(drop=True)
    pre = ColumnTransformer([("num", StandardScaler(), CLIM), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    model = TransformedTargetRegressor(Pipeline([("pre", pre), ("m", SVR(C=1, gamma="scale"))]), transformer=StandardScaler())
    model.fit(X, y)
    out = {}
    # 1. PDP et ICE
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    PartialDependenceDisplay.from_estimator(model, X, features=["ndvi_max","pluie_mm"], kind="both",
        subsample=60, random_state=0, ax=axes, ice_lines_kw={"color":"#8C8C8C","alpha":0.25,"lw":0.6},
        pd_line_kw={"color":"#C00000","lw":2})
    for a in axes: a.set_ylabel("Rendement prédit (kg/ha)")
    axes[0].set_title("NDVI max"); axes[1].set_title("Pluviométrie (mm)")
    plt.tight_layout(); plt.savefig("figures/fig_pdp_ice_mais.png", dpi=200); plt.close()
    # 2. SHAP global (KernelSHAP sur variables brutes)
    bg = X.sample(40, random_state=0)
    ex = shap.KernelExplainer(lambda z: model.predict(pd.DataFrame(z, columns=COLS)), bg.values)
    sv = ex.shap_values(X.values, nsamples=150, silent=True)
    S = pd.DataFrame(sv, columns=COLS)
    S.to_csv("shap_global_mais.csv", index=False)
    imp = S.abs().mean().sort_values()
    out["shap_global_abs_moy"] = imp.round(1).to_dict()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios":[1,1.3]})
    axes[0].barh(imp.index, imp.values, color="#2E75B6"); axes[0].set_xlabel("|SHAP| moyen (kg/ha)")
    axes[0].set_title("Importance globale (KernelSHAP)")
    sc = axes[1].scatter(X["ndvi_max"], S["ndvi_max"], c=X["pluie_mm"], cmap="Blues", s=12, edgecolor="none")
    axes[1].axhline(0, color="black", lw=0.6, ls=":")
    axes[1].set_xlabel("NDVI max"); axes[1].set_ylabel("Contribution SHAP de NDVI max (kg/ha)")
    axes[1].set_title("Dépendance SHAP : NDVI max"); cb = fig.colorbar(sc, ax=axes[1]); cb.set_label("Pluie (mm)")
    plt.tight_layout(); plt.savefig("figures/fig_shap_global_mais.png", dpi=200); plt.close()
    # 3. LIME exploratoire sur trois observations
    codes = {c: sorted(X[c].unique()) for c in CAT}
    Xn = X.copy()
    for c in CAT: Xn[c] = Xn[c].map({v:i for i,v in enumerate(codes[c])})
    def pred(z):
        df = pd.DataFrame(z, columns=COLS)
        for c in CAT: df[c] = [codes[c][int(round(v))] for v in df[c]]
        return model.predict(df)
    lime = LimeTabularExplainer(Xn.values, feature_names=COLS, mode="regression",
        categorical_features=[COLS.index(c) for c in CAT], categorical_names={COLS.index(c): [str(v) for v in codes[c]] for c in CAT},
        random_state=0)
    idx = {"élevé": int(y.idxmax()), "médian": int((y-y.median()).abs().idxmin()), "faible": int(y.idxmin())}
    rows = []
    for lab, i in idx.items():
        e = lime.explain_instance(Xn.values[i], pred, num_features=6, num_samples=1000)
        for feat, w in e.as_list():
            rows.append({"observation": lab, "campagne": int(d.iloc[i].campagne), "rendement_observe": round(float(y[i]),1),
                         "condition": feat, "poids": round(w,1)})
    pd.DataFrame(rows).to_csv("lime_mais.csv", index=False)
    out["lime_observations"] = {k: {"campagne": int(d.iloc[i].campagne), "rendement": round(float(y[i]),0)} for k,i in idx.items()}
    json.dump(out, open("explic_mais.json","w"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("done")


# Partie 4 : Contrôles d'explicabilité (xai_checks.py) [06_Interpretabilite_SHAP/xai_checks.py]
def partie_4_xai_checks():
    """Partie 4 : Contrôles d'explicabilité (xai_checks.py)."""
    import json, warnings, numpy as np, pandas as pd
    import shap
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.svm import SVR
    from lime.lime_tabular import LimeTabularExplainer
    warnings.filterwarnings("ignore")
    CLIM = ["pluie_mm","seche_max_jours","T2M_moy","RH2M_moy","ndvi_integre","ndvi_max"]
    CAT = ["province","saison"]; COLS = CLIM + CAT
    d = pd.read_csv("base_v2.csv")
    d = d[(d.culture=="mais") & d.motif_exclusion.isna()].dropna(subset=["rdt_retenu"]+CLIM).copy()
    d["saison"] = d["saison"].astype(str)
    X = d[COLS].reset_index(drop=True); y = d["rdt_retenu"].reset_index(drop=True)
    pre = ColumnTransformer([("num", StandardScaler(), CLIM), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    model = TransformedTargetRegressor(Pipeline([("pre", pre), ("m", SVR(C=1, gamma="scale"))]), transformer=StandardScaler())
    model.fit(X, y)
    f = lambda z: model.predict(pd.DataFrame(z, columns=COLS))
    res = {}
    # 1. Convergence KernelSHAP
    runs = {}
    for bg_n, ns in [(40,150),(40,300),(100,300),(100,600)]:
        bg = X.sample(bg_n, random_state=0)
        ex = shap.KernelExplainer(f, bg.values)
        sv = ex.shap_values(X.values, nsamples=ns, silent=True)
        runs[f"fond{bg_n}_ech{ns}"] = pd.DataFrame(sv, columns=COLS)
        addit = np.abs(sv.sum(1) + ex.expected_value - f(X.values)).mean()
        res[f"fond{bg_n}_ech{ns}"] = {"importance": pd.Series(np.abs(sv).mean(0), index=COLS).round(1).to_dict(),
                                       "ecart_additivite_kgha": round(float(addit),1)}
    ref = runs["fond100_ech600"]
    res["stabilite"] = {k: {"correlation_rang_vs_ref": round(float(pd.Series(np.abs(v).mean(0)).rank().corr(pd.Series(np.abs(ref.values).mean(0)).rank())),3),
                            "ecart_moyen_vs_ref_kgha": round(float(np.abs(np.abs(v.values).mean(0)-np.abs(ref.values).mean(0)).mean()),1)}
                        for k,v in runs.items()}
    # 2. Bootstrap des importances (sur les observations, 300 tirages)
    rng = np.random.default_rng(42); A = np.abs(ref.values)
    boot = np.array([A[rng.integers(0,len(A),len(A))].mean(0) for _ in range(300)])
    res["bootstrap_IC95"] = {c: [round(float(np.percentile(boot[:,k],2.5)),1), round(float(np.percentile(boot[:,k],97.5)),1)] for k,c in enumerate(COLS)}
    # 3. Stabilité de LIME sur 10 graines
    codes = {c: sorted(X[c].unique()) for c in CAT}
    Xn = X.copy()
    for c in CAT: Xn[c] = Xn[c].map({v:i for i,v in enumerate(codes[c])})
    def pred(z):
        df = pd.DataFrame(z, columns=COLS)
        for c in CAT: df[c] = [codes[c][int(round(v))] for v in df[c]]
        return model.predict(df)
    idx = {"élevé": int(y.idxmax()), "médian": int((y-y.median()).abs().idxmin()), "faible": int(y.idxmin())}
    lime_res = {}
    for lab, i in idx.items():
        conds = {}
        for seed in range(10):
            lime = LimeTabularExplainer(Xn.values, feature_names=COLS, mode="regression",
                categorical_features=[COLS.index(c) for c in CAT],
                categorical_names={COLS.index(c): [str(v) for v in codes[c]] for c in CAT}, random_state=seed)
            e = lime.explain_instance(Xn.values[i], pred, num_features=6, num_samples=1000)
            for feat, w in e.as_list():
                key = feat.split(" ")[0] if "=" not in feat else feat.split("=")[0]
                conds.setdefault(key, []).append(np.sign(w))
        lime_res[lab] = {k: {"apparitions_sur_10": len(v), "signe_majoritaire": int(np.sign(np.sum(v))), "concordance_signe": round(abs(np.mean(v)),2)} for k,v in sorted(conds.items(), key=lambda kv: -len(kv[1]))}
    res["lime_stabilite"] = lime_res
    # 4. Sans l'observation la plus faible (45 kg/ha)
    keep = y > 100
    imp_all = pd.Series(np.abs(ref.values).mean(0), index=COLS).sort_values(ascending=False)
    imp_wo = pd.Series(np.abs(ref.values[keep.values]).mean(0), index=COLS).sort_values(ascending=False)
    res["sans_obs_45kgha"] = {"ordre_avec": list(imp_all.index), "ordre_sans": list(imp_wo.index),
                              "importance_avec": imp_all.round(1).to_dict(), "importance_sans": imp_wo.round(1).to_dict()}
    json.dump(res, open("xai_checks.json","w"), ensure_ascii=False, indent=2)
    print("done")


# Partie 5 : Figures SHAP finales (fig_shap_final.py) [06_Interpretabilite_SHAP/fig_shap_final.py]
def partie_5_fig_shap_final():
    """Partie 5 : Figures SHAP finales (fig_shap_final.py)."""
    import os; os.makedirs("figures", exist_ok=True)
    import warnings, numpy as np, pandas as pd, matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt, shap
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.svm import SVR
    from matplotlib.patches import Patch
    warnings.filterwarnings("ignore")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    CLIM = ["pluie_mm","seche_max_jours","T2M_moy","RH2M_moy","ndvi_integre","ndvi_max"]; CAT=["province","saison"]; COLS=CLIM+CAT
    d = pd.read_csv("base_v2.csv"); d = d[(d.culture=="mais") & d.motif_exclusion.isna()].dropna(subset=["rdt_retenu"]+CLIM).copy()
    d["saison"]=d["saison"].astype(str); X=d[COLS].reset_index(drop=True); y=d["rdt_retenu"].reset_index(drop=True)
    pre = ColumnTransformer([("num", StandardScaler(), CLIM), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    model = TransformedTargetRegressor(Pipeline([("pre", pre), ("m", SVR(C=1, gamma="scale"))]), transformer=StandardScaler()).fit(X,y)
    bg = X.sample(100, random_state=0)
    ex = shap.KernelExplainer(lambda z: model.predict(pd.DataFrame(z, columns=COLS)), bg.values)
    S = pd.DataFrame(ex.shap_values(X.values, nsamples=300, silent=True), columns=COLS)
    S.to_csv("shap_global_mais_final.csv", index=False)
    imp = S.abs().mean().sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios":[1,1.3]})
    axes[0].barh(imp.index, imp.values, color="#2E75B6"); axes[0].set_xlabel("|SHAP| moyen (kg/ha)")
    axes[0].set_title("Importance globale (KernelSHAP)")
    sc = axes[1].scatter(X["ndvi_max"], S["ndvi_max"], c=X["pluie_mm"], cmap="Blues", s=12, edgecolor="none")
    axes[1].axhline(0, color="black", lw=0.6, ls=":"); axes[1].set_xlabel("NDVI max"); axes[1].set_ylabel("Contribution SHAP de NDVI max (kg/ha)")
    axes[1].set_title("Dépendance SHAP : NDVI max"); cb=fig.colorbar(sc, ax=axes[1]); cb.set_label("Pluie (mm)")
    plt.tight_layout(); plt.savefig("figures/fig_shap_global_mais.png", dpi=200); plt.close()
    print(imp.round(1).to_dict())


# Partie 6 : Fidélité des explications, maïs (shap_fid.py) [06_Interpretabilite_SHAP/shap_fid.py]
def partie_6_shap_fid():
    """Partie 6 : Fidélité des explications, maïs (shap_fid.py)."""
    if CULT != "mais":
        print("Partie 6 ignorée : elle s'exécute pour la culture mais (culture demandée : " + CULT + ")")
        return
    import sys, json, os, warnings, itertools
    BASE=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","05_Modelisation")  # pipeline_v3.py, base_v2.csv, resultats_v3_mais/
    os.chdir(BASE); sys.path.insert(0,BASE)
    warnings.filterwarnings("ignore")
    import numpy as np, pandas as pd, shap
    from scipy.stats import spearmanr
    from sklearn.model_selection import GridSearchCV, GroupKFold
    S=json.load(open(f"resultats_v3_{CULT}/synthese_{CULT}.json",encoding="utf-8")); ch=S["modele_retenu"]
    est,grid=pm.CANDIDATS[ch]; d=pm.d; CLIM=pm.CLIM; CAMPS=pm.CAMPS
    PROV=sorted(d.province.unique()); SAIS=sorted(d.saison.unique()); COLS=CLIM+["province","saison"]
    def codes(df):
        X=df[CLIM].copy().astype(float)
        X["province"]=df.province.map({p:i for i,p in enumerate(PROV)}).astype(float)
        X["saison"]=df.saison.map({s:i for i,s in enumerate(SAIS)}).astype(float)
        return X[COLS]
    def decode(Z):
        Z=pd.DataFrame(Z,columns=COLS).copy()
        Z["province"]=[PROV[int(round(v))%len(PROV)] for v in Z["province"]]
        Z["saison"]=[SAIS[int(round(v))%len(SAIS)] for v in Z["saison"]]
        return Z
    y=pm.replaced_y(CAMPS); kept=pm.select_clim(d.index,CLIM); pm.CAT_ACTIVE=pm.CAT
    gs=GridSearchCV(pm.build_model(est,kept),param_grid={f"regressor__m__{k}":v for k,v in grid.items()},cv=GroupKFold(n_splits=4),scoring="neg_root_mean_squared_error")
    gs.fit(d[kept+pm.CAT],y,groups=d.campagne); model=gs.best_estimator_
    def f_shap(Z): return model.predict(decode(Z)[kept+pm.CAT])
    Xc=codes(d)[COLS].copy()
    res={"modele":ch,"variantes":[]}; runs={}
    for seed,nb in [(0,100),(1,100),(2,100),(0,200)]:
        bg=Xc.sample(nb,random_state=seed)
        ex=shap.KernelExplainer(f_shap,bg.values)
        sv=np.array(ex.shap_values(Xc.values,nsamples=300,silent=True))
        pred=f_shap(Xc.values)
        add=np.abs(ex.expected_value+sv.sum(1)-pred).max()
        imp=pd.Series(np.abs(sv).mean(0),index=COLS)
        runs[(seed,nb)]=imp
        res["variantes"].append({"graine":seed,"taille_fond":nb,"ecart_additivite_max":float(add),
            "moyenne_abs_shap":{k:round(float(v),1) for k,v in imp.sort_values(ascending=False).items()}})
        print(seed,nb,"add",add,flush=True)
    ref=runs[(0,100)]
    rk=lambda s: s.rank(ascending=False)
    res["spearman_rangs_vs_reference"]={f"graine{s}_fond{n}":round(float(spearmanr(ref,v).correlation),3) for (s,n),v in runs.items() if (s,n)!=(0,100)}
    top3=lambda s:set(s.sort_values(ascending=False).index[:3])
    res["top3_identique"]={f"graine{s}_fond{n}":(top3(v)==top3(ref)) for (s,n),v in runs.items()}
    res["top3_reference"]=sorted(top3(ref))
    json.dump(res,open(os.path.join(BASE,"shap_fidelite.json"),"w"),ensure_ascii=False,indent=1,default=str)
    print(json.dumps({k:v for k,v in res.items() if k!="variantes"},ensure_ascii=False,indent=1,default=str))


# Partie 7 : SHAP du haricot, modèle PLS (etape3_haricot.py) [06_Interpretabilite_SHAP/etape3_haricot.py]
def partie_7_etape3_haricot():
    """Partie 7 : SHAP du haricot, modèle PLS (etape3_haricot.py)."""
    if CULT != "haricot":
        print("Partie 7 ignorée : elle s'exécute pour la culture haricot (culture demandée : " + CULT + ")")
        return
    # ETAPE 3 — SHAP haricot (modèle retenu : PLS), même démarche que le SVR du maïs
    import sys, numpy as np, pandas as pd, shap

    ALL = list(P.CAMPS)
    est, grid = P.CANDIDATS["PLS"]
    pgrid = {f"regressor__m__{k}": v for k, v in grid.items()}

    def fit_final(train_camps):
        y = P.replaced_y(train_camps)
        tr = P.d[P.d[P.G].isin(train_camps)]
        kept = P.select_clim(tr.index, P.CLIM)
        P.CAT_ACTIVE = P.CAT
        gs = P.GridSearchCV(P.build_model(est, kept), param_grid=pgrid,
                            cv=P.GroupKFold(n_splits=min(4, len(train_camps))),
                            scoring="neg_root_mean_squared_error")
        gs.fit(tr[kept + P.CAT], y.loc[tr.index], groups=tr[P.G])
        return gs.best_estimator_, kept, gs.best_params_

    cats = {c: np.asarray(P.d[c].astype("category").cat.categories) for c in P.CAT}
    codes = {c: {v: i for i, v in enumerate(cats[c])} for c in P.CAT}

    def encode(df, fc):
        X = df[fc].copy()
        for c in P.CAT:
            X[c] = df[c].map(codes[c]).astype(float)
        return X.values.astype(float)

    def make_f(model, fc):
        def g(Z):
            df = pd.DataFrame(Z, columns=fc)
            for c in P.CAT:
                k = np.clip(np.round(df[c].values).astype(int), 0, len(cats[c]) - 1)
                df[c] = cats[c][k]
            return model.predict(df)
        return g

    # 1. Modèle final sur les 9 campagnes
    model, kept, params = fit_final(ALL)
    fc = kept + P.CAT
    print("variables :", kept, "| paramètres :", params)

    X = encode(P.d, fc)
    rng = np.random.default_rng(0)
    bg = X[rng.choice(len(X), 100, replace=False)]
    expl = shap.KernelExplainer(make_f(model, fc), bg)
    sv = expl.shap_values(X, silent=True)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=fc).sort_values(ascending=False)
    print("\nImportance moyenne |SHAP| (kg/ha) :")
    print(imp.round(1).to_string())
    ecart = np.abs(sv.sum(axis=1) + expl.expected_value - make_f(model, fc)(X)).max()
    print("écart max d'additivité :", float(ecart))

    # 2. Explications hors échantillon : chaque campagne expliquée par un PLS entraîné sur les 8 autres
    rows = []
    for c in ALL:
        train = [x for x in ALL if x != c]
        m_c, kc, _ = fit_final(train)
        fcc = kc + P.CAT
        tr = P.d[P.d[P.G].isin(train)]; te = P.d[P.d[P.G] == c]
        rng_c = np.random.default_rng(0)
        Xtr = encode(tr, fcc); Xte = encode(te, fcc)
        bg_c = Xtr[rng_c.choice(len(Xtr), 100, replace=False)]
        s = shap.KernelExplainer(make_f(m_c, fcc), bg_c).shap_values(Xte, silent=True)
        top = pd.Series(np.abs(s).mean(axis=0), index=fcc).sort_values(ascending=False).index.tolist()
        rows.append({"campagne": c, "n": len(te), "1": top[0], "2": top[1], "3": top[2]})
        print("campagne", c, "| top3 :", top[:3], flush=True)

    top = pd.DataFrame(rows)
    print("\n", top.to_string(index=False))
    t3 = top[["1", "2", "3"]]
    print("province dans le top 3 :", int((t3 == "province").any(axis=1).sum()), "campagnes sur", len(top))
    print("saison dans le top 3 :", int((t3 == "saison").any(axis=1).sum()), "campagnes sur", len(top))
    print("province en tête :", int((top["1"] == "province").sum()))


# Partie 8 : Explications SHAP et LIME du haricot (explic_haricot.py) [06_Interpretabilite_SHAP/explic_haricot.py]
def partie_8_explic_haricot():
    """Partie 8 : Explications SHAP et LIME du haricot (explic_haricot.py)."""
    if CULT != "haricot":
        print("Partie 8 ignorée : elle s'exécute pour la culture haricot (culture demandée : " + CULT + ")")
        return
    # ETAPE 3b — explicabilité du haricot, mêmes volets que le maïs (modèle retenu : PLS à une composante)
    import sys, json, os, numpy as np, pandas as pd, shap, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    from sklearn.inspection import permutation_importance, PartialDependenceDisplay
    from lime.lime_tabular import LimeTabularExplainer
    os.makedirs("figures_haricot", exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    ALL = list(P.CAMPS)
    est, grid = P.CANDIDATS["PLS"]
    pgrid = {f"regressor__m__{k}": v for k, v in grid.items()}

    def fit(train_camps, cat_cols):
        """PLS ajusté sur train_camps ; cat_cols = [] pour la version agrégée (climat seul)."""
        y = P.replaced_y(train_camps)
        tr = P.d[P.d[P.G].isin(train_camps)]
        kept = P.select_clim(tr.index, P.CLIM)
        P.CAT_ACTIVE = cat_cols
        gs = P.GridSearchCV(P.build_model(est, kept), param_grid=pgrid,
                            cv=P.GroupKFold(n_splits=min(4, len(train_camps))),
                            scoring="neg_root_mean_squared_error")
        gs.fit(tr[kept + cat_cols], y.loc[tr.index], groups=tr[P.G])
        return gs.best_estimator_, kept

    cats = {c: np.asarray(P.d[c].astype("category").cat.categories) for c in P.CAT}
    codes = {c: {v: i for i, v in enumerate(cats[c])} for c in P.CAT}

    def encode(df, fc):
        X = df[fc].copy()
        for c in P.CAT:
            if c in fc:
                X[c] = df[c].map(codes[c]).astype(float)
        return X.values.astype(float)

    def make_f(model, fc):
        def g(Z):
            df = pd.DataFrame(Z, columns=fc)
            for c in P.CAT:
                if c in fc:
                    k = np.clip(np.round(df[c].values).astype(int), 0, len(cats[c]) - 1)
                    df[c] = cats[c][k]
            return model.predict(df)
        return g

    # ---- 1. Modèle final (9 campagnes) ----
    model, kept = fit(ALL, P.CAT)
    fc = kept + P.CAT
    y_all = P.replaced_y(ALL).values
    Xdf = P.d[fc].copy()
    print("variables :", kept)

    # ---- 2. Importance par permutation (hausse de RMSE) ----
    pi = permutation_importance(model, Xdf, y_all, scoring="neg_root_mean_squared_error", n_repeats=10, random_state=0)
    perm = pd.Series(pi.importances_mean, index=fc).sort_values(ascending=False)
    print("\n[1] Permutation : hausse de RMSE (kg/ha)"); print(perm.round(2).to_string())

    # ---- 3. SHAP global (KernelSHAP, fond de 100 observations, graine 0) ----
    X = encode(P.d, fc)
    bg = X[np.random.default_rng(0).choice(len(X), 100, replace=False)]
    expl = shap.KernelExplainer(make_f(model, fc), bg)
    sv = expl.shap_values(X, nsamples=300, silent=True)
    imp = pd.Series(np.abs(sv).mean(0), index=fc).sort_values(ascending=False)
    add = float(np.abs(expl.expected_value + sv.sum(1) - make_f(model, fc)(X)).max())
    print("\n[2] SHAP global |SHAP| moyen (kg/ha)"); print(imp.round(1).to_string())
    print("écart max d'additivité :", add)

    # ---- 4. Fidélité : fond (graines 0, 1, 2 à 100 ; graine 0 à 200) ----
    var = {}
    for seed, nb in [(0, 100), (1, 100), (2, 100), (0, 200)]:
        b = X[np.random.default_rng(seed).choice(len(X), nb, replace=False)]
        e = shap.KernelExplainer(make_f(model, fc), b)
        s = e.shap_values(X, nsamples=300, silent=True)
        var[(seed, nb)] = (pd.Series(np.abs(s).mean(0), index=fc),
                           float(np.abs(e.expected_value + s.sum(1) - make_f(model, fc)(X)).max()))
    ref = var[(0, 100)][0]
    top3 = lambda s: set(s.sort_values(ascending=False).index[:3])
    print("\n[3] Fidélité (fond)")
    for k, (v, a) in var.items():
        print(k, "Spearman vs réf =", round(float(spearmanr(ref.values, v.values).correlation), 3),
              "| top3 identique =", top3(v) == top3(ref), "| additivité =", a)

    # ---- 5. PDP et ICE (ndvi_max, pluie_mm) ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    PartialDependenceDisplay.from_estimator(model, Xdf, features=["ndvi_max", "pluie_mm"], kind="both",
        subsample=60, random_state=0, ax=axes, ice_lines_kw={"color": "#8C8C8C", "alpha": 0.25, "lw": 0.6},
        pd_line_kw={"color": "#C00000", "lw": 2})
    for a in axes: a.set_ylabel("Rendement prédit (kg/ha)")
    axes[0].set_title("NDVI max"); axes[1].set_title("Pluviométrie (mm)")
    plt.tight_layout(); plt.savefig("figures_haricot/fig_pdp_ice_haricot.png", dpi=200); plt.close()
    print("\n[4] PDP/ICE : figure enregistrée")

    # ---- 6. SHAP hors échantillon (validation par campagne, PLS réajusté sans la campagne) ----
    parts, rows = [], []
    for c in ALL:
        m_c, kc = fit([x for x in ALL if x != c], P.CAT)
        fcc = kc + P.CAT
        tr = P.d[P.d[P.G] != c]; te = P.d[P.d[P.G] == c]
        Xtr = encode(tr, fcc); Xte = encode(te, fcc)
        bgc = Xtr[np.random.default_rng(0).choice(len(Xtr), 100, replace=False)]
        s = shap.KernelExplainer(make_f(m_c, fcc), bgc).shap_values(Xte, nsamples=300, silent=True)
        S_c = pd.DataFrame(s, columns=fcc, index=te.index); S_c["campagne"] = c
        parts.append(S_c)
        ic_ = S_c[fcc].abs().mean().sort_values(ascending=False)
        rows.append({"campagne": int(c), "n": len(te), **{k: round(float(ic_[k]), 1) for k in fcc}, "top3": " > ".join(ic_.index[:3])})
        print("campagne", c, "| top3 :", rows[-1]["top3"], flush=True)
    S = pd.concat(parts).sort_index()
    T = pd.DataFrame(rows)
    A = S[fc].abs().values
    rng = np.random.default_rng(42); camps = T.campagne.values; boot = []
    for _ in range(1000):
        cs = rng.choice(camps, len(camps), replace=True)
        idx = np.concatenate([np.where(S.campagne.values == k)[0] for k in cs])
        boot.append(A[idx].mean(0))
    boot = np.array(boot)
    glob = {k: {"moy": round(float(A[:, j].mean()), 1), "ic": [round(float(np.percentile(boot[:, j], 2.5)), 1), round(float(np.percentile(boot[:, j], 97.5)), 1)]} for j, k in enumerate(fc)}
    t3 = T["top3"].str.split(" > ")
    print("\n[5] Hors échantillon : moyenne |SHAP| et IC bootstrap")
    for k in fc: print(k, glob[k])
    print("première place :", T["top3"].str.split(" > ").str[0].value_counts().to_dict())
    print("province dans top3 :", int(t3.apply(lambda r: "province" in r).sum()), "| saison dans top3 :", int(t3.apply(lambda r: "saison" in r).sum()), "sur", len(T))
    print(T.to_string(index=False))

    # ---- 7. Stabilité par strate (modèle stratifié vs agrégé, H3 descriptif) ----
    m_s, kept_s = fit(ALL, P.CAT)
    m_a, kept_a = fit(ALL, [])
    Xs = encode(P.d, kept_s + P.CAT); Sh_s = shap.KernelExplainer(make_f(m_s, kept_s + P.CAT), Xs[np.random.default_rng(0).choice(len(Xs), 100, replace=False)]).shap_values(Xs, nsamples=300, silent=True)
    Xa = encode(P.d, kept_a); Sh_a = shap.KernelExplainer(make_f(m_a, kept_a), Xa[np.random.default_rng(0).choice(len(Xa), 100, replace=False)]).shap_values(Xa, nsamples=300, silent=True)
    clim_s = [kept_s.index(v) for v in P.CLIM if v in kept_s]
    Sdf = pd.DataFrame(np.abs(Sh_s), columns=kept_s + P.CAT)[P.CLIM]
    agg_top3 = list(pd.Series(np.abs(Sh_a).mean(0), index=kept_a).sort_values(ascending=False).index[:3])
    diff = []
    for (sais, prov), g in P.d.groupby(["saison", "province"]):
        t = list(Sdf.loc[g.index].mean().sort_values(ascending=False).index[:3])
        diff.append({"saison": sais, "province": prov, "n": len(g), "top3": " > ".join(t), "differe": t != agg_top3})
    D = pd.DataFrame(diff)
    print("\n[6] Strates : top3 agrégé =", agg_top3, "| strates =", len(D), "| différentes =", int(D.differe.sum()))

    # ---- 8. Sensibilité : sans l'observation au rendement le plus faible ----
    keep = y_all > y_all.min()
    imp_wo = pd.Series(np.abs(sv[keep]).mean(0), index=fc).sort_values(ascending=False)
    print("\n[7] Sans observation la plus faible (", round(float(y_all.min()), 1), "kg/ha ) :", list(imp_wo.index))
    print("ordre avec :", list(imp.index))

    # ---- 9. LIME exploratoire : 3 observations, 10 graines ----
    idx = {"élevé": int(np.argmax(y_all)), "médian": int(np.argmin(np.abs(y_all - np.median(y_all)))), "faible": int(np.argmin(y_all))}
    lime_res = {}
    for lab, i in idx.items():
        conds = {}
        for seed in range(10):
            lime = LimeTabularExplainer(X, feature_names=fc, mode="regression",
                categorical_features=[fc.index(c) for c in P.CAT],
                categorical_names={fc.index(c): [str(v) for v in cats[c]] for c in P.CAT}, random_state=seed)
            e = lime.explain_instance(X[i], make_f(model, fc), num_features=6, num_samples=1000)
            for feat, w in e.as_list():
                key = feat.split(" ")[0] if "=" not in feat else feat.split("=")[0]
                conds.setdefault(key, []).append(np.sign(w))
        lime_res[lab] = {"campagne": int(P.d.iloc[i][P.G]), "rendement": round(float(y_all[i]), 0),
                         **{k: {"apparitions_sur_10": len(v), "signe_majoritaire": int(np.sign(np.sum(v)))} for k, v in sorted(conds.items(), key=lambda kv: -len(kv[1]))}}
    print("\n[8] LIME"); print(json.dumps(lime_res, ensure_ascii=False, indent=1))
    print("\nFIN")


# Exécution des parties, dans l'ordre
PARTIES = [
    partie_1_shap_loco,
    partie_2_shap_h3,
    partie_3_explic_mais,
    partie_4_xai_checks,
    partie_5_fig_shap_final,
    partie_6_shap_fid,
    partie_7_etape3_haricot,
    partie_8_explic_haricot,
]

if __name__ == "__main__":
    for partie in PARTIES:
        partie()
