"""Étape 05 : modélisation (pipeline v3, sensibilité, permutation, hybrides).
Usage : python 05_modelisation.py mais   |   python 05_modelisation.py haricot
La bibliothèque pipeline_v3 est incluse en tête de fichier. Les parties 4 et 6 sont liées à une culture précise."""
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
# Partie 1 : exécution principale du pipeline v3 (validation LOCO, imbriquée) [05_Modelisation/pipeline_v3.py]
def partie_1_execution_pipeline_v3():
    """Partie 1 : exécution principale du pipeline v3 (validation LOCO, imbriquée)."""

    t0 = time.time()
    summary = {"culture": CULT, "seuil_implausible": THR, "n": int(len(d)), "campagnes": [int(c) for c in CAMPS],
               "provinces": sorted(d.province.unique().tolist())}
    # 1. Validation par campagne laissée de côté : principal, climat seul, agrégé
    variantes = {"complet": dict(clim=CLIM, cat=True), "climat": dict(clim=CLIM_SEUL, cat=True), "agrege": dict(clim=CLIM, cat=False)}
    res = {}
    for v, cfg in variantes.items():
        rows, preds = [], {}
        names = ["Référence"] + list(CANDIDATS) if v == "complet" else list(CANDIDATS)
        if v != "complet":
            names = list(CANDIDATS)
        for name in (["Référence"] + list(CANDIDATS)):
            if v != "complet" and name == "Référence":
                pass
            p, yy, info = loco(name, **cfg)
            if name == "Référence" and v != "complet":
                pass
            m = metriques(yy, p)
            errs = {c: (yy[d[G] == c] - p[d[G] == c]).values for c in CAMPS}
            ic = ic_rmse(errs)
            rows.append({"modele": name, **m, "IC_bas": ic[0], "IC_haut": ic[1]})
            preds[name] = p; preds["y"] = yy
            print(v, name, round(m["RMSE"], 1), f"{time.time()-t0:.0f}s", flush=True)
        df_res = pd.DataFrame(rows).sort_values(["RMSE", "MAE"]).reset_index(drop=True)
        df_res.to_csv(f"{OUT}/resultats_{v}.csv", index=False)
        pd.DataFrame({k: v2 for k, v2 in preds.items()}).assign(campagne=d[G].values, province=d.province.values, saison=d.saison.values).to_csv(f"{OUT}/predictions_{v}.csv", index=False)
        res[v] = df_res
    # 2. Sélection initiale (règle) et validation imbriquée
    prin = res["complet"]; ref_rmse = float(prin.loc[prin.modele == "Référence", "RMSE"].iloc[0])
    chosen = prin[prin.modele != "Référence"].iloc[0]["modele"]
    summary["modele_retenu"] = chosen; summary["rmse_retenu"] = float(prin[prin.modele == chosen].RMSE.iloc[0]); summary["rmse_reference"] = ref_rmse
    summary["features_pli_complet"] = {}
    nest_rows = []; pred_nest = pd.Series(index=d.index, dtype=float)
    for c in CAMPS:
        tr_c = [x for x in CAMPS if x != c]
        ch = nested_choice(tr_c)
        p, yy, info = fit_predict(ch, tr_c, [c]) if ch != "Référence" else fit_predict("Référence", tr_c, [c])
        pred_nest.loc[d.index[d[G] == c]] = p
        nest_rows.append({"campagne_test": int(c), "modele_choisi": ch,
                          "RMSE_test": float(np.sqrt(np.mean((yy - p) ** 2))), "MAE_test": float(np.mean(np.abs(yy - p))),
                          "biais_test": float(np.mean(yy - p)), "variables_retenues": (info or {}).get("kept", CLIM)})
        print("imbriquee", c, ch, f"{time.time()-t0:.0f}s", flush=True)
    nst = pd.DataFrame(nest_rows); nst.to_csv(f"{OUT}/nested_{CULT}.csv", index=False)
    y_all = d[Y].astype(float)
    # cible de référence : rendement de chaque fold (cohérent avec la validation)
    yy_all = pd.Series(index=d.index, dtype=float)
    for c in CAMPS:
        yy_all.loc[d.index[d[G] == c]] = replaced_y([x for x in CAMPS if x != c]).loc[d.index[d[G] == c]]
    e = yy_all - pred_nest
    errs = {c: e[d[G] == c].values for c in CAMPS}
    summary["nested"] = {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))), "biais": float(np.mean(e)),
                         "IC": ic_rmse(errs), "choix": nst.modele_choisi.value_counts().to_dict()}
    summary["temps_s"] = time.time() - t0
    json.dump(summary, open(f"{OUT}/synthese_{CULT}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    print("FIN", json.dumps(summary["nested"], ensure_ascii=False), flush=True)


# Partie 2 : Sensibilité : exclusion des rendements implausibles (exclusion_run.py) [05_Modelisation/exclusion_run.py]
def partie_2_exclusion():
    """Partie 2 : Sensibilité : exclusion des rendements implausibles (exclusion_run.py)."""
    import sys, json, time
    import pandas as pd, numpy as np

    t0 = time.time()
    d0 = P.d
    keep = ~P.IMP
    P.d = d0.loc[keep].reset_index(drop=True)
    P.IMP = pd.Series(False, index=P.d.index)
    P.CAMPS = sorted(P.d[P.G].unique())
    print("culture", CULT, "| lignes conservées", len(P.d), "| exclues", int((~keep).sum()), flush=True)

    rows, preds = [], {}
    for name in ["Référence"] + list(P.CANDIDATS):
        p, yy, _ = P.loco(name, clim=P.CLIM, cat=True)
        m = P.metriques(yy, p)
        rows.append({"modele": name, **m})
        preds[name] = np.asarray(p, dtype=float)
        print(name, round(m["RMSE"], 1), f"{time.time()-t0:.0f}s", flush=True)

    pd.DataFrame(rows).to_csv(f"resultats_excl_{CULT}.csv", index=False)
    pd.DataFrame(preds).assign(campagne=P.d[P.G].values, province=P.d.province.values,
                               saison=P.d.saison.values, rdt_source=P.d[P.Y].values
                               ).to_csv(f"predictions_excl_{CULT}.csv", index=False)
    print("FIN", round(time.time() - t0), "s", flush=True)


# Partie 3 : Tests de permutation par changement de signe (perm.py) [05_Modelisation/perm.py]
def partie_3_permutation():
    """Partie 3 : Tests de permutation par changement de signe (perm.py)."""
    import itertools, numpy as np, pandas as pd
    B="."
    def load(p): return pd.read_csv(p)
    def camp_mse(p,col):
        e=(p.y-p[col])**2; return e.groupby(p.campagne).sum()
    def signflip(d):
        # d: per-campaign differences in MSE (candidate - comparison); negative = candidate better
        n=len(d); obs=d.sum(); cnt_le=0; cnt_ge=0; tot=0
        for s in itertools.product([-1,1],repeat=n):
            m=np.sum(np.array(s)*d); tot+=1
            cnt_le+= m<=obs+1e-12; cnt_ge+= abs(m)>=abs(obs)-1e-12
        return float(cnt_le/tot), float(cnt_ge/tot)
    def rmse_gain(p,a,b):
        ra=np.sqrt(camp_mse(p,a).mean()); rb=np.sqrt(camp_mse(p,b).mean()); return 100*(ra-rb)/rb
    rows=[]
    def test(label,p_a,col_a,p_b,col_b):
        da=camp_mse(p_a,col_a); db=camp_mse(p_b,col_b)
        d=(da-db).values; one,two=signflip(d)
        rows.append(dict(comparaison=label, gain_RMSE_pct=round(100*(np.sqrt(da.sum()/len(p_a))-np.sqrt(db.sum()/len(p_b)))/np.sqrt(db.sum()/len(p_b)),2),
                         campagnes_meilleures=int((d<0).sum()), p_perm_unilat=round(one,3), p_perm_bilat=round(two,3)))
    m="resultats_v3_mais/"; h="resultats_v3_haricot/"  # produits par pipeline_v3.py
    pmc=load(m+"predictions_complet.csv"); pmk=load(m+"predictions_climat.csv"); pma=load(m+"predictions_agrege.csv")
    phc=load(h+"predictions_complet.csv"); phk=load(h+"predictions_climat.csv"); pha=load(h+"predictions_agrege.csv")
    test("Maïs : SVR vs référence",pmc,"SVR",pmc,"Référence")
    test("Maïs H1 : SVR vs ElasticNet climatique",pmc,"SVR",pmk,"ElasticNet")
    test("Maïs H2 : SVR stratifié vs SVR agrégé",pmc,"SVR",pma,"SVR")
    test("Maïs H2 : SVR stratifié vs AdaBoost agrégé",pmc,"SVR",pma,"AdaBoost")
    phc=phc.assign(H=phc[["PLS","Lasso"]].mean(axis=1))
    test("Haricot : PLS vs référence",phc,"PLS",phc,"Référence")
    test("Haricot H1 : PLS vs Lasso climatique",phc,"PLS",phk,"Lasso")
    test("Haricot H2 : PLS stratifié vs PLS agrégé",phc,"PLS",pha,"PLS")
    test("Haricot : hybride vs référence",phc,"H",phc,"Référence")
    out=pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv("permutation_resultats.csv",index=False)
    pmc=pmc.assign(H=pmc[["SVR","RandomForest"]].mean(axis=1))
    test("Maïs : hybride vs référence",pmc,"H",pmc,"Référence")
    test("Maïs : hybride vs SVR",pmc,"H",pmc,"SVR")
    out=pd.DataFrame(rows); out.to_csv("permutation_resultats.csv",index=False); print(out.tail(2).to_string(index=False))


# Partie 4 : Validation imbriquée de l'hybride, périmètre sans doublons suspects (nested_hyb_dup.py) [05_Modelisation/nested_hyb_dup.py]
def partie_4_hybride_dup():
    """Partie 4 : Validation imbriquée de l'hybride, périmètre sans doublons suspects (nested_hyb_dup.py)."""
    if CULT != "haricot":
        print("Partie 4 ignorée : elle s'exécute pour la culture haricot (culture demandée : " + CULT + ")")
        return
    import sys, json, time, os
    BASE=os.path.dirname(os.path.abspath(__file__))  # dossier 05_Modelisation (pipeline_v3.py et base_v2.csv doivent s'y trouver)
    OUT=os.path.join(BASE,"dup"); os.makedirs(OUT, exist_ok=True)
    os.chdir(BASE); sys.path.insert(0,BASE)
    import numpy as np, pandas as pd
    dup=pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","04_Fusion_Donnees","base_v2_perimetre_doublons.csv"))
    dup=dup[(dup.culture=="haricot")&(dup.motif_exclusion=="doublon_suspect")]
    keys=set(zip(dup.campagne,dup.province,dup.saison))
    mask=[(c,p,s) in keys for c,p,s in zip(pm.d.campagne,pm.d.province,pm.d.saison)]
    print("cells matched",sum(mask),"of",len(keys),flush=True)
    sub=pm.d[[not m for m in mask]].copy().reset_index(drop=True)
    pm.d=sub; pm.IMP=sub[pm.Y]>pm.THR
    G=pm.G; d=sub
    CAMPS=sorted(sub[G].unique())
    print("n",len(sub),"campagnes",CAMPS,flush=True)
    t0=time.time(); rows=[]; ch_rows=[]
    for c in CAMPS:
        tr=[x for x in CAMPS if x!=c]
        scores={}
        for name in ["Référence"]+list(CANDIDATS):
            pa,ya=[],[]
            for k in tr:
                p,yy,_=fit_predict(name,[x for x in tr if x!=k],[k]); pa+=list(p); ya+=list(yy)
            e=np.array(ya)-np.array(pa); scores[name]=(float(np.sqrt(np.mean(e**2))),float(np.mean(np.abs(e))))
        cand={k:v for k,v in scores.items() if k!="Référence"}
        ranked=sorted(cand,key=lambda k:(cand[k][0],cand[k][1]))
        single=ranked[0] if cand[ranked[0]][0]<scores["Référence"][0] else "Référence"
        top2=ranked[:2]
        ps=[];yt=None
        for name in top2:
            p,yy,_=fit_predict(name,tr,[c]); ps.append(p); yt=yy
        hyb=np.mean(ps,axis=0)
        ref_p,_,_=fit_predict("Référence",tr,[c])
        sg,_,_=fit_predict(single,tr,[c]) if single!="Référence" else (ref_p,None,None)
        idx=d.index[d[G]==c]
        for i,(a,b,r,s) in enumerate(zip(yt,hyb,ref_p,sg)):
            rows.append({"campagne":int(c),"y":a,"hybride":b,"reference":r,"simple":s,"province":d.loc[idx[i],"province"],"saison":d.loc[idx[i],"saison"]})
        ch_rows.append({"campagne":int(c),"composantes":"+".join(top2),"simple":single})
        print(c,top2,single,f"{time.time()-t0:.0f}s",flush=True)
    P=pd.DataFrame(rows); P.to_csv(f"{OUT}/pred_nested_hyb_dup_haricot.csv",index=False)
    pd.DataFrame(ch_rows).to_csv(f"{OUT}/choix_nested_hyb_dup_haricot.csv",index=False)
    r=lambda col: float(np.sqrt(np.mean((P.y-P[col])**2)))
    m=lambda col: float(np.mean(np.abs(P.y-P[col])))
    res={"n":len(sub),"RMSE_hybride_imbriquee":r("hybride"),"MAE_hybride":m("hybride"),
         "RMSE_simple_imbriquee":r("simple"),"RMSE_reference":r("reference"),"choix_composantes":pd.DataFrame(ch_rows).composantes.value_counts().to_dict()}
    json.dump(res,open(f"{OUT}/synthese_nested_hyb_dup_haricot.json","w"),ensure_ascii=False,indent=1,default=str)
    print("FIN",json.dumps(res,ensure_ascii=False,default=str),flush=True)


# Partie 5 : Statistiques de l'hybride, périmètre sans doublons suspects (nested_hyb_stats_dup.py) [05_Modelisation/nested_hyb_stats_dup.py]
def partie_5_hybride_stats_dup():
    """Partie 5 : Statistiques de l'hybride, périmètre sans doublons suspects (nested_hyb_stats_dup.py)."""
    import itertools, numpy as np, pandas as pd
    def ic(errs, n=1000, seed=0):
        rng=np.random.default_rng(seed); camps=sorted(errs); v=[]
        for _ in range(n):
            t=rng.choice(camps,size=len(camps),replace=True)
            v.append(np.sqrt(np.mean(np.concatenate([errs[c] for c in t])**2)))
        return [round(float(x),1) for x in np.percentile(v,[2.5,97.5])]
    def perm(a,b):
        d=(a-b).values; obs=d.sum(); n=0; tot=0
        for s in itertools.product([-1,1],repeat=len(d)):
            tot+=1; n+= np.sum(np.array(s)*d) <= obs+1e-9
        return round(n/tot,3)
    for cult in ["haricot"]:
        P=pd.read_csv(f"dup/pred_nested_hyb_dup_haricot.csv")
        out={}
        for col in ["hybride","simple","reference"]:
            e=P.y-P[col]; errs={c:e[P.campagne==c].values for c in P.campagne.unique()}
            out[col]=dict(RMSE=round(float(np.sqrt((e**2).mean())),1),MAE=round(float(e.abs().mean()),1),biais=round(float(e.mean()),0),IC=ic(errs))
        se=lambda col: ((P.y-P[col])**2).groupby(P.campagne).sum()
        out["p_perm_hyb_vs_ref"]=perm(se("hybride"),se("reference"))
        out["p_perm_hyb_vs_simple"]=perm(se("hybride"),se("simple"))
        out["campagnes_hyb_meilleures_que_ref"]=int((se("hybride")<se("reference")).sum())
        print(cult, out)


# Partie 6 : Hybrides SVR–Random forest (maïs) et PLS–Lasso (haricot) (etape3_hybride.py) [05_Modelisation/etape3_hybride.py]
def partie_6_etape3_hybride():
    """Partie 6 : Hybrides SVR–Random forest (maïs) et PLS–Lasso (haricot) (etape3_hybride.py)."""
    # ETAPE 3 — hybrides : prédictions hors campagne des deux composantes, moyenne à parts égales
    import sys, numpy as np, pandas as pd
    COMP = {"mais": ("SVR", "RandomForest"), "haricot": ("PLS", "Lasso")}[CULT]
    p1, y1, _ = P.loco(COMP[0], clim=P.CLIM, cat=True)
    p2, y2, _ = P.loco(COMP[1], clim=P.CLIM, cat=True)
    h = (p1 + p2) / 2
    def ic(p):
        e = {c: (y1[P.d[P.G] == c] - p[P.d[P.G] == c]).values for c in P.CAMPS}
        return [round(x, 1) for x in P.ic_rmse(e)]
    for nom, p in [(COMP[0], p1), (COMP[1], p2), ("Hybride " + " + ".join(COMP), h)]:
        print(nom, {k: round(v, 2) for k, v in P.metriques(y1, p).items()}, "IC", ic(p))


# Exécution des parties, dans l'ordre
PARTIES = [
    partie_1_execution_pipeline_v3,
    partie_2_exclusion,
    partie_3_permutation,
    partie_4_hybride_dup,
    partie_5_hybride_stats_dup,
    partie_6_etape3_hybride,
]

if __name__ == "__main__":
    for partie in PARTIES:
        partie()
