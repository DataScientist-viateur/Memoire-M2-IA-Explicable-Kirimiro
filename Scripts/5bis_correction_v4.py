"""Étape 05 (correction v4) : évaluation sur rendements observés, quatre modèles par culture.
Usage : python 05bis_correction_v4.py mais   |   python 05bis_correction_v4.py haricot
Fichier séparé de 05_modelisation.py car la bibliothèque v4 redéfinit des noms de la v3."""
import sys, os
CULT = sys.argv[1]  # culture : mais ou haricot
os.environ["CULT"] = CULT  # lu par la bibliothèque v4

# Bibliothèque v4 (pipeline_v4_lib.py)
"""Pipeline v4 : v3 + correction de la fuite d'évaluation et quatre modèles par culture.
- Entraînement : rendements implausibles remplacés par la médiane des rendements plausibles
  des campagnes d'entraînement uniquement (calcul dans chaque pli).
- Évaluation : rendements OBSERVÉS (rdt_source) des lignes plausibles de la campagne testée.
  Le seuil est fixé a priori ; les lignes implausibles sont exclues de l'évaluation, non imputées.
- Sélection imbriquée parmi quatre modèles par culture (TOP4), référence comprise.
- Sorties : predictions_nested_{CULT}.csv (observé, prédit, référence) pour les métriques de classement.
Usage : python pipeline_v4.py mais|haricot
"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
CULT = os.environ["CULT"]
THR = {"mais": 15000, "haricot": 3000}[CULT]
Y = "rdt_source"; G = "campagne"
CLIM = ["pluie_mm", "seche_max_jours", "T2M_moy", "RH2M_moy", "ndvi_integre", "ndvi_max"]
CLIM_SEUL = ["pluie_mm", "seche_max_jours", "T2M_moy", "RH2M_moy"]
CAT = ["province", "saison"]
RHO_MAX = 0.8
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, f"resultats_v4_{CULT}"); os.makedirs(OUT, exist_ok=True)
RS = 0

_BASE_CANDIDATS = [os.path.join(HERE, "base_v2.csv"),
                   os.path.join(HERE, "..", "04_Fusion_Donnees", "base_v2.csv"),
                   os.path.join(HERE, "..", "..", "04_Fusion_Donnees", "base_v2.csv")]
raw = pd.read_csv(next(p for p in _BASE_CANDIDATS if os.path.exists(p)))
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

TOP4 = {"mais": ["SVR", "RandomForest", "AdaBoost", "ElasticNet"],
        "haricot": ["ElasticNet", "PLS", "Ridge", "Lasso"]}   # issus du classement RMSE de la v3 (base complète)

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
    """Ajuste le modèle `name` sur train_camps (cible d'entraînement et sélection recalculées dans le pli)
    et prédit test_camps. La cible renvoyée est le rendement OBSERVÉ des lignes testées."""
    global CAT_ACTIVE
    y = replaced_y(train_camps)
    tr = d[d[G].isin(train_camps)]; te = d[d[G].isin(test_camps)]
    if name == "Référence":
        moy, g = reference_fit(y, tr)
        return predict_ref(moy, g, te), d.loc[te.index, Y].astype(float).values, None
    kept = select_clim(tr.index, clim)
    CAT_ACTIVE = CAT if cat else []
    est, grid = CANDIDATS[name]
    feats = kept + (CAT if cat else [])
    gs = GridSearchCV(build_model(est, kept), param_grid={f"regressor__m__{k}": v for k, v in grid.items()},
                      cv=GroupKFold(n_splits=min(4, len(train_camps))), scoring="neg_root_mean_squared_error")
    gs.fit(tr[feats], y.loc[tr.index], groups=tr[G])
    return gs.predict(te[feats]), d.loc[te.index, Y].astype(float).values, {"kept": kept, "params": {k.replace("regressor__m__", ""): v for k, v in gs.best_params_.items()}}

EVAL = ~IMP   # lignes d'évaluation : rendements plausibles (seuil fixé a priori)

def metriques(y, p):
    m = EVAL.loc[d.index].values if hasattr(EVAL, "loc") else EVAL
    y = np.asarray(y)[m]; p = np.asarray(p)[m]
    e = y - p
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
    for name in ["Référence"] + TOP4[CULT]:
        p_all, y_all, idx_all = [], [], []
        for c in train_camps:
            tr_c = [x for x in train_camps if x != c]
            p, yy, _ = fit_predict(name, tr_c, [c])
            m = EVAL.loc[d.index[d[G] == c]].values
            p_all += list(np.asarray(p)[m]); y_all += list(np.asarray(yy)[m])
        e = np.array(y_all) - np.array(p_all)
        scores[name] = (float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e))))
    ref = scores["Référence"][0]
    cand = {k: v for k, v in scores.items() if k != "Référence"}
    best = min(cand, key=lambda k: (cand[k][0], cand[k][1]))
    return best if cand[best][0] < ref else "Référence"


def ajuster(name, train_camps, clim=CLIM, cat=True):
    """Ajuste le modèle `name` sur `train_camps` selon les règles v4 (cible corrigée, sélection des
    variables climatiques, recherche d'hyperparamètres par campagnes). Renvoie
    (GridSearchCV ajusté, liste des variables utilisées, cible d'entraînement)."""
    global CAT_ACTIVE
    y = replaced_y(train_camps)
    tr = d[d[G].isin(train_camps)]
    kept = select_clim(tr.index, clim)
    CAT_ACTIVE = CAT if cat else []
    est, grid = CANDIDATS[name]
    feats = kept + (CAT if cat else [])
    gs = GridSearchCV(build_model(est, kept), param_grid={f"regressor__m__{k}": v for k, v in grid.items()},
                      cv=GroupKFold(n_splits=min(4, len(train_camps))), scoring="neg_root_mean_squared_error")
    gs.fit(tr[feats], y.loc[tr.index], groups=tr[G])
    return gs, feats, y

# Partie 1 : Classement des modèles par campagne laissée de côté (5_1) [05_Modelisation/correction_v4/5_1_classement_loco.py]
def partie_1_classement_loco():
    """Partie 1 : Classement des modèles par campagne laissée de côté (5_1)."""
    # Fichier généré à partir de final/memoire_github_v3/correction_v4/05_Modelisation/5_1_classement_loco.ipynb (cellules de code et commentaires de cellules markdown).

    # # Étape 5.1 — Classement des modèles : validation par campagne laissée de côté
    # 
    # Pour chaque modèle (référence comprise) et chaque variante (complète, climat seul, agrégée), prédictions hors campagne, RMSE, MAE, R², biais et intervalle de confiance bootstrap. Sorties : `resultats_v4_CULT/resultats_*.csv`.
    # 
    # Le classement de la variante complète sert à choisir les quatre modèles retenus (voir `TOP4` dans `pipeline_v4_lib.py`).

    # In[1]:


    import os
    CULT = os.environ.get("CULT", "mais")   # culture : "mais" ou "haricot" (variable d'environnement)
    os.environ["CULT"] = CULT
    print("culture :", CULT, "| lignes :", len(d), "| campagnes :", len(CAMPS))


    # In[2]:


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
            errs = {c: (yy[(d[G] == c) & EVAL] - p[(d[G] == c) & EVAL]).values for c in CAMPS}
            ic = ic_rmse(errs)
            rows.append({"modele": name, **m, "IC_bas": ic[0], "IC_haut": ic[1]})
            preds[name] = p; preds["y"] = yy
            print(v, name, round(m["RMSE"], 1), f"{time.time()-t0:.0f}s", flush=True)
        df_res = pd.DataFrame(rows).sort_values(["RMSE", "MAE"]).reset_index(drop=True)
        df_res.to_csv(f"{OUT}/resultats_{v}.csv", index=False)
        pd.DataFrame({k: v2 for k, v2 in preds.items()}).assign(campagne=d[G].values, province=d.province.values, saison=d.saison.values).to_csv(f"{OUT}/predictions_{v}.csv", index=False)
        res[v] = df_res


# Partie 2 : Validation imbriquée (5_2) [05_Modelisation/correction_v4/5_2_validation_imbriquee.py]
def partie_2_validation_imbriquee():
    """Partie 2 : Validation imbriquée (5_2)."""
    # Fichier généré à partir de final/memoire_github_v3/correction_v4/05_Modelisation/5_2_validation_imbriquee.ipynb (cellules de code et commentaires de cellules markdown).

    # # Étape 5.2 — Validation imbriquée
    # 
    # Pour chaque campagne testée, le modèle est choisi uniquement sur les autres campagnes (validation interne par campagne laissée de côté), parmi la référence et les quatre modèles de `TOP4`. Évaluation sur les rendements observés des lignes plausibles.
    # 
    # Prérequis : étape 5.1 exécutée pour la même culture.

    # In[1]:


    import os
    CULT = os.environ.get("CULT", "mais")   # culture : "mais" ou "haricot" (variable d'environnement)
    os.environ["CULT"] = CULT
    print("culture :", CULT, "| lignes :", len(d), "| campagnes :", len(CAMPS))


    # In[2]:


    summary = {"culture": CULT, "seuil_implausible": THR, "n": int(len(d)), "campagnes": [int(c) for c in CAMPS],
               "provinces": sorted(d.province.unique().tolist())}
    t0 = time.time()


    # In[3]:


    # 2. Sélection initiale (règle) et validation imbriquée
    prin = pd.read_csv(f"{OUT}/resultats_complet.csv"); ref_rmse = float(prin.loc[prin.modele == "Référence", "RMSE"].iloc[0])
    chosen = prin[prin.modele != "Référence"].iloc[0]["modele"]
    summary["modele_retenu"] = chosen; summary["rmse_retenu"] = float(prin[prin.modele == chosen].RMSE.iloc[0]); summary["rmse_reference"] = ref_rmse
    summary["features_pli_complet"] = {}
    nest_rows = []; pred_nest = pd.Series(index=d.index, dtype=float); pred_ref = pd.Series(index=d.index, dtype=float)
    for c in CAMPS:
        tr_c = [x for x in CAMPS if x != c]
        ch = nested_choice(tr_c)
        p, yy, info = fit_predict(ch, tr_c, [c])
        pr, _, _ = fit_predict("Référence", tr_c, [c])
        idx_c = d.index[d[G] == c]; m = EVAL.loc[idx_c].values
        pred_nest.loc[idx_c] = p; pred_ref.loc[idx_c] = pr
        ye, pe = np.asarray(yy)[m], np.asarray(p)[m]
        nest_rows.append({"campagne_test": int(c), "modele_choisi": ch,
                          "RMSE_test": float(np.sqrt(np.mean((ye - pe) ** 2))), "MAE_test": float(np.mean(np.abs(ye - pe))),
                          "biais_test": float(np.mean(ye - pe)), "n_eval": int(m.sum()), "variables_retenues": (info or {}).get("kept", CLIM)})
        print("imbriquee", c, ch, f"{time.time()-t0:.0f}s", flush=True)
    pd.DataFrame({"campagne": d[G].values, "province": d.province.values, "saison": d.saison.values,
                  "observe": d[Y].astype(float).values, "predit": pred_nest.values, "reference": pred_ref.values,
                  "evaluable": EVAL.values}).to_csv(f"{OUT}/predictions_nested_{CULT}.csv", index=False)
    nst = pd.DataFrame(nest_rows); nst.to_csv(f"{OUT}/nested_{CULT}.csv", index=False)
    # évaluation : rendement observé, lignes plausibles uniquement
    yy_all = d[Y].astype(float)
    e = (yy_all - pred_nest)[EVAL]
    errs = {c: e[d[G][EVAL] == c].values for c in CAMPS}
    summary["nested"] = {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))), "biais": float(np.mean(e)),
                         "IC": ic_rmse(errs), "choix": nst.modele_choisi.value_counts().to_dict()}
    summary["temps_s"] = time.time() - t0
    json.dump(summary, open(f"{OUT}/synthese_{CULT}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    print("FIN", json.dumps(summary["nested"], ensure_ascii=False), flush=True)


# Partie 3 : Métriques de classification du déficit de rendement (5_3) [05_Modelisation/correction_v4/5_3_metriques_classification.py]
def partie_3_metriques_classification():
    """Partie 3 : Métriques de classification du déficit de rendement (5_3)."""
    # Fichier généré à partir de final/memoire_github_v3/correction_v4/05_Modelisation/5_3_metriques_classification.ipynb (cellules de code et commentaires de cellules markdown).

    # # Étape 5.3 — Métriques de classification du déficit de rendement
    # 
    # Déficit = rendement observé inférieur à la moyenne historique province-saison (référence de chaque pli). Score = référence − prédiction. Base de comparaison : toujours « déficit ».
    # 
    # Prérequis : étape 5.2 exécutée pour la même culture.

    # In[1]:


    import os, sys
    CULT = os.environ.get("CULT", "mais")   # culture : "mais" ou "haricot" (variable d'environnement)
    os.environ["CULT"] = CULT
    import pandas as pd, numpy as np
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
    OUT = f"resultats_v4_{CULT}"


    # In[2]:


    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
    p = pd.read_csv(f"{OUT}/predictions_nested_{CULT}.csv")
    p = p[p.evaluable & p.predit.notna() & p.reference.notna()].copy()
    p["deficit"] = (p.observe < p.reference).astype(int)
    p["pred_deficit"] = (p.predit < p.reference).astype(int)
    p["score"] = p.reference - p.predit
    rows = []
    # Base de comparaison : classe majoritaire (toujours « déficit »), sans score informatif
    for nom, pred, score in [("Modèle retenu (imbriqué)", p.pred_deficit, p.score), ("Base : toujours déficit", pd.Series(1, index=p.index), pd.Series(0.0, index=p.index))]:
        auc = roc_auc_score(p.deficit, score) if score.nunique() > 1 else 0.5
        rows.append({"modele": nom, "n": len(p), "part_deficit_observe": round(p.deficit.mean(), 3),
                     "exactitude": round(accuracy_score(p.deficit, pred), 3),
                     "F1": round(f1_score(p.deficit, pred, zero_division=0), 3), "AUC": round(auc, 3)})
    pd.DataFrame(rows).to_csv(f"{OUT}/classification_{CULT}.csv", index=False)
    fpr, tpr, _ = roc_curve(p.deficit, p.score)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(f"{OUT}/roc_{CULT}.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


# Partie 4 : Tests de permutation et intervalles bootstrap (4_tests_statistiques) [05_Modelisation/correction_v4/4_tests_statistiques.py]
def partie_4_tests_statistiques():
    """Partie 4 : Tests de permutation et intervalles bootstrap (4_tests_statistiques)."""
    # Fichier généré à partir de final/memoire_github_v3/correction_v4/05_Modelisation/4_tests_statistiques.ipynb (cellules de code et commentaires de cellules markdown).

    # # Étape 5.4 — Tests de comparaison par permutation (campagnes)
    # 
    # Test apparié **par campagne** : pour chaque campagne, différence des MSE entre deux modèles sur les lignes évaluables. Test exact par inversion de signe (2^9 combinaisons, 9 campagnes). Gain RMSE (%) : négatif = le premier modèle a une erreur plus faible. Pour le test de la référence, les prédictions sont **imbriquées** (le modèle est choisi sans la campagne testée).
    # 
    # Prérequis : étapes 5.1 et 5.2 exécutées pour les deux cultures.

    # In[1]:


    import itertools, numpy as np, pandas as pd
    RES = {"mais": "resultats_v4_mais", "haricot": "resultats_v4_haricot"}
    MODELE_COMPLET = {"mais": "SVR", "haricot": "ElasticNet"}   # meilleur RMSE de la validation complète (5.1)
    KEYS = ["campagne", "province", "saison"]

    def charger(cult):
        nes = pd.read_csv(f"{RES[cult]}/predictions_nested_{cult}.csv")
        comp = pd.read_csv(f"{RES[cult]}/predictions_complet.csv")
        clim = pd.read_csv(f"{RES[cult]}/predictions_climat.csv")
        agr = pd.read_csv(f"{RES[cult]}/predictions_agrege.csv")
        mc = MODELE_COMPLET[cult]
        m = nes[KEYS + ["observe", "evaluable", "predit", "reference"]].rename(columns={"predit": "imbrique", "reference": "ref_imbriquee"})
        m = m.merge(comp[KEYS + [mc, "Référence"]], on=KEYS, how="left")
        m = m.merge(clim[KEYS + [mc]].rename(columns={mc: "clim"}), on=KEYS, how="left")
        m = m.merge(agr[KEYS + [mc]].rename(columns={mc: "agr"}), on=KEYS, how="left")
        m["campagne"] = m.campagne.astype(int)
        return m[m.evaluable.astype(bool)].copy()

    def signflip(d):
        n = len(d); obs = d.sum(); le = ge = tot = 0
        for s in itertools.product([-1, 1], repeat=n):
            mm = np.sum(np.array(s) * d); tot += 1
            le += mm <= obs + 1e-9; ge += abs(mm) >= abs(obs) - 1e-9
        return le / tot, ge / tot

    def comparer(m, label, a, b):
        da = ((m.observe - m[a]) ** 2).groupby(m.campagne).sum()
        db = ((m.observe - m[b]) ** 2).groupby(m.campagne).sum()
        d = (da - db).values
        one, two = signflip(d)
        gain = 100 * (np.sqrt(da.sum() / len(m)) - np.sqrt(db.sum() / len(m))) / np.sqrt(db.sum() / len(m))
        return {"comparaison": label, "n": len(m), "gain_RMSE_pct": round(gain, 2),
                "campagnes_meilleures": int((d < 0).sum()), "p_unilat": round(one, 3), "p_bilat": round(two, 3)}


    # In[2]:


    rows = []
    for cult in ["mais", "haricot"]:
        m = charger(cult); mc = MODELE_COMPLET[cult]
        rows.append(comparer(m, f"{cult} : modèle imbriqué vs référence imbriquée", "imbrique", "ref_imbriquee"))
        rows.append(comparer(m, f"{cult} : {mc} complet vs {mc} climat seul", mc, "clim"))
        rows.append(comparer(m, f"{cult} : {mc} complet vs {mc} agrégé", mc, "agr"))
        rows.append(comparer(m, f"{cult} : {mc} complet vs référence", mc, "Référence"))
    T = pd.DataFrame(rows); T.to_csv("permutation_resultats.csv", index=False)
    T


    # Le test imbriqué (première ligne de chaque culture) est le test principal ; les lignes suivantes utilisent le meilleur modèle de la validation complète (choix fait sur toutes les campagnes, donc optimiste) et sont données à titre descriptif.


# Partie 5 : Métriques de classification (classification_metrics.py) [05_Modelisation/correction_v4/classification_metrics.py]
def partie_5_classification_metrics():
    """Partie 5 : Métriques de classification (classification_metrics.py)."""
    import sys, pandas as pd, numpy as np
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
    OUT = f"resultats_v4_{CULT}"
    p = pd.read_csv(f"{OUT}/predictions_nested_{CULT}.csv")
    p = p[p.evaluable & p.predit.notna() & p.reference.notna()].copy()
    p["deficit"] = (p.observe < p.reference).astype(int)
    p["pred_deficit"] = (p.predit < p.reference).astype(int)
    p["score"] = p.reference - p.predit
    rows = []
    # Base de comparaison : classe majoritaire (toujours « déficit »), sans score informatif
    for nom, pred, score in [("Modèle retenu (imbriqué)", p.pred_deficit, p.score), ("Base : toujours déficit", pd.Series(1, index=p.index), pd.Series(0.0, index=p.index))]:
        auc = roc_auc_score(p.deficit, score) if score.nunique() > 1 else 0.5
        rows.append({"modele": nom, "n": len(p), "part_deficit_observe": round(p.deficit.mean(), 3),
                     "exactitude": round(accuracy_score(p.deficit, pred), 3),
                     "F1": round(f1_score(p.deficit, pred, zero_division=0), 3), "AUC": round(auc, 3)})
    pd.DataFrame(rows).to_csv(f"{OUT}/classification_{CULT}.csv", index=False)
    fpr, tpr, _ = roc_curve(p.deficit, p.score)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(f"{OUT}/roc_{CULT}.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


# Exécution des parties, dans l'ordre
PARTIES = [
    partie_1_classement_loco,
    partie_2_validation_imbriquee,
    partie_3_metriques_classification,
    partie_4_tests_statistiques,
    partie_5_classification_metrics,
]

if __name__ == "__main__":
    for partie in PARTIES:
        partie()
