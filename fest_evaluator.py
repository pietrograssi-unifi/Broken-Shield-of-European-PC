# ==============================================================================
# STEP 2B: OUT-OF-SAMPLE FEST EVALUATION (EQUAL-SIZE DCR) & IPW SHIFT PLOTS
# ==============================================================================
import os
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

DATA_DIR = "/Users/pietro/Desktop/Sant'Anna/Ricerca/SHARE/EHEW2026"

CAT_COLS = [
    "welfare_group", "gender", "isced_3cat", "mstat",
    "cod_trajectory", "owner", "covid_period", "palliative_access"
]
NUM_COLS = [
    "age", "nchild", "thinc2", "hnetw",
    "eol_adl_score", "fdistress_inv", "chronic",
    "oop_costs_ppp", "annual_care_hours"
]


def _prepare_clean_pair(df_a: pd.DataFrame, df_b: pd.DataFrame, num_cols: list, cat_cols: list):
    common = [c for c in (num_cols + cat_cols) if c in df_a.columns and c in df_b.columns]
    n_cols = [c for c in num_cols if c in common]
    c_cols = [c for c in cat_cols if c in common]

    a = df_a[common].copy()
    b = df_b[common].copy()

    for col in n_cols:
        a[col] = pd.to_numeric(a[col], errors="coerce")
        b[col] = pd.to_numeric(b[col], errors="coerce")
        fill_val = a[col].median()
        a[col] = a[col].fillna(fill_val)
        b[col] = b[col].fillna(fill_val)

    for col in c_cols:
        a[col] = a[col].astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True)
        b[col] = b[col].astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True)

    return a, b, n_cols, c_cols


def _one_hot_align(dfs: list, cat_cols: list):
    lengths = [len(d) for d in dfs]
    stacked = pd.concat(dfs, axis=0, ignore_index=True)
    if cat_cols:
        stacked = pd.get_dummies(stacked, columns=cat_cols, drop_first=False, dtype=float)
    stacked = stacked.astype(float).fillna(0.0)

    out, start = [], 0
    for L in lengths:
        out.append(stacked.iloc[start:start + L].reset_index(drop=True))
        start += L
    return out


def compute_equal_size_dcr(tr_sc: np.ndarray, ho_sc: np.ndarray, sy_sc: np.ndarray,
                           seed: int = 2026, n_rep: int = 10) -> dict:
    """
    FIX ARTEFATTO 4:1: confronta DCR(syn -> train) e DCR(syn -> holdout)
    a PARITA' di dimensione del set di riferimento (n_ref = len(ho_sc)).
    """
    rng = np.random.default_rng(seed)
    n_ref = min(len(tr_sc), len(ho_sc))

    # 1. Distanze su full train (per confronto omogeneo syn->train vs holdout->train)
    nn_tr_full = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(tr_sc)
    d_syn_tr_full = nn_tr_full.kneighbors(sy_sc)[0].ravel()
    d_ho_tr_full  = nn_tr_full.kneighbors(ho_sc)[0].ravel()

    # 2. Distanza verso holdout (n_ref)
    nn_ho = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(ho_sc)
    d_syn_ho = nn_ho.kneighbors(sy_sc)[0].ravel()

    # 3. Media su n_rep sottocampionamenti di train di taglia n_ref
    ratios_mean, ratios_med, sct_list, tr_eq_means, tr_eq_meds = [], [], [], [], []
    for _ in range(n_rep):
        idx = rng.choice(len(tr_sc), size=n_ref, replace=False)
        nn_tr_eq = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(tr_sc[idx])
        d_syn_tr_eq = nn_tr_eq.kneighbors(sy_sc)[0].ravel()

        tr_eq_means.append(np.mean(d_syn_tr_eq))
        tr_eq_meds.append(np.median(d_syn_tr_eq))
        ratios_mean.append(np.mean(d_syn_tr_eq) / (np.mean(d_syn_ho) + 1e-9))
        ratios_med.append(np.median(d_syn_tr_eq) / (np.median(d_syn_ho) + 1e-9))
        sct_list.append(np.mean(d_syn_tr_eq < d_syn_ho))

    return {
        "DCR_Syn_to_Train_Full":    float(np.mean(d_syn_tr_full)),
        "DCR_Baseline_Holdout_Tr":  float(np.mean(d_ho_tr_full)),
        "DCR_vs_RealBaseline_Mean": float(np.mean(d_syn_tr_full) / (np.mean(d_ho_tr_full) + 1e-9)),
        "DCR_vs_RealBaseline_Med":  float(np.median(d_syn_tr_full) / (np.median(d_ho_tr_full) + 1e-9)),
        "DCR_Syn_to_Train_EqN":     float(np.mean(tr_eq_means)),
        "DCR_Syn_to_Holdout":       float(np.mean(d_syn_ho)),
        "DCR_EqN_Ratio_Mean":       float(np.mean(ratios_mean)),   # Ideale ~ 1.00
        "DCR_EqN_Ratio_Median":     float(np.mean(ratios_med)),    # Ideale ~ 1.00
        "Share_Closer_to_Train":    float(np.mean(sct_list)),      # Ideale ~ 0.50 (< 0.55 ottimo)
    }


def evaluate_fold_fest(
    real_train: pd.DataFrame,
    real_holdout: pd.DataFrame,
    syn_df: pd.DataFrame,
    num_cols: list = NUM_COLS,
    cat_cols: list = CAT_COLS,
    seed: int = 2026
) -> dict:
    r_ho, syn, n_cols, c_cols = _prepare_clean_pair(real_holdout, syn_df, num_cols, cat_cols)
    r_tr, _, _, _             = _prepare_clean_pair(real_train, syn_df, num_cols, cat_cols)

    rng = np.random.default_rng(seed)
    n_fid = min(len(syn), 5000)
    syn_fid = syn.iloc[rng.choice(len(syn), n_fid, replace=False)].reset_index(drop=True)

    res = {}

    # 1. Marginal Fidelity (out-of-sample)
    ks_scores = [1.0 - ks_2samp(r_ho[c], syn_fid[c]).statistic for c in n_cols]
    res["KS_Complement_Avg"] = float(np.mean(ks_scores))
    res["KS_Complement_OOP"] = float(1.0 - ks_2samp(r_ho["oop_costs_ppp"], syn_fid["oop_costs_ppp"]).statistic)
    res["KS_Complement_Hrs"] = float(1.0 - ks_2samp(r_ho["annual_care_hours"], syn_fid["annual_care_hours"]).statistic)

    tvd_scores = []
    for c in c_cols:
        p_r = r_ho[c].value_counts(normalize=True)
        p_s = syn_fid[c].value_counts(normalize=True)
        idx = p_r.index.union(p_s.index)
        tvd = 0.5 * np.abs(p_r.reindex(idx, fill_value=0.0) - p_s.reindex(idx, fill_value=0.0)).sum()
        tvd_scores.append(1.0 - tvd)
    res["TVD_Complement_Cat_Avg"] = float(np.mean(tvd_scores)) if tvd_scores else np.nan

    # 2. Multivariate Structure (One-Hot)
    X_ho_oh, X_syn_oh = _one_hot_align([r_ho, syn_fid], c_cols)
    diff_mat = X_ho_oh.corr().fillna(0.0).values - X_syn_oh.corr().fillna(0.0).values
    triu_idx = np.triu_indices_from(diff_mat, k=1)

    res["Corr_MAE_OffDiag"]    = float(np.mean(np.abs(diff_mat[triu_idx])))
    res["Corr_RMSE_OffDiag"]   = float(np.sqrt(np.mean(diff_mat[triu_idx] ** 2)))
    res["Frobenius_Corr_Diff"] = float(np.linalg.norm(diff_mat, ord="fro"))

    # 3. Privacy & Anti-Memorization (Equal-Size DCR + 1:1 Adversarial)
    X_tr_oh, X_ho_oh, X_syn_all_oh = _one_hot_align([r_tr, r_ho, syn_fid], c_cols)
    scaler = MinMaxScaler()
    tr_sc  = scaler.fit_transform(X_tr_oh)
    ho_sc  = scaler.transform(X_ho_oh)
    sy_sc  = scaler.transform(X_syn_all_oh)

    res.update(compute_equal_size_dcr(tr_sc, ho_sc, sy_sc, seed=seed, n_rep=10))

    n_bal = min(len(X_ho_oh), len(X_syn_all_oh))
    idx_s = rng.choice(len(X_syn_all_oh), n_bal, replace=False)
    X_adv = pd.concat([X_ho_oh.iloc[:n_bal], X_syn_all_oh.iloc[idx_s]], axis=0, ignore_index=True)
    y_adv = np.concatenate([np.zeros(n_bal), np.ones(n_bal)])

    X_a_tr, X_a_te, y_a_tr, y_a_te = train_test_split(
        X_adv, y_adv, test_size=0.30, random_state=seed, stratify=y_adv
    )
    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=seed, n_jobs=-1)
    clf.fit(X_a_tr, y_a_tr)

    res["Adversarial_Accuracy_Bal"] = float(accuracy_score(y_a_te, clf.predict(X_a_te)))
    res["Adversarial_AUC_Bal"]      = float(roc_auc_score(y_a_te, clf.predict_proba(X_a_te)[:, 1]))

    return res


def audit_equal_size_dcr_from_saved(real_csv: str, oof_synth_m1_csv: str):
    """
    Ricalcola l'Equal-Size DCR sui file GIA' SALVATI di m=1 ricostruendo
    esattamente i 5 fold deterministici di 2_generate_2.py (zero ri-addestramento!).
    """
    df_r = pd.read_csv(real_csv)
    df_m1 = df_r[df_r["imp_m"] == 1].reset_index(drop=True).copy()
    df_s1 = pd.read_csv(oof_synth_m1_csv).reset_index(drop=True).copy()

    for col in CAT_COLS:
        if col in df_m1.columns:
            df_m1[col] = df_m1[col].astype(str).str.replace(r"\.0$", "", regex=True)

    strat_key = df_m1["palliative_access"] + "_" + df_m1["welfare_group"]
    if strat_key.value_counts().min() < 5:
        strat_key = df_m1["palliative_access"]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026 + 1)

    fold_rows, cursor = [], 0
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df_m1, strat_key), start=1):
        n_va = len(va_idx)
        syn_fold = df_s1.iloc[cursor:cursor + n_va].copy()
        cursor += n_va

        r_tr, syn_c, _, c_cols = _prepare_clean_pair(df_m1.iloc[tr_idx], syn_fold, NUM_COLS, CAT_COLS)
        r_ho, _, _, _          = _prepare_clean_pair(df_m1.iloc[va_idx], syn_fold, NUM_COLS, CAT_COLS)

        X_tr, X_ho, X_sy = _one_hot_align([r_tr, r_ho, syn_c], c_cols)
        sc = MinMaxScaler()
        dcr_res = compute_equal_size_dcr(sc.fit_transform(X_tr), sc.transform(X_ho), sc.transform(X_sy),
                                         seed=2026 + 100 + fold, n_rep=20)
        dcr_res["fold"] = fold
        fold_rows.append(dcr_res)

    df_dcr = pd.DataFrame(fold_rows)
    metric_cols = [c for c in df_dcr.columns if c != "fold"]
    summary = pd.DataFrame({
        "Metric": metric_cols,
        "Mean":   df_dcr[metric_cols].mean().values,
        "SD":     df_dcr[metric_cols].std().values
    })
    print("\n--- ZERO-RETRAIN EQUAL-SIZE DCR AUDIT (m=1, 5 Folds) ---")
    for _, row in summary.iterrows():
        print(f"    - {row['Metric']:26s}: {row['Mean']:.4f} +/- {row['SD']:.4f}")
    summary.to_csv(os.path.join(DATA_DIR, "FEST_EqualSize_DCR_Audit_m1.csv"), index=False)
    return summary


def plot_fidelity_comparison(real_series, syn_series, title, xlabel, output_name, fill_color_syn="#27ae60"):
    plt.figure(figsize=(9, 6))
    max_thr = max(np.percentile(real_series.dropna(), 95), np.percentile(syn_series.dropna(), 95))
    r_vis = real_series[real_series <= max_thr]
    s_vis = syn_series[syn_series <= max_thr]

    sns.kdeplot(r_vis, label="Empirical Cohort (Hold-Out)", fill=True, color="#2c3e50",
                alpha=0.45, linewidth=2, clip=(0, max_thr))
    sns.kdeplot(s_vis, label="Synthetic Cohort (TabDDPM)", fill=True, color=fill_color_syn,
                alpha=0.35, linewidth=2, linestyle="--", clip=(0, max_thr))

    plt.xlim(left=0)
    plt.title(title, fontsize=14, fontweight="bold", pad=12)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.legend(fontsize=11, loc="upper right", frameon=True, shadow=False)
    plt.grid(True, alpha=0.25, linestyle="--")
    sns.despine(trim=True)
    plt.tight_layout()
    plt.savefig(output_name, dpi=300)
    plt.close()


def plot_shift_by_welfare_ipw(df_aipw, y_col, title, xlabel, output_name):
    df_p = df_aipw[["welfare_group", "palliative_access", "w_ipw", y_col]].dropna().copy()
    df_p["Cohort"] = np.where(df_p["palliative_access"] == 1, "Palliative Care (Y1)", "Standard Care (Y0)")

    def _prep_group(g):
        thr = np.percentile(g[y_col], 95)
        g = g[g[y_col] <= thr].copy()
        g["w_norm"] = g.groupby("Cohort")["w_ipw"].transform(lambda s: s / s.sum())
        return g

    df_clean = df_p.groupby("welfare_group", group_keys=False).apply(_prep_group)
    regimes = ["Continental", "Eastern", "Nordic", "Southern"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.3))
    axes = axes.flatten()
    palette = {"Standard Care (Y0)": "#2c3e50", "Palliative Care (Y1)": "#e74c3c"}

    for ax, reg in zip(axes, regimes):
        sub = df_clean[df_clean["welfare_group"] == reg]
        if sub.empty:
            continue
        x_max = sub[y_col].max()
        for cohort, grp in sub.groupby("Cohort"):
            sns.kdeplot(
                data=grp, x=y_col, weights="w_norm", ax=ax,
                label=cohort, fill=True, alpha=0.40, linewidth=2,
                color=palette[cohort], clip=(0, x_max)
            )
        ax.set_title(f"{reg} Regime", fontweight="bold", fontsize=13)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("IPW-Weighted Density", fontsize=11)
        ax.set_xlim(left=0)
        ax.grid(True, alpha=0.25, linestyle="--")
        sns.despine(ax=ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01, "Note: Horizontal axes are regime-specific (truncated at the 95th percentile within each regime).",
             ha="center", fontsize=10, style="italic", color="#555555")
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    plt.savefig(output_name, dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    real_all_path = os.path.join(DATA_DIR, "share_prepared_all_m.csv")
    synth_m1_path = os.path.join(DATA_DIR, "tabddpm_oof_synth_m1.csv")
    aipw_path     = os.path.join(DATA_DIR, "aipw_results_all_m_recal.csv")

    if os.path.exists(real_all_path) and os.path.exists(synth_m1_path):
        audit_equal_size_dcr_from_saved(real_all_path, synth_m1_path)

    if os.path.exists(aipw_path):
        df_aipw = pd.read_csv(aipw_path)
        plot_shift_by_welfare_ipw(
            df_aipw, "oop_costs_ppp",
            title="",
            xlabel="Out-of-Pocket Costs (PPS €)",
            output_name=os.path.join(DATA_DIR, "Causal_Shift_OOP_Stratified.png")
        )
        plot_shift_by_welfare_ipw(
            df_aipw, "annual_care_hours",
            title="",
            xlabel="Total Annual Caregiving Hours",
            output_name=os.path.join(DATA_DIR, "Causal_Shift_Hours_Stratified.png")
        )