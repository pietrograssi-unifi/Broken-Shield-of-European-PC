# ==============================================================================
# STEP 2: CROSS-FITTED GENERATIVE AIPW (TabDDPM + DR-LEARNER) ACROSS M DATASETS
# ==============================================================================
import os
import warnings
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import RandomForestRegressor
from synthcity.plugins import Plugins
from synthcity.plugins.core.dataloader import GenericDataLoader
from fest_evaluator import evaluate_fold_fest

warnings.filterwarnings("ignore")

# --- CONFIGURAZIONE ---
DATA_DIR   = "/Users/pietro/Desktop/Sant'Anna/Ricerca/SHARE/EHEW2026"
INPUT_CSV  = os.path.join(DATA_DIR, "share_prepared_all_m.csv")
OUTPUT_CSV = os.path.join(DATA_DIR, "aipw_results_all_m.csv")

N_SPLITS   = 5       # Cross-fitting folds (K=5)
N_ITER     = 3000    # Epoche TabDDPM (usa 1500 per test rapidi, 3000 per run finale)
BATCH_SIZE = 256
N_MC       = 30000   # Dimensione campionamento Monte Carlo dalla densita' appresa (NON sample size!)
E_CLIP     = (0.05, 0.95)  # Clipping conservativo propensity score

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_leaf": 5,
    "random_state": 42,
    "n_jobs": -1,
}

# Colonne di modello (ORA INCLUDE covid_period e isced_3cat!)
CAT_FEATURES = [
    "welfare_group", "gender", "isced_3cat", "mstat",
    "cod_trajectory", "owner", "covid_period"
]
CONT_FEATURES = [
    "age", "nchild", "thinc2", "hnetw",
    "eol_adl_score", "fdistress_inv", "chronic"
]
OUTCOME_COLS = ["oop_costs_ppp", "annual_care_hours"]

ALL_CAT_DDPM  = CAT_FEATURES + ["palliative_access"]
ALL_CONT_DDPM = CONT_FEATURES + OUTCOME_COLS
ALL_FEATURES  = CAT_FEATURES + CONT_FEATURES


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_features(df_in: pd.DataFrame, ref_columns=None, transform_wealth: bool = False) -> pd.DataFrame:
    tmp = df_in[ALL_FEATURES].copy()
    if transform_wealth:
        tmp["thinc2"] = np.arcsinh(tmp["thinc2"].astype(float))
        tmp["hnetw"]  = np.arcsinh(tmp["hnetw"].astype(float))
    X = pd.get_dummies(tmp, columns=CAT_FEATURES, drop_first=True).astype(float)
    if ref_columns is not None:
        X = X.reindex(columns=ref_columns, fill_value=0.0)
    return X


def run_single_imputation(df_m: pd.DataFrame, m_id: int) -> pd.DataFrame:
    df_m = df_m.reset_index(drop=True).copy()

    for col in ALL_CAT_DDPM:
        df_m[col] = df_m[col].astype(str).str.replace(r"\.0$", "", regex=True)
    for col in ALL_CONT_DDPM:
        df_m[col] = df_m[col].astype(float)

    # Stratificazione per trattamento x welfare regime (con fallback sicuro)
    strat_key = df_m["palliative_access"] + "_" + df_m["welfare_group"]
    if strat_key.value_counts().min() < N_SPLITS:
        strat_key = df_m["palliative_access"]

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=2026 + m_id)

    # Pre-allocazione array out-of-fold
    n = len(df_m)
    e_hat_raw = np.zeros(n)
    mu1_oop   = np.zeros(n)
    mu0_oop   = np.zeros(n)
    mu1_hrs   = np.zeros(n)
    mu0_hrs   = np.zeros(n)

    # Colonne dummy di riferimento globali per l'imputazione m
    X_full_ref = encode_features(df_m)
    ref_cols   = X_full_ref.columns

    fest_fold_records = []
    oof_synth_chunks  = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(df_m, strat_key), start=1):
        seed = 2026 + m_id * 100 + fold
        set_all_seeds(seed)
        print(f"  [m={m_id}] Fold {fold}/{N_SPLITS} | train={len(tr_idx)}, val={len(va_idx)}")

        tr_df = df_m.iloc[tr_idx].copy()
        va_df = df_m.iloc[va_idx].copy()

        # ----------------------------------------------------------------------
        # A. PROPENSITY SCORE REGOLARIZZATO SU DATI REALI (OUT-OF-FOLD)
        # ----------------------------------------------------------------------
        X_tr_ps   = encode_features(tr_df, ref_cols, transform_wealth=True)
        X_va_ps   = encode_features(va_df, ref_cols, transform_wealth=True)
        X_va_real = encode_features(va_df, ref_cols, transform_wealth=False)
        A_tr      = tr_df["palliative_access"].astype(float).astype(int).values

        ps_model = make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(
                Cs=10, cv=5, penalty="l2", solver="lbfgs",
                scoring="neg_log_loss",  # NO class_weight="balanced"!
                max_iter=1000, random_state=seed
            )
        )
        ps_model.fit(X_tr_ps, A_tr)
        e_hat_raw[va_idx] = ps_model.predict_proba(X_va_ps)[:, 1]

        # ----------------------------------------------------------------------
        # B. TAB-DDPM TRAINING SUL SOLO TRAINING FOLD (ZERO LEAKAGE)
        # ----------------------------------------------------------------------
        ddpm_df = tr_df[ALL_CAT_DDPM + ALL_CONT_DDPM].copy()
        oop_max_tr = tr_df["oop_costs_ppp"].max()

        ddpm_df["oop_costs_ppp"]     = np.log1p(np.maximum(0.0, ddpm_df["oop_costs_ppp"]))
        ddpm_df["annual_care_hours"] = np.log1p(np.maximum(0.0, ddpm_df["annual_care_hours"]))
        ddpm_df["thinc2"]            = np.arcsinh(ddpm_df["thinc2"])
        ddpm_df["hnetw"]             = np.arcsinh(ddpm_df["hnetw"])

        scaler = RobustScaler()
        ddpm_df[ALL_CONT_DDPM] = scaler.fit_transform(ddpm_df[ALL_CONT_DDPM])

        loader = GenericDataLoader(
            ddpm_df,
            target_column="palliative_access",
            sensitive_columns=ALL_CAT_DDPM
        )
        tab_ddpm = Plugins().get(
            "ddpm", n_iter=N_ITER, batch_size=BATCH_SIZE, random_state=seed
        )
        tab_ddpm.fit(loader)

        # Campionamento Monte Carlo (riduzione errore MC, NON aumento N effettivo)
        df_synth = tab_ddpm.generate(count=N_MC).dataframe()

        df_synth[ALL_CONT_DDPM] = scaler.inverse_transform(df_synth[ALL_CONT_DDPM])
        df_synth["oop_costs_ppp"]     = np.clip(np.expm1(df_synth["oop_costs_ppp"]), 0.0, oop_max_tr)
        df_synth["annual_care_hours"] = np.clip(np.expm1(df_synth["annual_care_hours"]), 0.0, 5840.0)
        df_synth["thinc2"]            = np.sinh(df_synth["thinc2"])
        df_synth["hnetw"]             = np.sinh(df_synth["hnetw"])
        df_synth["age"]               = np.clip(np.round(df_synth["age"]), 50, 115)
        df_synth["nchild"]            = np.maximum(0.0, np.round(df_synth["nchild"]))
        df_synth["eol_adl_score"]     = np.clip(np.round(df_synth["eol_adl_score"]), 0, 6)
        df_synth["fdistress_inv"]     = np.clip(np.round(df_synth["fdistress_inv"]), 1, 4)
        df_synth["chronic"]           = np.maximum(0.0, np.round(df_synth["chronic"]))

        for col in ALL_CAT_DDPM:
            df_synth[col] = df_synth[col].astype(str).str.replace(r"\.0$", "", regex=True)

        fest_m_k = evaluate_fold_fest(
            real_train=tr_df,
            real_holdout=va_df,
            syn_df=df_synth,
            num_cols=ALL_CONT_DDPM,
            cat_cols=ALL_CAT_DDPM,
            seed=seed
        )
        fest_m_k["imp_m"] = m_id
        fest_m_k["fold"]  = fold
        fest_fold_records.append(fest_m_k)

        # ----------------------------------------------------------------------
        # C. T-LEARNER OUTCOME SURFACES SUL MANIFOLD MONTE CARLO
        # ----------------------------------------------------------------------
        X_synth = encode_features(df_synth, ref_cols)
        mask_1  = df_synth["palliative_access"].astype(float) == 1.0
        mask_0  = df_synth["palliative_access"].astype(float) == 0.0

        rf_oop_1 = RandomForestRegressor(**RF_PARAMS).fit(X_synth[mask_1], df_synth.loc[mask_1, "oop_costs_ppp"])
        rf_oop_0 = RandomForestRegressor(**RF_PARAMS).fit(X_synth[mask_0], df_synth.loc[mask_0, "oop_costs_ppp"])
        rf_hrs_1 = RandomForestRegressor(**RF_PARAMS).fit(X_synth[mask_1], df_synth.loc[mask_1, "annual_care_hours"])
        rf_hrs_0 = RandomForestRegressor(**RF_PARAMS).fit(X_synth[mask_0], df_synth.loc[mask_0, "annual_care_hours"])

        # Previsioni out-of-fold sulle unita' reali del validation fold
        mu1_oop[va_idx] = np.maximum(0.0, rf_oop_1.predict(X_va_real))
        mu0_oop[va_idx] = np.maximum(0.0, rf_oop_0.predict(X_va_real))
        mu1_hrs[va_idx] = np.clip(rf_hrs_1.predict(X_va_real), 0.0, 5840.0)
        mu0_hrs[va_idx] = np.clip(rf_hrs_0.predict(X_va_real), 0.0, 5840.0)

        if m_id == 1:
            oof_synth_chunks.append(df_synth.sample(n=len(va_df), random_state=seed))

    # --------------------------------------------------------------------------
    # D. COSTRUZIONE PSEUDO-OUTCOME AIPW (DR-LEARNER) & PESI IPW/ATO
    # --------------------------------------------------------------------------
    A = df_m["palliative_access"].astype(float).values
    e_hat = np.clip(e_hat_raw, E_CLIP[0], E_CLIP[1])

    wage_over_ppp = df_m["hourly_wage"].values / df_m["ppp_idx"].values
    mu1_inf = mu1_hrs * wage_over_ppp
    mu0_inf = mu0_hrs * wage_over_ppp
    mu1_tot = mu1_oop + mu1_inf
    mu0_tot = mu0_oop + mu0_inf

    y_oop = df_m["oop_costs_ppp"].values
    y_hrs = df_m["annual_care_hours"].values
    y_inf = df_m["informal_ppp"].values
    y_tot = df_m["total_burden_ppp"].values

    def aipw_score(y, m1, m0, a, e):
        return (m1 - m0) + (a / e) * (y - m1) - ((1.0 - a) / (1.0 - e)) * (y - m0)

    df_out = df_m.copy()
    df_out["palliative_access"] = A.astype(int)
    df_out["e_hat_raw"]  = e_hat_raw
    df_out["e_hat"]      = e_hat
    df_out["w_ipw"]      = np.where(A == 1, 1.0 / e_hat, 1.0 / (1.0 - e_hat))
    df_out["w_ato"]      = np.where(A == 1, 1.0 - e_hat, e_hat)

    df_out["mu1_oop"]    = mu1_oop
    df_out["mu0_oop"]    = mu0_oop
    df_out["mu1_hrs"]    = mu1_hrs
    df_out["mu0_hrs"]    = mu0_hrs
    df_out["mu1_inf"]    = mu1_inf
    df_out["mu0_inf"]    = mu0_inf
    df_out["mu1_tot"]    = mu1_tot
    df_out["mu0_tot"]    = mu0_tot

    df_out["psi_oop"]    = aipw_score(y_oop, mu1_oop, mu0_oop, A, e_hat)
    df_out["psi_hours"]  = aipw_score(y_hrs, mu1_hrs, mu0_hrs, A, e_hat)
    df_out["psi_inf"]    = aipw_score(y_inf, mu1_inf, mu0_inf, A, e_hat)
    df_out["psi_total"]  = aipw_score(y_tot, mu1_tot, mu0_tot, A, e_hat)

    return (df_out, fest_fold_records, oof_synth_chunks)


if __name__ == "__main__":
    print(">>> Loading prepared multiple-imputation datasets...")
    df_all = pd.read_csv(INPUT_CSV)
    imp_ids = sorted(df_all["imp_m"].unique())
    print(f">>> Found M = {len(imp_ids)} imputed datasets. Starting cross-fitted TabDDPM-AIPW...")

    ckpt_dir = os.path.join(DATA_DIR, "checkpoints_step2")
    os.makedirs(ckpt_dir, exist_ok=True)

    results = []
    all_fest_records = []
    all_oof_synth = []

    for m_id in imp_ids:
        m_int = int(m_id)
        ckpt_aipw  = os.path.join(ckpt_dir, f"aipw_m{m_int}.csv")
        ckpt_fest  = os.path.join(ckpt_dir, f"fest_m{m_int}.csv")
        ckpt_synth = os.path.join(ckpt_dir, f"oof_synth_m{m_int}.csv")

        # Resume automatico se l'imputazione m e' gia' completata
        if os.path.exists(ckpt_aipw) and os.path.exists(ckpt_fest):
            print(f"\n>>> [m={m_int}] Checkpoint found, loading from disk...")
            df_out = pd.read_csv(ckpt_aipw)
            fest_m = pd.read_csv(ckpt_fest).to_dict(orient="records")
            oof_m  = [pd.read_csv(ckpt_synth)] if (m_int == 1 and os.path.exists(ckpt_synth)) else []
        else:
            print(f"\n================ IMPUTATION m = {m_int} / {len(imp_ids)} ================")
            df_sub = df_all[df_all["imp_m"] == m_id]
            df_out, fest_m, oof_m = run_single_imputation(df_sub, m_int)

            # Salvataggio immediato checkpoint su disco
            df_out.to_csv(ckpt_aipw, index=False)
            pd.DataFrame(fest_m).to_csv(ckpt_fest, index=False)
            if m_int == 1 and len(oof_m) > 0:
                pd.concat(oof_m, ignore_index=True).to_csv(ckpt_synth, index=False)
            print(f">>> [m={m_int}] Checkpoint saved to {ckpt_dir}")

        results.append(df_out)
        all_fest_records.extend(fest_m)
        all_oof_synth.extend(oof_m)

    df_final = pd.concat(results, ignore_index=True)
    df_final.to_csv(OUTPUT_CSV, index=False)

    fest_out = os.path.join(DATA_DIR, "FEST_all_folds.csv")
    pd.DataFrame(all_fest_records).to_csv(fest_out, index=False)

    if len(all_oof_synth) > 0:
        synth_out = os.path.join(DATA_DIR, "tabddpm_oof_synth_m1.csv")
        pd.concat(all_oof_synth, ignore_index=True).to_csv(synth_out, index=False)

    print(f"\n>>> STEP 2 COMPLETE: Saved {len(df_final)} rows to {OUTPUT_CSV}")
    print(f">>> Saved FEST metrics to {fest_out}")