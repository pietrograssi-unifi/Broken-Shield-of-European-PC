# ==============================================================================
# STEP 1: DATA CLEANING, EUROSTAT HARMONIZATION & MULTIPLE IMPUTATION (M=5/10)
# ==============================================================================
rm(list = ls()); gc()
set.seed(2026)

library(haven)
library(dplyr)
library(tidyr)
library(stringr)
library(purrr)
library(fs)
library(mice)

# --- CONFIGURAZIONE ---
input_dir  <- "/Users/pietro/Desktop/Sant'Anna/Ricerca/SHARE/DatiMulti"
output_dir <- "/Users/pietro/Desktop/Sant'Anna/Ricerca/SHARE/EHEW2026"
if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)

# M_PER_SHARE_IMP = 1 -> M = 5 dataset (1 catena MICE per ognuna delle 5 implicat SHARE)
# M_PER_SHARE_IMP = 2 -> M = 10 dataset (2 catene MICE per implicat SHARE)
M_PER_SHARE_IMP <- 1
MAX_HOURS_YEAR  <- 16 * 365

# ------------------------------------------------------------------------------
# 1. END-OF-LIFE MODULE (XT, Waves 7-9) + DIAGNOSTICA COLONNE
# ------------------------------------------------------------------------------
files_xt <- dir_ls(path = input_dir, regexp = "sharew.*_xt\\.dta$")
message(">>> 1. Ingesting End-of-Life (XT) modules (Waves 7-9)...")

df_eol_raw <- map_dfr(files_xt, function(f) {
  w <- as.numeric(str_extract(f, "(?<=sharew)\\d+"))
  if (!is.na(w) && w %in% c(7, 8, 9)) {
    d <- read_dta(f)
    
    # Diagnostica colonne per evitare somme spurie su xt119 e xt020d96
    message(sprintf("  Wave %d | xt119 cols: %s", w, paste(names(d)[grepl("xt119", names(d))], collapse = ", ")))
    message(sprintf("  Wave %d | xt020 cols: %s", w, paste(names(d)[grepl("xt020", names(d))], collapse = ", ")))
    
    col_palliative <- names(d)[grepl("xt757", names(d))][1]
    col_reason     <- names(d)[grepl("xt754", names(d))][1]
    col_cod        <- names(d)[grepl("xt011", names(d))][1]
    col_help_adl   <- names(d)[grepl("xt022", names(d))][1]
    col_time_help  <- names(d)[grepl("xt024", names(d))][1]
    col_hrs_day    <- names(d)[grepl("xt025", names(d))][1]
    
    d %>%
      select(
        mergeid, country,
        matches("^xt020d[1-6]$"), matches("^xt020d96$"),
        raw_pall_col  = any_of(col_palliative),
        raw_reason    = any_of(col_reason),
        raw_cod       = any_of(col_cod),
        # Se la diagnostica sopra mostra flag di valuta/unfolding in xt119,
        # restringi questa regex alle sole colonne importo (es. "^xt119_[0-9]$" o "^xt119e$")
        matches("xt119"),
        raw_help_adl  = any_of(col_help_adl),
        raw_time_help = any_of(col_time_help),
        raw_hrs_day   = any_of(col_hrs_day),
        matches("^xt023")
      ) %>%
      mutate(wave_death = w)
  } else {
    tibble()
  }
})

# Verifica rapida su xt020d96 (in SHARE d96 = "None of these")
if ("xt020d96" %in% names(df_eol_raw)) {
  chk_adl <- df_eol_raw %>%
    mutate(across(matches("^xt020d"), ~as.numeric(haven::zap_labels(.)))) %>%
    mutate(sum_1_6 = rowSums(select(., matches("^xt020d[1-6]$")), na.rm = TRUE))
  message(">>> CHECK xt020d96 vs sum(xt020d1..d6) (se xt020d96==1 ha sum_1_6==0, e' 'None of these'):")
  print(table(sum_1_6_gt0 = chk_adl$sum_1_6 > 0, d96 = chk_adl$xt020d96, useNA = "ifany"))
}

df_eol <- df_eol_raw %>%
  mutate(across(-c(mergeid), ~as.numeric(haven::zap_labels(.)))) %>%
  mutate(across(-c(mergeid), ~if_else(. < 0, NA_real_, .))) %>%
  mutate(
    welfare_group = case_when(
      country %in% c(13, 18, 55, 14) ~ "Nordic",
      country %in% c(11, 12, 17, 20, 23, 31) ~ "Continental",
      country %in% c(15, 16, 19, 33, 53, 59) ~ "Southern",
      country %in% c(28, 29, 34, 35, 47, 48, 32, 51, 57, 61, 63) ~ "Eastern",
      TRUE ~ NA_character_
    ),
    palliative_access = case_when(
      raw_pall_col == 1 ~ 1,
      raw_pall_col == 5 ~ 0,
      TRUE ~ NA_real_
    ),
    reason_no_pc = raw_reason,
    cod_trajectory = case_when(
      raw_cod == 1 ~ "Cancer",
      raw_cod %in% c(2, 3, 4, 5) ~ "Organ Failure",
      TRUE ~ "Other"
    ),
    oop_costs = rowSums(select(., matches("xt119")), na.rm = TRUE),
    oop_costs = if_else(if_all(matches("xt119"), is.na), NA_real_, oop_costs),
    
    help_received = case_when(raw_help_adl == 1 ~ 1, raw_help_adl == 5 ~ 0, TRUE ~ NA_real_),
    only_formal_help = if_else(
      rowSums(select(., matches("^xt023")), na.rm = TRUE) > 0 &
        coalesce(xt023d14, 0) == 1 &
        rowSums(select(., matches("^xt023d([1-9]|1[0-3]|1[5-6])$")), na.rm = TRUE) == 0,
      1, 0
    ),
    time_help_cat = case_when(
      help_received == 0 | only_formal_help == 1 ~ 0,
      help_received == 1 ~ as.numeric(raw_time_help),
      TRUE ~ NA_real_
    ),
    help_hrs_day_cont = case_when(
      help_received == 0 | only_formal_help == 1 ~ 0,
      help_received == 1 ~ as.numeric(raw_hrs_day),
      TRUE ~ NA_real_
    ),
    # FIX: somma solo le 6 limitazioni ADL effettive (escludendo xt020d96 = "None of these")
    eol_adl_score = rowSums(select(., matches("^xt020d[1-6]$")), na.rm = TRUE),
    eol_adl_score = if_else(
      if_all(c(matches("^xt020d[1-6]$"), any_of("xt020d96")), is.na),
      NA_real_, eol_adl_score
    )
  ) %>%
  filter(palliative_access == 1 | (palliative_access == 0 & reason_no_pc %in% c(2, 3))) %>%
  filter(!is.na(palliative_access), !is.na(welfare_group)) %>%
  mutate(
    welfare_group = factor(welfare_group, levels = c("Continental", "Eastern", "Nordic", "Southern")),
    covid_period  = factor(if_else(wave_death == 9, "During COVID-19", "Pre-COVID-19"),
                           levels = c("Pre-COVID-19", "During COVID-19"))
  )

message(">>> Target deceased cohort identified: ", nrow(df_eol))

# ------------------------------------------------------------------------------
# 2. EUROSTAT PPP & SHADOW WAGES (PORTATI A MONTE PRIMA DI PYTHON)
# ------------------------------------------------------------------------------
share_iso_map <- data.frame(
  country = c(11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 28, 29, 31, 32, 33, 34, 35, 47, 48, 51, 53, 55, 57, 59, 61, 63),
  geo     = c("AT", "DE", "SE", "NL", "ES", "IT", "FR", "DK", "EL", "CH", "BE", "CZ", "PL", "LU", "HU", "PT", "SI", "EE", "HR", "LT", "BG", "CY", "FI", "LV", "MT", "RO", "SK")
)

df_eurostat <- read.csv(file.path(input_dir, "prc_ppp_ind$defaultview_linear_2_0.csv"), stringsAsFactors = FALSE)
ppp_indices <- df_eurostat %>%
  filter(na_item == "PLI_EU27_2020", ppp_cat == "A01", TIME_PERIOD %in% 2017:2021) %>%
  group_by(geo) %>%
  summarise(ppp_idx = mean(OBS_VALUE, na.rm = TRUE) / 100, .groups = "drop") %>%
  inner_join(share_iso_map, by = "geo") %>%
  select(country, ppp_idx)

df_lci <- read.csv(file.path(input_dir, "lc_lci_lev$defaultview_linear_2_0.csv"), stringsAsFactors = FALSE)
message(">>> Available NACE sectors in Eurostat LCI: ", paste(unique(df_lci$nace_r2), collapse = ", "))

extract_wage <- function(lci_df, sector_code) {
  lci_df %>%
    filter(TIME_PERIOD == 2020, nace_r2 == sector_code, unit == "EUR",
           lcstruct %in% c("TOTAL", "D1", "D11")) %>%
    arrange(geo, factor(lcstruct, levels = c("TOTAL", "D1", "D11"))) %>%
    group_by(geo) %>%
    slice(1) %>%
    ungroup() %>%
    inner_join(share_iso_map, by = "geo") %>%
    select(country, wage = OBS_VALUE)
}

wage_bsxo <- extract_wage(df_lci, "B-S_X_O") %>% rename(hourly_wage_bsxo = wage)
wage_q    <- extract_wage(df_lci, "Q")       %>% rename(hourly_wage_q = wage)

# Proxy Good Method: preferisce settore Q (Human health & social work) se presente,
# con fallback a B-S_X_O e salvataggio di entrambi per sensitivity in Appendice
shadow_wages <- share_iso_map %>%
  select(country) %>%
  left_join(wage_q, by = "country") %>%
  left_join(wage_bsxo, by = "country") %>%
  mutate(
    hourly_wage_bsxo = coalesce(as.numeric(hourly_wage_bsxo), 15.0),
    hourly_wage      = coalesce(as.numeric(hourly_wage_q), hourly_wage_bsxo)
  )

# ------------------------------------------------------------------------------
# 3. GV_IMPUTATIONS (TUTTE E 5 LE IMPLICAT + FIX CODICI NEGATIVI!)
# ------------------------------------------------------------------------------
message(">>> 2. Ingesting ALL 5 implicats of SHARE gv_imputations (Waves 6-8)...")
files_gv_imp <- dir_ls(path = input_dir, regexp = "sharew.*_gv_imputations\\.dta$")

df_imputations <- map_dfr(files_gv_imp, function(f) {
  w <- as.numeric(str_extract(f, "(?<=sharew)\\d+"))
  if (!is.na(w) && w %in% c(6, 7, 8)) {
    read_dta(f) %>%
      select(mergeid, implicat, thinc2, hnetw, isced, age, gender, mstat, nchild,
             exrate, otrf, fdistress, chronic) %>%
      mutate(wave = w)
  } else {
    tibble()
  }
}) %>%
  mutate(across(-c(mergeid), ~as.numeric(haven::zap_labels(.))))

last_wave_imp <- df_imputations %>%
  distinct(mergeid, wave) %>%
  inner_join(select(df_eol, mergeid, wave_death), by = "mergeid") %>%
  filter(wave < wave_death) %>%
  group_by(mergeid) %>%
  summarise(max_wave = max(wave), .groups = "drop")

df_imp_last <- df_imputations %>%
  inner_join(last_wave_imp, by = c("mergeid", "wave" = "max_wave")) %>%
  mutate(
    # FIX CRITICO: pulire i codici missing negativi SHARE su tutte le variabili
    # (ECCETTO hnetw che puo' essere legittimamente negativo per debiti!)
    nchild    = if_else(nchild < 0, NA_real_, nchild),
    age       = if_else(age < 0, NA_real_, age),
    gender    = if_else(gender %in% c(1, 2), gender, NA_real_),
    mstat     = if_else(mstat %in% 1:6, mstat, NA_real_),
    isced     = if_else(isced %in% 0:6, isced, NA_real_),
    otrf      = if_else(otrf < 0, NA_real_, otrf),
    fdistress = if_else(fdistress %in% 1:4, fdistress, NA_real_),
    chronic   = if_else(chronic < 0, NA_real_, chronic),
    thinc2    = if_else(thinc2 < 0, NA_real_, thinc2),
    exrate    = if_else(exrate <= 0, NA_real_, exrate)
  )

# Diagnostica immediata sui range puliti (implicat == 1)
message(">>> DIAGNOSTICA POST-CLEANING (implicat 1):")
df_chk <- filter(df_imp_last, implicat == 1)
print(summary(select(df_chk, fdistress, otrf, mstat, isced, chronic, nchild, hnetw)))

# ------------------------------------------------------------------------------
# 4. MULTIPLE IMPUTATION COMBINATA (SHARE implicat 1..5 + MICE PMM)
# ------------------------------------------------------------------------------
stochastic_category_to_days <- function(cat_vec) {
  n <- length(cat_vec)
  days <- numeric(n)
  for (i in seq_len(n)) {
    c_val <- as.integer(round(cat_vec[i]))
    if (is.na(c_val) || c_val <= 0) days[i] <- 0
    else if (c_val == 1) days[i] <- sample(1:29, 1)
    else if (c_val == 2) days[i] <- sample(30:89, 1)
    else if (c_val == 3) days[i] <- sample(90:179, 1)
    else if (c_val == 4) days[i] <- sample(180:364, 1)
    else                 days[i] <- 365
  }
  days
}

all_imputed_list <- list()
m_counter <- 0

for (imp_share in 1:5) {
  message(sprintf(">>> Processing SHARE implicat %d/5...", imp_share))
  
  df_raw_m <- df_eol %>%
    inner_join(filter(df_imp_last, implicat == imp_share), by = "mergeid") %>%
    left_join(ppp_indices, by = "country") %>%
    left_join(shadow_wages, by = "country") %>%
    mutate(
      ppp_idx       = coalesce(ppp_idx, 1),
      exrate        = coalesce(exrate, 1),
      oop_costs_eur = oop_costs / exrate,
      oop_costs_ppp_raw = oop_costs_eur / ppp_idx,
      owner         = case_when(is.na(otrf) ~ NA_real_, otrf == 1 ~ 1, TRUE ~ 0),
      fdistress_inv = 5 - fdistress # Ora garantito in [1, 4]
    ) %>%
    select(
      mergeid, country, wave_death, covid_period, reason_no_pc,
      ppp_idx, hourly_wage, hourly_wage_bsxo,
      age, gender, isced, mstat, nchild, thinc2, hnetw, eol_adl_score,
      cod_trajectory, welfare_group, palliative_access,
      owner, fdistress_inv, chronic,
      time_help_cat, help_hrs_day_cont, oop_costs_ppp_raw
    )
  
  if (imp_share == 1) {
    miss_pct <- round(sapply(df_raw_m, function(x) mean(is.na(x)) * 100), 2)
    message(">>> Missingness Audit (%):")
    print(miss_pct[miss_pct > 0])
  }
  
  # Colonne da escludere dai predittori MICE (ID, metadata e reason_no_pc che e' NA per tutti i trattati)
  meta_cols <- c("mergeid", "country", "wave_death", "reason_no_pc", "hourly_wage", "hourly_wage_bsxo")
  df_for_mice <- df_raw_m %>%
    select(-all_of(meta_cols)) %>%
    mutate(across(where(is.character), as.factor))
  
  mice_obj <- mice(
    df_for_mice,
    m = M_PER_SHARE_IMP,
    method = "pmm",
    seed = 2026 + imp_share * 100,
    printFlag = FALSE
  )
  
  for (k in seq_len(M_PER_SHARE_IMP)) {
    m_counter <- m_counter + 1
    set.seed(2026 + m_counter)
    
    df_comp <- bind_cols(select(df_raw_m, all_of(meta_cols)), complete(mice_obj, k))
    
    # Calcolo coerente delle ore annuali (una sola estrazione stocastica per dataset m ->
    # propaga l'incertezza di interval-censoring in B nelle Rubin's Rules!)
    days_vec <- stochastic_category_to_days(df_comp$time_help_cat)
    q99_oop  <- quantile(df_comp$oop_costs_ppp_raw, 0.99, na.rm = TRUE)
    
    df_ready <- df_comp %>%
      mutate(
        imp_m = m_counter,
        gender = if_else(gender == 2, "Female", "Male"),
        # FIX: mstat == 2 (Registered partnership) e' Partnered!
        mstat  = if_else(mstat %in% c(1, 2), "Partnered", "Single"),
        # FIX: collassa ISCED in 3 livelli (elimina la cella 0 su ISCED 6 Untreated)
        isced_3cat = case_when(
          isced <= 2 ~ "Low",
          isced <= 4 ~ "Medium",
          TRUE       ~ "High"
        ),
        annual_care_hours = pmin(days_vec * help_hrs_day_cont, MAX_HOURS_YEAR),
        # Winsorizzazione a monte al 99° percentile sull'outcome grezzo -> preserva additivita' esatta
        oop_costs_ppp     = pmin(pmax(oop_costs_ppp_raw, 0), q99_oop),
        informal_ppp      = (annual_care_hours * hourly_wage) / ppp_idx,
        total_burden_ppp  = oop_costs_ppp + informal_ppp
      ) %>%
      select(-time_help_cat, -help_hrs_day_cont)
    
    all_imputed_list[[m_counter]] <- df_ready
  }
}

df_all_m <- bind_rows(all_imputed_list)
out_csv  <- file.path(output_dir, "share_prepared_all_m.csv")
write.csv(df_all_m, out_csv, row.names = FALSE)
message(sprintf(">>> STEP 1 COMPLETE: Exported %d imputed datasets (%d rows total) to %s",
                m_counter, nrow(df_all_m), out_csv))