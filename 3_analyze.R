# ==============================================================================
# STEP 3
# Input:  aipw_results_all_m.csv (output of 2_generate.py)
# Output: All Main Tables (1-4), Figures (1-6), and Appendix Tables/Figures (A-E)
# ==============================================================================
rm(list = ls()); gc()
set.seed(2026)

pkgs <- c("dplyr", "tidyr", "stringr", "purrr", "estimatr", "modelsummary",
          "ggplot2", "broom", "scales", "sensemakr", "grf", "glmnet", "patchwork")
for (p in pkgs) if (!require(p, character.only = TRUE)) install.packages(p)

output_dir <- "/Users/pietro/Desktop/Sant'Anna/Ricerca/SHARE/EHEW2026"
df_raw <- read.csv(file.path(output_dir, "aipw_results_all_m.csv"))

# ==============================================================================
# 0. FACTOR SETUP & CROSS-FITTED LOG-LOSS PROPENSITY SCORE CALIBRATION
# ==============================================================================
df_raw <- df_raw %>%
  group_by(imp_m) %>%
  mutate(
    wealth_quartile = factor(ntile(hnetw, 4), labels = c("Q1 (Poorest)", "Q2", "Q3", "Q4 (Richest)")),
    cod_trajectory  = factor(cod_trajectory, levels = c("Cancer", "Organ Failure", "Other")),
    welfare_group   = factor(welfare_group,  levels = c("Continental", "Eastern", "Nordic", "Southern")),
    isced_3cat      = factor(isced_3cat,     levels = c("Low", "Medium", "High")),
    gender          = factor(gender,         levels = c("Female", "Male")),
    mstat           = factor(mstat,          levels = c("Partnered", "Single")),
    covid_period    = factor(covid_period,   levels = c("Pre-COVID-19", "During COVID-19")),
    thinc2_asinh    = asinh(thinc2),
    hnetw_asinh     = asinh(hnetw),
    at_cap_24_7     = as.numeric(annual_care_hours >= 5800),
    pos_oop         = as.numeric(oop_costs_ppp > 0),
    pos_hours       = as.numeric(annual_care_hours > 0),
    log_oop         = log1p(oop_costs_ppp),
    log_hours       = log1p(annual_care_hours),
    log_total       = log1p(total_burden_ppp),
    oop_costs_eur   = oop_costs_ppp * ppp_idx,
    che_10          = if_else(thinc2 > 0, as.numeric(oop_costs_eur >= 0.10 * thinc2), NA_real_),
    che_25          = if_else(thinc2 > 0, as.numeric(oop_costs_eur >= 0.25 * thinc2), NA_real_)
  ) %>%
  ungroup()

imp_ids   <- sort(unique(df_raw$imp_m))
M         <- length(imp_ids)
STARS_VEC <- c("+" = 0.10, "*" = 0.05, "**" = 0.01, "***" = 0.001)

rhs_ctrl <- "cod_trajectory + welfare_group + wealth_quartile + age + gender + mstat + eol_adl_score + owner + fdistress_inv + chronic + covid_period"
rhs_ps   <- "welfare_group + gender + isced_3cat + mstat + cod_trajectory + owner + covid_period + age + nchild + thinc2_asinh + hnetw_asinh + eol_adl_score + fdistress_inv + chronic"

calc_auc <- function(y, p) {
  r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

message(">>> 0. Calibrating 5-fold cross-fitted Ridge propensity scores (binomial deviance)...")
calibrate_one_m <- function(d, m_id) {
  set.seed(2026 + m_id)
  strat <- interaction(d$palliative_access, d$welfare_group, drop = TRUE)
  folds <- integer(nrow(d))
  for (lv in levels(strat)) {
    idx <- which(strat == lv)
    folds[idx] <- sample(rep(1:5, length.out = length(idx)))
  }
  
  X_ps  <- model.matrix(as.formula(paste("~", rhs_ps, "- 1")), data = d)
  y_ps  <- d$palliative_access
  e_new <- numeric(nrow(d))
  
  for (k in 1:5) {
    tr <- folds != k; va <- folds == k
    cv_fit <- cv.glmnet(
      x = X_ps[tr, , drop = FALSE], y = y_ps[tr],
      family = "binomial", alpha = 0, type.measure = "deviance", nfolds = 5
    )
    e_new[va] <- as.numeric(predict(cv_fit, newx = X_ps[va, , drop = FALSE],
                                    s = "lambda.min", type = "response"))
  }
  
  e_clip <- pmin(pmax(e_new, 0.05), 0.95)
  a      <- d$palliative_access
  hx     <- e_clip * (1 - e_clip)
  mhx    <- mean(hx)
  p0     <- mean(1 - a)
  
  aipw <- function(y, m1, m0) (m1 - m0) + (a / e_clip) * (y - m1) - ((1 - a) / (1 - e_clip)) * (y - m0)
  dr_ato <- function(y, m1, m0) (hx / mhx) * (m1 - m0) + (a * (1 - e_clip) / mhx) * (y - m1) - ((1 - a) * e_clip / mhx) * (y - m0)
  dr_atc <- function(y, m1) ((1 - a) / p0) * (m1 - y) + (a / p0) * ((1 - e_clip) / e_clip) * (y - m1)
  
  if (m_id == 1) {
    message(sprintf("   [PS Diag m=1] OOF AUC = %.4f | Brier = %.4f | e_hat range = [%.3f, %.3f] | clipped = %.1f%%",
                    calc_auc(y_ps, e_new), mean((y_ps - e_new)^2),
                    min(e_new), max(e_new), mean(e_new < 0.05 | e_new > 0.95) * 100))
  }
  
  d %>%
    mutate(
      e_hat_raw     = e_new,
      e_hat         = e_clip,
      hx            = hx,
      w_ipw         = if_else(a == 1, 1 / e_clip, 1 / (1 - e_clip)),
      w_ato         = if_else(a == 1, 1 - e_clip, e_clip),
      # DR-ATE pseudo-outcomes
      psi_oop       = aipw(oop_costs_ppp, mu1_oop, mu0_oop),
      psi_hours     = aipw(annual_care_hours, mu1_hrs, mu0_hrs),
      psi_inf       = aipw(informal_ppp, mu1_inf, mu0_inf),
      psi_total     = aipw(total_burden_ppp, mu1_tot, mu0_tot),
      # DR-ATO pseudo-outcomes (Li, Morgan & Zaslavsky, 2018)
      psi_ato_oop   = dr_ato(oop_costs_ppp, mu1_oop, mu0_oop),
      psi_ato_hours = dr_ato(annual_care_hours, mu1_hrs, mu0_hrs),
      psi_ato_inf   = dr_ato(informal_ppp, mu1_inf, mu0_inf),
      psi_ato_total = dr_ato(total_burden_ppp, mu1_tot, mu0_tot),
      # DR-ATC pseudo-outcomes (Hahn, 1998)
      psi_atc_oop   = dr_atc(oop_costs_ppp, mu1_oop),
      psi_atc_hours = dr_atc(annual_care_hours, mu1_hrs),
      psi_atc_inf   = dr_atc(informal_ppp, mu1_inf),
      psi_atc_total = dr_atc(total_burden_ppp, mu1_tot)
    )
}

df_all <- map_dfr(imp_ids, ~ calibrate_one_m(filter(df_raw, imp_m == .x), .x))
write.csv(df_all, file.path(output_dir, "aipw_results_all_m_recal.csv"), row.names = FALSE)

df_m1   <- filter(df_all, imp_m == 1)
n_per_m <- nrow(df_m1)
message(sprintf(">>> Ready: M = %d imputed datasets, N = %d per dataset.", M, n_per_m))

# ==============================================================================
# 0B. RUBIN'S RULES POOLING (BARNARD-RUBIN DF) & LABEL HELPERS
# ==============================================================================
pool_rubin_tidy <- function(tidy_list) {
  df_stack <- bind_rows(tidy_list, .id = "imp_idx")
  M_loc <- length(tidy_list)
  
  df_stack %>%
    group_by(term) %>%
    summarise(
      B        = ifelse(M_loc > 1, var(estimate, na.rm = TRUE), 0),
      est_mean = mean(estimate, na.rm = TRUE),
      U_bar    = mean(std.error^2, na.rm = TRUE),
      v_com    = mean(df, na.rm = TRUE),
      .groups  = "drop"
    ) %>%
    rename(estimate = est_mean) %>%
    mutate(
      B         = coalesce(B, 0),
      T_var     = U_bar + (1 + 1 / M_loc) * B,
      std.error = sqrt(T_var),
      r_ratio   = ifelse(U_bar > 0, ((1 + 1 / M_loc) * B) / U_bar, 0),
      lambda    = ifelse(T_var > 0, ((1 + 1 / M_loc) * B) / T_var, 0),
      v_old     = ifelse(lambda > 1e-12, (M_loc - 1) / (lambda^2), Inf),
      v_obs     = ((v_com + 1) / (v_com + 3)) * v_com * (1 - lambda),
      df_br     = ifelse(is.finite(v_old), (v_old * v_obs) / (v_old + v_obs), v_com),
      statistic = estimate / std.error,
      p.value   = 2 * pt(-abs(statistic), df = pmax(df_br, 1)),
      t_crit    = qt(0.975, df = pmax(df_br, 1)),
      conf.low  = estimate - t_crit * std.error,
      conf.high = estimate + t_crit * std.error,
      fmi       = (r_ratio + 2 / (df_br + 3)) / (r_ratio + 1)
    )
}

as_ms_list <- function(pooled_df, n_obs) {
  out <- list(
    tidy   = select(pooled_df, term, estimate, std.error, statistic, p.value, conf.low, conf.high),
    glance = data.frame(Num.Obs. = n_obs, Imputations = M)
  )
  class(out) <- "modelsummary_list"
  out
}

clean_labels <- function(x) {
  x %>%
    str_replace_all("cod_trajectory", "Disease: ") %>%
    str_replace_all("wealth_quartile", "Wealth: ") %>%
    str_replace_all("welfare_group", "Welfare: ") %>%
    str_replace_all("genderMale", "Patient Gender: Male") %>%
    str_replace_all("mstatSingle", "Marital: Single") %>%
    str_replace_all("^age$", "Age") %>%
    str_replace_all("eol_adl_score", "ADL Dependency Score") %>%
    str_replace_all("fdistress_inv", "Financial Distress") %>%
    str_replace_all("^owner$", "Home Owner: Yes") %>%
    str_replace_all("^chronic$", "Comorbidities") %>%
    str_replace_all("covid_periodDuring COVID-19", "COVID-19 Pandemic")
}

# ==============================================================================
# 1. DESCRIPTIVES (TABLE A1), ESS DIAGNOSTICS, OVERLAP & BALANCE LOVE PLOT
# ==============================================================================
message(">>> 1. Exporting Descriptives, ESS Diagnostics, Overlap & Balance Love Plot...")

ess_diag <- df_m1 %>%
  group_by(welfare_group, palliative_access) %>%
  summarise(
    N                     = n(),
    ESS_IPW               = round((sum(w_ipw)^2) / sum(w_ipw^2), 1),
    ESS_ATO               = round((sum(w_ato)^2) / sum(w_ato^2), 1),
    Max_w_IPW             = round(max(w_ipw), 2),
    Pct_at_Cap_Unweighted = round(mean(annual_care_hours >= 5800) * 100, 1),
    Pct_at_Cap_IPW        = round(weighted.mean(annual_care_hours >= 5800, w_ipw) * 100, 1),
    Mean_OOP_Unweighted   = round(mean(oop_costs_ppp), 1),
    Mean_OOP_IPW          = round(weighted.mean(oop_costs_ppp, w_ipw), 1),
    .groups = "drop"
  )
write.csv(ess_diag, file.path(output_dir, "Diagnostic_ESS_by_Welfare.csv"), row.names = FALSE)

# Table A1: Empirical Descriptives (m=1)
df_desc_emp <- df_m1 %>%
  mutate(
    Palliative_Care = factor(if_else(palliative_access == 1, "Treated (A=1)", "Untreated (A=0)")),
    Homeowner       = factor(if_else(owner == 1, "Yes", "No"), levels = c("No", "Yes"))
  ) %>%
  select(
    Palliative_Care,
    Age = age, Gender = gender, Marital_Status = mstat, Education = isced_3cat,
    Children_N = nchild, Homeowner, Financial_Distress = fdistress_inv,
    Comorbidities_N = chronic, Wealth_Quartile = wealth_quartile,
    Welfare_Regime = welfare_group, Cause_of_Death = cod_trajectory,
    ADL_Dependency_Score = eol_adl_score, COVID_Period = covid_period,
    Shadow_Hourly_Wage_Euro = hourly_wage,
    Observed_OOP_Costs_PPS = oop_costs_ppp, Observed_Care_Hours = annual_care_hours
  )
datasummary_balance(
  ~ Palliative_Care, data = df_desc_emp, dinm = FALSE,
  title  = "Appendix Table A1: Baseline Characteristics and Observed Outcomes (Empirical Cohort, m=1)",
  output = file.path(output_dir, "Table_A2_Empirical_Descriptives.docx")
)

# Overlap Plot
p_overlap <- ggplot(df_m1, aes(x = e_hat_raw, fill = factor(palliative_access, labels = c("Standard Care (A=0)", "Palliative Care (A=1)")))) +
  geom_density(alpha = 0.45, linewidth = 0.8, bounds = c(0, 1)) +
  geom_vline(xintercept = c(0.05, 0.95), linetype = "dashed", color = "black") +
  facet_wrap(~ welfare_group, scales = "free_y") +
  scale_fill_manual(values = c("Standard Care (A=0)" = "#2c3e50", "Palliative Care (A=1)" = "#e74c3c")) +
  labs(x = "Estimated Propensity Score P(A=1 | X)", y = "Density", fill = "") +
  theme_minimal(base_size = 13) + theme(legend.position = "top")
ggsave(file.path(output_dir, "Appendix_Fig0_Propensity_Overlap.png"), p_overlap, width = 10, height = 6, dpi = 300, bg = "white")

# Covariate Balance Love Plot
X_bal <- model.matrix(as.formula(paste("~", rhs_ctrl, "- 1")), data = df_m1)
calc_smd <- function(x, a, w) {
  w1 <- w[a == 1] / sum(w[a == 1]); w0 <- w[a == 0] / sum(w[a == 0])
  m1 <- sum(w1 * x[a == 1]);        m0 <- sum(w0 * x[a == 0])
  v1 <- sum(w1 * (x[a == 1] - m1)^2); v0 <- sum(w0 * (x[a == 0] - m0)^2)
  abs(m1 - m0) / sqrt(0.5 * (v1 + v0) + 1e-12)
}
smd_df <- map_dfr(colnames(X_bal), function(col) {
  x <- X_bal[, col]; a <- df_m1$palliative_access
  tibble(Covariate = clean_labels(col),
         Unweighted  = calc_smd(x, a, rep(1, length(a))),
         IPW         = calc_smd(x, a, df_m1$w_ipw),
         Overlap_ATO = calc_smd(x, a, df_m1$w_ato))
})
message(sprintf("   [Balance] Max |SMD| -> Unweighted: %.3f | IPW: %.3f | Overlap ATO: %.3f",
                max(smd_df$Unweighted), max(smd_df$IPW), max(smd_df$Overlap_ATO)))

p_love <- smd_df %>%
  pivot_longer(-Covariate, names_to = "Weighting", values_to = "Abs_SMD") %>%
  mutate(Weighting = factor(Weighting, levels = c("Unweighted", "IPW", "Overlap_ATO"))) %>%
  ggplot(aes(x = Abs_SMD, y = reorder(Covariate, Abs_SMD), color = Weighting, shape = Weighting)) +
  geom_vline(xintercept = 0.10, linetype = "dashed", color = "#c0392b", linewidth = 0.8) +
  geom_point(size = 3) +
  scale_color_manual(values = c("Unweighted" = "#7f8c8d", "IPW" = "#2980b9", "Overlap_ATO" = "#27ae60")) +
  labs(x = "Absolute Standardized Mean Difference (|SMD|)", y = "", color = "", shape = "") +
  theme_minimal(base_size = 13) + theme(legend.position = "top", panel.grid.minor = element_blank())
ggsave(file.path(output_dir, "Appendix_Fig0b_Balance_LovePlot.png"), p_love, width = 9.5, height = 6.5, dpi = 300, bg = "white")

# ==============================================================================
# 2. MAIN TABLE 1: GLOBAL CAUSAL EFFECTS + SYMMETRIC SHIFT PLOTS (FIGS 2-4)
# ==============================================================================
message(">>> 2. Computing Table 1 (Global Effects) & Figures 2-4 (IPW Shift Densities)...")

fit_mean_psi <- function(col_psi, label, panel) {
  tidies <- map(imp_ids, function(m) {
    d <- filter(df_all, imp_m == m)
    tidy(lm_robust(as.formula(paste(col_psi, "~ 1")), data = d, clusters = country, se_type = "CR2"))
  })
  pool_rubin_tidy(tidies) %>% mutate(Panel = panel, Estimand = label)
}

fit_twopart <- function(y_col, label, subset_pos = NULL) {
  tidies <- map(imp_ids, function(m) {
    d <- filter(df_all, imp_m == m)
    if (!is.null(subset_pos)) d <- filter(d, .data[[subset_pos]] > 0)
    tidy(lm_robust(as.formula(paste(y_col, "~ palliative_access +", rhs_ctrl)),
                   data = d, weights = w_ato, clusters = country, se_type = "CR2")) %>%
      filter(term == "palliative_access")
  })
  pool_rubin_tidy(tidies) %>% mutate(Panel = "B. Skewness-Adjusted (Two-Part & Log, ATO-WLS)", Estimand = label)
}

fit_cap_global <- function(w_col, label) {
  tidies <- map(imp_ids, function(m) {
    d <- filter(df_all, imp_m == m) %>%
      group_by(palliative_access) %>% mutate(wn = .data[[w_col]] / mean(.data[[w_col]])) %>% ungroup()
    tidy(lm_robust(at_cap_24_7 ~ palliative_access, data = d, weights = wn,
                   clusters = country, se_type = "CR2")) %>%
      filter(term == "palliative_access")
  })
  pool_rubin_tidy(tidies) %>% mutate(Panel = "B. Skewness-Adjusted (Two-Part & Log, ATO-WLS)", Estimand = label)
}

table1_global <- bind_rows(
  fit_mean_psi("psi_oop",       "DR-ATE: OOP Costs (PPS €)",         "A1. Levels — DR-ATE (Universal)"),
  fit_mean_psi("psi_hours",     "DR-ATE: Informal Care (Hours)",     "A1. Levels — DR-ATE (Universal)"),
  fit_mean_psi("psi_inf",       "DR-ATE: Shadow Value (PPS €)",      "A1. Levels — DR-ATE (Universal)"),
  fit_mean_psi("psi_total",     "DR-ATE: Net Total Burden (PPS €)",  "A1. Levels — DR-ATE (Universal)"),
  fit_mean_psi("psi_ato_oop",   "DR-ATO: OOP Costs (PPS €)",         "A2. Levels — DR-ATO (Overlap)"),
  fit_mean_psi("psi_ato_hours", "DR-ATO: Informal Care (Hours)",     "A2. Levels — DR-ATO (Overlap)"),
  fit_mean_psi("psi_ato_inf",   "DR-ATO: Shadow Value (PPS €)",      "A2. Levels — DR-ATO (Overlap)"),
  fit_mean_psi("psi_ato_total", "DR-ATO: Net Total Burden (PPS €)",  "A2. Levels — DR-ATO (Overlap)"),
  fit_mean_psi("psi_atc_oop",   "DR-ATC: OOP Costs (PPS €)",         "A3. Levels — DR-ATC (Unmet Need)"),
  fit_mean_psi("psi_atc_hours", "DR-ATC: Informal Care (Hours)",     "A3. Levels — DR-ATC (Unmet Need)"),
  fit_mean_psi("psi_atc_total", "DR-ATC: Net Total Burden (PPS €)",  "A3. Levels — DR-ATC (Unmet Need)"),
  fit_twopart("pos_oop",   "Extensive Margin: P(OOP > 0)"),
  fit_twopart("pos_hours", "Extensive Margin: P(Care Hours > 0)"),
  fit_twopart("log_oop",   "Log-Scale: log(1 + OOP)"),
  fit_twopart("log_hours", "Log-Scale: log(1 + Care Hours)"),
  fit_twopart("log_total", "Log-Scale: log(1 + Net Burden)"),
  fit_twopart("log_total", "Intensive Margin: log(Net Burden | >0)", "total_burden_ppp"),
  fit_cap_global("w_ato",  "Extreme Tail: P(Care >= 16h/day, ATO)")
) %>%
  select(Panel, Estimand, estimate, std.error, conf.low, conf.high, p.value, fmi)
write.csv(table1_global, file.path(output_dir, "Table_1_FINAL_Global_Effects.csv"), row.names = FALSE)

# Symmetric IPW-Weighted Density Plots (bounded >= 0)
plot_ipw_shift <- function(df_in, y_col, x_label, file_name) {
  p99 <- quantile(df_in[[y_col]], 0.99, na.rm = TRUE)
  df_p <- df_in %>%
    filter(.data[[y_col]] <= p99) %>%
    mutate(Cohort = factor(if_else(palliative_access == 1, "Palliative Care (Y1)", "Standard Care (Y0)"),
                           levels = c("Standard Care (Y0)", "Palliative Care (Y1)"))) %>%
    group_by(Cohort) %>% mutate(w_norm = w_ipw / sum(w_ipw)) %>% ungroup()
  
  p <- ggplot(df_p, aes(x = .data[[y_col]], weight = w_norm, fill = Cohort, color = Cohort)) +
    geom_density(alpha = 0.35, linewidth = 1.1, adjust = 1.4, bounds = c(0, p99)) +
    scale_fill_manual(values = c("Standard Care (Y0)" = "#2c3e50", "Palliative Care (Y1)" = "#e74c3c")) +
    scale_color_manual(values = c("Standard Care (Y0)" = "#2c3e50", "Palliative Care (Y1)" = "#e74c3c")) +
    scale_x_continuous(labels = comma, limits = c(0, p99)) +
    labs(x = x_label, y = "IPW-Weighted Density", fill = "", color = "") +
    theme_minimal(base_size = 14) + theme(legend.position = "top", panel.grid.minor = element_blank())
  ggsave(file.path(output_dir, file_name), p, width = 9, height = 6, dpi = 300, bg = "white")
}
plot_ipw_shift(df_all, "oop_costs_ppp",     "OOP Costs (PPS €)",                     "Figure_2_Shift_OOP.png")
plot_ipw_shift(df_all, "annual_care_hours", "Total Annual Caregiving Hours",         "Figure_3_Shift_Hours.png")
plot_ipw_shift(df_all, "informal_ppp",      "Shadow Value of Informal Care (PPS €)", "Figure_4_Shift_Informal_Value.png")

# ==============================================================================
# 3. TABLE 2 (STRUCTURAL), TABLE 3 & A5 (SUBGROUPS), TABLE A3 (BLP) & FIGURE 1
# ==============================================================================
message(">>> 3. Computing Structural Burden (Table 2), Subgroups (Table 3/A5), BLP (Table A3) & Fig 1...")

fit_main_struct <- function(y_col) {
  tidies <- map(imp_ids, function(m) {
    d <- filter(df_all, imp_m == m)
    tidy(lm_robust(as.formula(paste(y_col, "~ palliative_access +", rhs_ctrl)),
                   data = d, clusters = country, se_type = "CR2"))
  })
  pool_rubin_tidy(tidies)
}
struct_oop <- fit_main_struct("oop_costs_ppp")
struct_hrs <- fit_main_struct("annual_care_hours")
struct_tot <- fit_main_struct("total_burden_ppp")

modelsummary(
  list("OOP Costs (PPS €)" = as_ms_list(struct_oop, n_per_m),
       "Care (Hours)"      = as_ms_list(struct_hrs, n_per_m),
       "Net Burden (PPS €)" = as_ms_list(struct_tot, n_per_m)),
  estimate  = "{estimate}{stars}",
  statistic = "({std.error})",
  stars     = STARS_VEC,
  title     = "Table 2: Structural Determinants of End-of-Life Economic Burden (Pooled CR2 OLS, SE in parentheses)",
  output    = file.path(output_dir, "Table_2B_FINAL_Structural_Determinants.docx")
)

# Stratified DR-ATO & DR-ATE Subgroups
calc_subgroup_dr <- function(group_col, groups) {
  map_dfr(groups, function(g) {
    n1 <- sum(df_m1[[group_col]] == g & df_m1$palliative_access == 1)
    n0 <- sum(df_m1[[group_col]] == g & df_m1$palliative_access == 0)
    map_dfr(list(
      c("psi_ato_oop",   "DR-ATO", "OOP (PPS €)"),
      c("psi_ato_hours", "DR-ATO", "Care (Hours)"),
      c("psi_ato_total", "DR-ATO", "Net Burden (PPS €)"),
      c("psi_oop",       "DR-ATE", "OOP (PPS €)"),
      c("psi_hours",     "DR-ATE", "Care (Hours)"),
      c("psi_total",     "DR-ATE", "Net Burden (PPS €)")
    ), function(spec) {
      tidies <- map(imp_ids, function(m) {
        sub <- filter(df_all, imp_m == m, .data[[group_col]] == g)
        if (spec[2] == "DR-ATO") {
          sub <- sub %>%
            mutate(
              mhx = mean(hx),
              val = case_when(
                spec[3] == "OOP (PPS €)"  ~ (hx/mhx)*(mu1_oop-mu0_oop) + (palliative_access*(1-e_hat)/mhx)*(oop_costs_ppp-mu1_oop) - ((1-palliative_access)*e_hat/mhx)*(oop_costs_ppp-mu0_oop),
                spec[3] == "Care (Hours)" ~ (hx/mhx)*(mu1_hrs-mu0_hrs) + (palliative_access*(1-e_hat)/mhx)*(annual_care_hours-mu1_hrs) - ((1-palliative_access)*e_hat/mhx)*(annual_care_hours-mu0_hrs),
                TRUE                      ~ (hx/mhx)*(mu1_tot-mu0_tot) + (palliative_access*(1-e_hat)/mhx)*(total_burden_ppp-mu1_tot) - ((1-palliative_access)*e_hat/mhx)*(total_burden_ppp-mu0_tot)
              )
            )
          fit <- lm_robust(val ~ 1, data = sub, clusters = country, se_type = "CR2")
        } else {
          fit <- lm_robust(as.formula(paste(spec[1], "~ 1")), data = sub, clusters = country, se_type = "CR2")
        }
        tidy(fit)
      })
      pool_rubin_tidy(tidies) %>%
        mutate(Axis = group_col, Subgroup = g, N_treated = n1, N_control = n0,
               Method = spec[2], Outcome = spec[3])
    })
  })
}

table2_subgroups <- bind_rows(
  calc_subgroup_dr("welfare_group",  c("Continental", "Eastern", "Nordic", "Southern")),
  calc_subgroup_dr("cod_trajectory", c("Cancer", "Organ Failure", "Other")),
  calc_subgroup_dr("covid_period",   c("Pre-COVID-19", "During COVID-19"))
) %>%
  select(Axis, Subgroup, N_treated, N_control, Method, Outcome, estimate, std.error, conf.low, conf.high, p.value)
write.csv(table2_subgroups, file.path(output_dir, "Table_2_FINAL_Subgroup_DR_ATO_ATE.csv"), row.names = FALSE)

# Appendix Table A3: BLP of CATE on DR-ATO pseudo-outcomes
fit_blp <- function(y_col) {
  tidies <- map(imp_ids, function(m) {
    d <- filter(df_all, imp_m == m)
    tidy(lm_robust(as.formula(paste(y_col, "~", rhs_ctrl)), data = d, clusters = country, se_type = "CR2"))
  })
  pool_rubin_tidy(tidies)
}
modelsummary(
  list("DR-ATO Δ OOP (PPS €)"        = as_ms_list(fit_blp("psi_ato_oop"), n_per_m),
       "DR-ATO Δ Care (Hours)"       = as_ms_list(fit_blp("psi_ato_hours"), n_per_m),
       "DR-ATO Δ Net Burden (PPS €)" = as_ms_list(fit_blp("psi_ato_total"), n_per_m)),
  estimate  = "{estimate}{stars}",
  statistic = "[{conf.low}, {conf.high}]",
  stars     = STARS_VEC,
  title     = "Appendix Table A3: Best Linear Projection of CATE (DR-ATO Overlap, CR2 SE, Rubin's Rules)",
  output    = file.path(output_dir, "Appendix_Table_A1_DR_ATO_CATE.docx")
)

# Clean Figure 1 with patchwork (visual truncation of Nordic df=1 CI clearly annotated)
fig1_df <- table2_subgroups %>%
  filter(Method == "DR-ATO", Outcome %in% c("OOP (PPS €)", "Net Burden (PPS €)")) %>%
  mutate(
    Axis_Label = recode(Axis, welfare_group = "Welfare Regime",
                        cod_trajectory = "Cause of Death", covid_period = "Pandemic Era"),
    Subgroup = factor(Subgroup, levels = rev(c("Continental", "Eastern", "Nordic", "Southern",
                                               "Cancer", "Organ Failure", "Other",
                                               "Pre-COVID-19", "During COVID-19")))
  )
pal_fig1 <- c("Welfare Regime" = "#2c3e50", "Cause of Death" = "#8e44ad", "Pandemic Era" = "#e67e22")

p_net <- ggplot(filter(fig1_df, Outcome == "Net Burden (PPS €)"), aes(x = estimate, y = Subgroup, color = Axis_Label)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#c0392b", linewidth = 0.8) +
  geom_point(size = 3.4) +
  geom_errorbarh(aes(xmin = conf.low, xmax = conf.high), height = 0.25, linewidth = 0.85) +
  coord_cartesian(xlim = c(-45000, 35000)) +
  scale_color_manual(values = pal_fig1) + scale_x_continuous(labels = comma) +
  labs(title = "Net Total Burden (PPS €)", x = "Pooled DR-ATO Effect (PPS €)", y = "", color = "") +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5),
        axis.text.y = element_text(face = "bold", color = "black"), panel.grid.minor = element_blank())

p_oop <- ggplot(filter(fig1_df, Outcome == "OOP (PPS €)"), aes(x = estimate, y = Subgroup, color = Axis_Label)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#c0392b", linewidth = 0.8) +
  geom_point(size = 3.4) +
  geom_errorbarh(aes(xmin = conf.low, xmax = conf.high), height = 0.25, linewidth = 0.85) +
  scale_color_manual(values = pal_fig1) + scale_x_continuous(labels = comma) +
  labs(title = "Out-of-Pocket Costs (PPS €)", x = "Pooled DR-ATO Effect (PPS €)", y = "", color = "") +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5),
        axis.text.y = element_blank(), panel.grid.minor = element_blank())

p_fig1_comb <- (p_net | p_oop) +
  plot_layout(guides = "collect") +
  plot_annotation(
    caption = "Note: 95% CR2 country-clustered CIs (Rubin's Rules, M=5). Nordic Net Burden CI [-90.8k, +108.3k] truncated visually (4 country clusters, df = 1).",
    theme = theme(legend.position = "top", plot.caption = element_text(size = 10, hjust = 0.5, face = "italic", color = "#555555"))
  )
ggsave(file.path(output_dir, "Figure_1_FINAL_Subgroup_DR_ATO.png"), p_fig1_comb, width = 12, height = 6.2, dpi = 300, bg = "white")

# ==============================================================================
# 4. TABLE 4 (COVARIATE-ADJUSTED UQTE VIA RIF-OLS), POLICY THRESHOLDS / CHE,
#    EXTREME 24/7 CAP BY REGIME & DISTRIBUTIONAL FIGURES
# ==============================================================================
message(">>> 4. Estimating Covariate-Adjusted UQTE (RIF-OLS) & Policy Thresholds (CHE)...")

weighted_quantile <- function(x, w, tau) {
  ord <- order(x); x_s <- x[ord]; w_s <- w[ord] / sum(w[ord])
  x_s[which(cumsum(w_s) >= tau)[1]]
}

# Boundary-corrected KDE tramite riflessione attorno a 0 (integra esattamente a 1 su [0, +inf))
compute_arm_rif <- function(df_m, y_col, tau, w_col = "wn") {
  y <- df_m[[y_col]]; a <- df_m$palliative_access; w <- df_m[[w_col]]
  rif <- numeric(nrow(df_m))
  for (arm in c(0, 1)) {
    idx <- which(a == arm)
    y_a <- y[idx]; w_a <- w[idx] / sum(w[idx])
    q_a <- weighted_quantile(y_a, w_a, tau)
    y_ref <- c(y_a, -y_a)
    w_ref <- c(w_a, w_a) / 2
    d_ref <- suppressWarnings(density(y_ref, weights = w_ref, adjust = 1.2, na.rm = TRUE))
    f_q   <- max(2 * approx(d_ref$x, d_ref$y, xout = q_a, rule = 2)$y, 1e-7)
    rif[idx] <- q_a + (tau - as.numeric(y_a <= q_a)) / f_q
  }
  rif
}

uqte_specs <- list(
  oop_costs_ppp     = c(0.25, 0.50, 0.75, 0.90),
  annual_care_hours = c(0.25, 0.50, 0.75, 0.80),
  total_burden_ppp  = c(0.25, 0.50, 0.75, 0.90)
)

# 4A. Covariate-Adjusted Unconditional QTE (Firpo, Fortin & Lemieux 2009)
table3_uqte <- map_dfr(c("w_ato", "w_ipw"), function(wc) {
  map_dfr(names(uqte_specs), function(y_col) {
    map_dfr(uqte_specs[[y_col]], function(tau) {
      tidies <- map(imp_ids, function(m) {
        d <- filter(df_all, imp_m == m) %>%
          group_by(palliative_access) %>% mutate(wn = .data[[wc]] / mean(.data[[wc]])) %>% ungroup()
        d$rif_y <- compute_arm_rif(d, y_col, tau, w_col = "wn")
        tidy(lm_robust(as.formula(paste("rif_y ~ palliative_access +", rhs_ctrl)),
                       data = d, weights = wn, clusters = country, se_type = "CR2")) %>%
          filter(term == "palliative_access")
      })
      pool_rubin_tidy(tidies) %>%
        mutate(Weight = ifelse(wc == "w_ato", "Overlap (ATO)", "IPW (ATE)"),
               Outcome = y_col, Quantile = paste0(tau * 100, "th"))
    })
  })
}) %>%
  select(Weight, Outcome, Quantile, estimate, std.error, conf.low, conf.high, p.value)

message(">>> 4A. COVARIATE-ADJUSTED UQTE (RIF-OLS, CR2 + Rubin's Rules):")
print(table3_uqte, n = 25)
write.csv(table3_uqte, file.path(output_dir, "Table_3_FINAL_UQTE_Pooled.csv"), row.names = FALSE)

# 4B. Policy-Threshold Distribution Regression & Catastrophic Health Expenditure (ATO-WLS + X)
threshold_specs <- list(
  list(label = "CHE: OOP >= 10% Income",        group = "Liquid Toxicity",
       fn = function(d) d$che_10),
  list(label = "CHE: OOP >= 25% Income",        group = "Liquid Toxicity",
       fn = function(d) d$che_25),
  list(label = "OOP >= 5,000 PPS €",            group = "Liquid Toxicity",
       fn = function(d) as.numeric(d$oop_costs_ppp >= 5000)),
  list(label = "OOP >= 10,000 PPS €",           group = "Liquid Toxicity",
       fn = function(d) as.numeric(d$oop_costs_ppp >= 10000)),
  list(label = "Care >= 1,000 hrs/yr",          group = "Time Poverty",
       fn = function(d) as.numeric(d$annual_care_hours >= 1000)),
  list(label = "Care >= 2,000 hrs/yr",          group = "Time Poverty",
       fn = function(d) as.numeric(d$annual_care_hours >= 2000)),
  list(label = "Care >= 5,800 hrs/yr (24/7)",   group = "Time Poverty",
       fn = function(d) d$at_cap_24_7),
  list(label = "Net Burden >= 50,000 PPS €",    group = "Total Burden",
       fn = function(d) as.numeric(d$total_burden_ppp >= 50000)),
  list(label = "Net Burden >= 100,000 PPS €",   group = "Total Burden",
       fn = function(d) as.numeric(d$total_burden_ppp >= 100000))
)

table3c_thresholds <- map_dfr(threshold_specs, function(sp) {
  prev_m <- numeric(M)
  n_eff  <- numeric(M)
  tidies <- map(seq_along(imp_ids), function(i) {
    m <- imp_ids[i]
    d <- filter(df_all, imp_m == m) %>%
      mutate(y_thr = sp$fn(.)) %>%
      filter(!is.na(y_thr))
    prev_m[i] <<- mean(d$y_thr) * 100
    n_eff[i]  <<- nrow(d)
    tidy(lm_robust(as.formula(paste("y_thr ~ palliative_access +", rhs_ctrl)),
                   data = d, weights = w_ato, clusters = country, se_type = "CR2")) %>%
      filter(term == "palliative_access")
  })
  pool_rubin_tidy(tidies) %>%
    mutate(
      Domain      = sp$group,
      Threshold   = sp$label,
      N_obs       = round(mean(n_eff)),
      Prevalence  = round(mean(prev_m), 1),
      estimate_pp = estimate * 100,
      se_pp       = std.error * 100,
      ci_low_pp   = conf.low * 100,
      ci_high_pp  = conf.high * 100
    )
}) %>%
  select(Domain, Threshold, N_obs, Prevalence, estimate_pp, se_pp, ci_low_pp, ci_high_pp, p.value)

message(">>> 4B. POLICY-THRESHOLD DISTRIBUTION REGRESSION & CHE (ATO-WLS + X, CR2):")
print(table3c_thresholds, n = 15)
write.csv(table3c_thresholds, file.path(output_dir, "Table_3C_FINAL_Thresholds_CHE.csv"), row.names = FALSE)

# 4C. Extreme 24/7 Caregiving by Welfare Regime (ATO & IPW)
cap_by_welfare <- map_dfr(c("w_ato", "w_ipw"), function(wc) {
  map_dfr(c("Continental", "Eastern", "Nordic", "Southern"), function(reg) {
    tidies <- map(imp_ids, function(m) {
      sub <- filter(df_all, imp_m == m, welfare_group == reg) %>%
        group_by(palliative_access) %>% mutate(wn = .data[[wc]] / mean(.data[[wc]])) %>% ungroup()
      suppressWarnings(
        tidy(lm_robust(at_cap_24_7 ~ palliative_access, data = sub, weights = wn,
                       clusters = country, se_type = "CR2")) %>%
          filter(term == "palliative_access")
      )
    })
    pool_rubin_tidy(tidies) %>%
      mutate(Weight = ifelse(wc == "w_ato", "ATO", "IPW"), Welfare = reg)
  })
}) %>%
  mutate(across(c(estimate, std.error, conf.low, conf.high), ~ .x * 100)) %>%
  select(Weight, Welfare, estimate_pp = estimate, se_pp = std.error, ci_low_pp = conf.low, ci_high_pp = conf.high, p.value)

message(">>> 4C. EXTREME 24/7 CAREGIVING BY WELFARE REGIME (pp):")
print(cap_by_welfare, n = 10)
write.csv(cap_by_welfare, file.path(output_dir, "Table_3B_FINAL_Cap24_7_by_Welfare.csv"), row.names = FALSE)

# Figure 6 (3 pannelli: OOP, Care Hours, Net Burden — per Supplementary Material)
p_uqte <- table3_uqte %>%
  filter(Weight == "Overlap (ATO)") %>%
  mutate(
    Outcome_Label = recode(Outcome,
                           oop_costs_ppp     = "Out-of-Pocket Costs (PPS €)",
                           annual_care_hours = "Informal Care (Hours)",
                           total_burden_ppp  = "Net Total Burden (PPS €)"),
    Outcome_Label = factor(Outcome_Label, levels = c("Out-of-Pocket Costs (PPS €)",
                                                     "Informal Care (Hours)",
                                                     "Net Total Burden (PPS €)")),
    Quantile = factor(Quantile, levels = c("25th", "50th", "75th", "80th", "90th"))
  ) %>%
  ggplot(aes(x = Quantile, y = estimate, group = 1)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#c0392b", linewidth = 0.8) +
  geom_line(color = "#2c3e50", linewidth = 1.1) + geom_point(color = "#2c3e50", size = 3.2) +
  geom_errorbar(aes(ymin = conf.low, ymax = conf.high), width = 0.16, color = "#2c3e50", linewidth = 0.8) +
  facet_wrap(~ Outcome_Label, scales = "free", ncol = 3) + scale_y_continuous(labels = comma) +
  labs(x = "Distributional Percentile", y = "Covariate-Adjusted UQTE (PPS € / Hours)") +
  theme_minimal(base_size = 12) +
  theme(strip.text = element_text(face = "bold", size = 11.5), panel.grid.minor = element_blank())
ggsave(file.path(output_dir, "Figure_6_FINAL_UQTE_Profile.png"), p_uqte, width = 12.5, height = 4.6, dpi = 300, bg = "white")

# Figure 6B: Policy-Threshold & CHE Distribution Regression Forest Plot
p_thr <- table3c_thresholds %>%
  mutate(
    Domain    = factor(Domain, levels = c("Liquid Toxicity", "Time Poverty", "Total Burden")),
    Threshold = factor(Threshold, levels = rev(Threshold))
  ) %>%
  ggplot(aes(x = estimate_pp, y = Threshold, color = Domain)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#c0392b", linewidth = 0.8) +
  geom_point(size = 3.4) +
  geom_errorbarh(aes(xmin = ci_low_pp, xmax = ci_high_pp), height = 0.24, linewidth = 0.85) +
  scale_color_manual(values = c("Liquid Toxicity" = "#2980b9", "Time Poverty" = "#e67e22", "Total Burden" = "#2c3e50")) +
  labs(x = "Effect of Palliative Care (Percentage Points, ATO-WLS + X, CR2 95% CI)", y = "", color = "") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "top", axis.text.y = element_text(face = "bold", color = "black"),
        panel.grid.minor = element_blank())
ggsave(file.path(output_dir, "Figure_6B_FINAL_Thresholds_CHE.png"), p_thr, width = 9.5, height = 5.5, dpi = 300, bg = "white")

# ==============================================================================
# 5. NON-GENERATIVE GRF BENCHMARK & COMPLETE 9-SPECIFICATION ROBUSTNESS SUITE
# ==============================================================================
message(">>> 5. Running Non-Generative GRF Benchmark & Full 9-Specification Robustness Suite...")

run_grf_outcome <- function(y_col, label) {
  tidies <- map(imp_ids, function(m) {
    d <- filter(df_all, imp_m == m)
    X_mat <- model.matrix(as.formula(paste("~", rhs_ctrl, "- 1")), data = d)
    cf <- causal_forest(X = X_mat, Y = d[[y_col]], W = d$palliative_access,
                        clusters = as.factor(d$country), num.trees = 2000, seed = 2026 + m)
    ate <- suppressWarnings(average_treatment_effect(cf, target.sample = "all"))
    tibble(term = label, estimate = ate["estimate"], std.error = ate["std.err"],
           df = length(unique(d$country)) - 1)
  })
  pool_rubin_tidy(tidies)
}

grf_bench <- bind_rows(
  run_grf_outcome("oop_costs_ppp",     "GRF_ATE_OOP"),
  run_grf_outcome("annual_care_hours", "GRF_ATE_Hours"),
  run_grf_outcome("total_burden_ppp",  "GRF_ATE_Total")
) %>% select(term, estimate, std.error, conf.low, conf.high, p.value)
write.csv(grf_bench, file.path(output_dir, "Appendix_Table_GRF_Benchmark.csv"), row.names = FALSE)

# 5A. Supply-Side Rationing Only (xt754 == 2) — Recalibrated AIPW & GRF
ate_rat_aipw <- map(imp_ids, function(m) {
  d <- filter(df_all, imp_m == m, palliative_access == 1 | reason_no_pc == 2)
  set.seed(2026 + m)
  folds <- sample(rep(1:5, length.out = nrow(d)))
  X_ps  <- model.matrix(as.formula(paste("~", rhs_ps, "- 1")), data = d)
  y_ps  <- d$palliative_access; e_rat <- numeric(nrow(d))
  for (k in 1:5) {
    tr <- folds != k; va <- folds == k
    cv_fit <- cv.glmnet(X_ps[tr, , drop = FALSE], y_ps[tr],
                        family = "binomial", alpha = 0, type.measure = "deviance", nfolds = 5)
    e_rat[va] <- as.numeric(predict(cv_fit, newx = X_ps[va, , drop = FALSE], s = "lambda.min", type = "response"))
  }
  e_rat <- pmin(pmax(e_rat, 0.05), 0.95); a <- d$palliative_access
  d$psi_tot_rat <- (d$mu1_tot - d$mu0_tot) + (a / e_rat) * (d$total_burden_ppp - d$mu1_tot) -
    ((1 - a) / (1 - e_rat)) * (d$total_burden_ppp - d$mu0_tot)
  tidy(lm_robust(psi_tot_rat ~ 1, data = d, clusters = country, se_type = "CR2"))
}) %>% pool_rubin_tidy() %>% mutate(Spec = "Supply-Side Rationing Only (xt754==2, Recalibrated AIPW)")

ate_rat_grf <- map(imp_ids, function(m) {
  d <- filter(df_all, imp_m == m, palliative_access == 1 | reason_no_pc == 2)
  X_mat <- model.matrix(as.formula(paste("~", rhs_ctrl, "- 1")), data = d)
  cf <- causal_forest(X = X_mat, Y = d$total_burden_ppp, W = d$palliative_access,
                      clusters = as.factor(d$country), num.trees = 2000, seed = 2026 + m)
  ate <- suppressWarnings(average_treatment_effect(cf, target.sample = "all"))
  tibble(term = "(Intercept)", estimate = ate["estimate"], std.error = ate["std.err"],
         df = length(unique(d$country)) - 1)
}) %>% pool_rubin_tidy() %>% mutate(Spec = "Supply-Side Rationing Only (xt754==2, GRF ATE)")

# 5B. Trimming, Non-Augmented ATO WLS & Unwinsorized Raw OOP
ate_trimmed <- map(imp_ids, function(m) {
  d <- filter(df_all, imp_m == m, e_hat_raw >= 0.05, e_hat_raw <= 0.95)
  tidy(lm_robust(psi_total ~ 1, data = d, clusters = country, se_type = "CR2"))
}) %>% pool_rubin_tidy() %>% mutate(Spec = "Propensity-Trimmed Sample [0.05, 0.95] (DR-ATE)")

ate_ato_wls <- map(imp_ids, function(m) {
  d <- filter(df_all, imp_m == m)
  tidy(lm_robust(total_burden_ppp ~ palliative_access, data = d, weights = w_ato,
                 clusters = country, se_type = "CR2")) %>% filter(term == "palliative_access")
}) %>% pool_rubin_tidy() %>% mutate(Spec = "Non-Augmented Overlap WLS (IPW-ATO)")

ate_unwins <- map(imp_ids, function(m) {
  d <- filter(df_all, imp_m == m) %>%
    mutate(y_oop_raw = pmax(oop_costs_ppp_raw, 0), a = palliative_access,
           psi_oop_raw = (mu1_oop - mu0_oop) + (a / e_hat) * (y_oop_raw - mu1_oop) -
             ((1 - a) / (1 - e_hat)) * (y_oop_raw - mu0_oop),
           psi_tot_raw = psi_oop_raw + psi_inf)
  tidy(lm_robust(psi_tot_raw ~ 1, data = d, clusters = country, se_type = "CR2"))
}) %>% pool_rubin_tidy() %>% mutate(Spec = "Unwinsorized OOP Expenditures (Raw 100%, DR-ATE)")

rob_final <- bind_rows(
  filter(table1_global, Estimand == "DR-ATE: Net Total Burden (PPS €)") %>% mutate(Spec = "Baseline TabDDPM-AIPW (DR-ATE)"),
  filter(table1_global, Estimand == "DR-ATO: Net Total Burden (PPS €)") %>% mutate(Spec = "TabDDPM Overlap-Weighted (DR-ATO)"),
  filter(table1_global, Estimand == "DR-ATC: Net Total Burden (PPS €)") %>% mutate(Spec = "TabDDPM Unmet-Need Controls (DR-ATC)"),
  filter(grf_bench, term == "GRF_ATE_Total") %>% mutate(Spec = "Non-Generative Benchmark: Causal Forest (GRF ATE)"),
  ate_rat_aipw, ate_rat_grf, ate_trimmed, ate_ato_wls, ate_unwins
) %>% select(Spec, estimate, std.error, conf.low, conf.high, p.value)
write.csv(rob_final, file.path(output_dir, "Appendix_Table_FINAL_Robustness_Summary.csv"), row.names = FALSE)

# ==============================================================================
# 6. APPENDICES B, C & E: WAGE SENSITIVITY, SENSEMAKR & COVID SUBGROUP PLOT
# ==============================================================================
message(">>> 6. Generating Appendix Figures (Wage Sensitivity, Sensemakr, COVID-19)...")

# 6A. Wage Sensitivity (DR-ATE + DR-ATO)
wage_mults <- c(0.50, 0.75, 1.00, 1.25, 1.50)
sens_wage_df <- map_dfr(wage_mults, function(mult) {
  bind_rows(
    map(imp_ids, function(m) {
      d <- filter(df_all, imp_m == m) %>% mutate(v = psi_oop + mult * psi_inf)
      tidy(lm_robust(v ~ 1, data = d, clusters = country, se_type = "CR2"))
    }) %>% pool_rubin_tidy() %>% mutate(Estimator = "DR-ATE (Universal)", Multiplier = mult * 100),
    map(imp_ids, function(m) {
      d <- filter(df_all, imp_m == m) %>% mutate(v = psi_ato_oop + mult * psi_ato_inf)
      tidy(lm_robust(v ~ 1, data = d, clusters = country, se_type = "CR2"))
    }) %>% pool_rubin_tidy() %>% mutate(Estimator = "DR-ATO (Overlap)", Multiplier = mult * 100)
  )
})
p_sens <- ggplot(sens_wage_df, aes(x = Multiplier, y = estimate, color = Estimator, fill = Estimator)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#c0392b", linewidth = 0.8) +
  geom_ribbon(aes(ymin = conf.low, ymax = conf.high), alpha = 0.14, color = NA) +
  geom_line(linewidth = 1.2) + geom_point(size = 3.5) +
  scale_color_manual(values = c("DR-ATE (Universal)" = "#2980b9", "DR-ATO (Overlap)" = "#27ae60")) +
  scale_fill_manual(values  = c("DR-ATE (Universal)" = "#2980b9", "DR-ATO (Overlap)" = "#27ae60")) +
  scale_x_continuous(breaks = wage_mults * 100) + scale_y_continuous(labels = comma) +
  labs(x = "Market Wage Multiplier (% of NACE B-S_X_O)", y = "Pooled Net Effect (PPS €)", color = "", fill = "") +
  theme_minimal(base_size = 13) + theme(legend.position = "top", panel.grid.minor = element_blank())
ggsave(file.path(output_dir, "Appendix_Fig1_FINAL_WageSensitivity.png"), p_sens, width = 8.5, height = 5, dpi = 300, bg = "white")

# 6B. COVID-19 Stratified DR-ATO Barplot
covid_clean_df <- table2_subgroups %>%
  filter(Axis == "covid_period", Method == "DR-ATO") %>%
  mutate(Period  = recode(Subgroup, `Pre-COVID-19` = "Pre-COVID-19 (2016–2019)", `During COVID-19` = "During COVID-19 (2020–2021)"),
         Outcome = factor(Outcome, levels = c("OOP (PPS €)", "Care (Hours)", "Net Burden (PPS €)")))
p_covid_clean <- ggplot(covid_clean_df, aes(x = Period, y = estimate, fill = Period)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "black", linewidth = 0.8) +
  geom_col(width = 0.55, alpha = 0.85, color = "black") +
  geom_errorbar(aes(ymin = conf.low, ymax = conf.high), width = 0.15, linewidth = 0.85) +
  facet_wrap(~ Outcome, scales = "free_y") +
  scale_fill_manual(values = c("Pre-COVID-19 (2016–2019)" = "#2c3e50", "During COVID-19 (2020–2021)" = "#e74c3c")) +
  scale_y_continuous(labels = comma) +
  labs(x = "", y = "Pooled DR-ATO Effect (PPS € / Hours)", fill = "") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "top", strip.text = element_text(face = "bold", size = 12),
        axis.text.x = element_blank(), panel.grid.minor = element_blank(), panel.grid.major.x = element_blank())
ggsave(file.path(output_dir, "Appendix_Fig2_FINAL_COVID_Subgroup.png"), p_covid_clean, width = 10.5, height = 5, dpi = 300, bg = "white")

# 6C. Sensemakr across M=5 + Clean Contour Plots (Strongest Benchmark: 1x EoL ADL Score)
sense_m_df <- map_dfr(imp_ids, function(m) {
  d <- filter(df_all, imp_m == m)
  s_tr <- sensemakr(lm(as.formula(paste("log_hours ~ palliative_access +", rhs_ctrl)), data = d),
                    treatment = "palliative_access", benchmark_covariates = "eol_adl_score", kd = 1)
  s_cl <- sensemakr(lm(as.formula(paste("total_burden_ppp ~ palliative_access +", rhs_ctrl)), data = d),
                    treatment = "cod_trajectoryOther", benchmark_covariates = "eol_adl_score", kd = 1)
  bind_rows(
    tibble(imp_m = m, Target = "Treatment -> log(1+Care Hours)",
           RV_q1 = s_tr$sensitivity_stats$rv_q, RV_a05 = s_tr$sensitivity_stats$rv_qa,
           Adj_Est_1xADL = s_tr$bounds$adjusted_estimate[1], Adj_t_1xADL = s_tr$bounds$adjusted_t[1]),
    tibble(imp_m = m, Target = "Structural Gap: CoD Other -> Net Burden",
           RV_q1 = s_cl$sensitivity_stats$rv_q, RV_a05 = s_cl$sensitivity_stats$rv_qa,
           Adj_Est_1xADL = s_cl$bounds$adjusted_estimate[1], Adj_t_1xADL = s_cl$bounds$adjusted_t[1])
  )
})
print(sense_m_df %>% group_by(Target) %>%
        summarise(across(c(RV_q1, RV_a05, Adj_Est_1xADL, Adj_t_1xADL), ~round(mean(.x), 4))))
write.csv(sense_m_df, file.path(output_dir, "Appendix_Sensemakr_Summary.csv"), row.names = FALSE)

s_tr_m1 <- sensemakr(lm(as.formula(paste("log_hours ~ palliative_access +", rhs_ctrl)), data = df_m1),
                     treatment = "palliative_access", benchmark_covariates = "eol_adl_score", kd = 1)
s_cl_m1 <- sensemakr(lm(as.formula(paste("total_burden_ppp ~ palliative_access +", rhs_ctrl)), data = df_m1),
                     treatment = "cod_trajectoryOther", benchmark_covariates = "eol_adl_score", kd = 1)
s_tr_m1$bounds$bound_label <- "1x EoL ADL"
s_cl_m1$bounds$bound_label <- "1x EoL ADL"

png(file.path(output_dir, "Appendix_Fig3a_FINAL_Sensemakr_LogHours.png"), width = 2200, height = 1700, res = 300)
par(mar = c(5, 5, 2, 2))
plot(s_tr_m1, type = "contour", lim = 0.05, lim.y = 0.30, label.text = FALSE)
legend("topright",
       legend = c(
         sprintf("Unadjusted: %.3f", s_tr_m1$sensitivity_stats$estimate),
         sprintf("1x EoL ADL: %.3f", s_tr_m1$bounds$adjusted_estimate[1]),
         "Zero-effect threshold (0)"
       ),
       pch = c(17, 18, NA), lty = c(NA, NA, 2), lwd = c(NA, NA, 2),
       col = c("black", "red", "red"), pt.cex = c(1.2, 1.5, NA),
       bg = "white", box.col = "grey70", cex = 0.95)
dev.off()

png(file.path(output_dir, "Appendix_Fig3b_FINAL_Sensemakr_ClinicalGap.png"), width = 2200, height = 1700, res = 300)
par(mar = c(5, 5, 2, 2))
plot(s_cl_m1, type = "contour", lim = 0.08, lim.y = 0.30, label.text = FALSE)
legend("topright",
       legend = c(
         sprintf("Unadjusted: +%.0f PPS €", s_cl_m1$sensitivity_stats$estimate),
         sprintf("1x EoL ADL: +%.0f PPS €", s_cl_m1$bounds$adjusted_estimate[1]),
         "Zero-effect threshold (0)"
       ),
       pch = c(17, 18, NA), lty = c(NA, NA, 2), lwd = c(NA, NA, 2),
       col = c("black", "red", "red"), pt.cex = c(1.2, 1.5, NA),
       bg = "white", box.col = "grey70", cex = 0.95)
dev.off()

message(">>> MASTER STEP 3 COMPLETE. Full replication outputs generated cleanly.")