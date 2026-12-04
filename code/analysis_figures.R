# Figures from data/simulation_run/simulation_summary.csv.
# Run from the repo root or from code/.

library(dplyr)
library(ggplot2)

if (file.exists("config/style.R")) {
  PROJECT_DIR <- normalizePath(".")
} else if (file.exists("../config/style.R")) {
  PROJECT_DIR <- normalizePath("..")
} else {
  stop("Run from the repo root or from code/.")
}
source(file.path(PROJECT_DIR, "config/style.R"))

# mean(X^2) and mean(W^2) of the rank-truncated, demeaned-and-rescaled embeddings.
# SNR = that second moment / sigma^2. Because the two sigmas are tied,
# SNR_w = SNR_x * (SIGNAL_W / SIGNAL_X).
SIGNAL_X <- 0.6010820875818417
SIGNAL_W <- 0.47462001832292017

OUT_DIR <- file.path(PROJECT_DIR, "figures", "simulation")
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

METHODS <- c(
  "pca", "whiten", "cca", "first_stage_ridge",
  "covariate_filter", "alignment_ridge", "projected_design_ridge"
)
METHOD_LABELS <- c(
  pca = "PCA", whiten = "Whiten", cca = "CCA",
  first_stage_ridge = "First-stage ridge", covariate_filter = "Covariate filter",
  alignment_ridge = "Alignment ridge", projected_design_ridge = "Projected-design ridge"
)
METHOD_COLORS <- setNames(OI_COLORS[seq_along(METHODS)], METHODS)

read_summary <- function(path) {
  read.csv(path) %>%
    mutate(
      method = factor(method, levels = METHODS),
      snr_x = SIGNAL_X / sigma_eps_x^2,
      snr_w = SIGNAL_W / sigma_eps_w^2
    )
}

summary_paths <- c(
  file.path(PROJECT_DIR, "data/simulation_run/simulation_summary.csv"),
  file.path(PROJECT_DIR, "data/simulation_run/simulation_summary_sigma_w_high.csv")
)
summary_paths <- summary_paths[file.exists(summary_paths)]
summary_df <- bind_rows(lapply(summary_paths, read_summary)) %>%
  distinct(cell_id, method, penalty_mode, penalty, grid_penalty, .keep_all = TRUE)

# Keep only the parameters that are not already on the axes of a figure.
at_params <- function(df, sy = NULL, sw = NULL, en = NULL, rho = NULL) {
  if (!is.null(sy)) df <- filter(df, near(sigma_eps_y, sy))
  if (!is.null(sw)) df <- filter(df, near(sigma_eps_w, sw))
  if (!is.null(en)) df <- filter(df, near(endogeneity, en))
  if (!is.null(rho)) df <- filter(df, near(shared_error_rho, rho))
  df
}

# sigma_y, sigma_x = sigma_w, endogeneity, rho_epsilon. Passed as a plotmath expression.
slice_subtitle <- function(sy = NULL, sw = NULL, en = NULL, rho = NULL, note = NULL) {
  bits <- character()
  show_num <- function(x) format(signif(x, 4), trim = TRUE, scientific = FALSE, drop0trailing = TRUE)
  if (!is.null(sy)) bits <- c(bits, paste0("sigma[y] == ", show_num(sy)))
  if (!is.null(sw)) {
    bits <- c(bits, paste0("sigma[x] == ", show_num(sw)), paste0("sigma[w] == ", show_num(sw)))
  }
  if (!is.null(en)) bits <- c(bits, paste0("endogeneity == ", show_num(en)))
  if (!is.null(rho)) bits <- c(bits, paste0("rho[epsilon] == ", show_num(rho)))
  if (!is.null(note)) bits <- c(bits, paste0('"', note, '"'))
  grouped <- paste0("{", bits, "}")
  parse(text = paste(grouped, collapse = ' * "; " * '))[[1]]
}

# Concise file tag. Decimals become p, a leading minus becomes m. rho is rhoeps.
param_tag <- function(sy = NULL, sw = NULL, en = NULL, rho = NULL) {
  num_tag <- function(x) {
    s <- format(x, trim = TRUE, scientific = FALSE, drop0trailing = TRUE)
    gsub("-", "m", gsub(".", "p", s, fixed = TRUE), fixed = TRUE)
  }
  bits <- character()
  if (!is.null(sy)) bits <- c(bits, paste0("sy", num_tag(sy)))
  if (!is.null(sw)) bits <- c(bits, paste0("sw", num_tag(sw)))
  if (!is.null(en)) bits <- c(bits, paste0("e", num_tag(en)))
  if (!is.null(rho)) bits <- c(bits, paste0("rhoeps", num_tag(rho)))
  paste(bits, collapse = "_")
}

# Line plots are 9 by 6. Phase plots pass a larger canvas for the facets.
save_plot <- function(plot, stem, width = 9, height = 6) {
  if (is.null(plot)) return(invisible(NULL))
  ggsave(
    file.path(OUT_DIR, paste0(stem, ".png")),
    plot, width = width, height = height, dpi = 150, bg = "white"
  )
}

# Display scale only. Coefficient MSE on this design is often 1e-6 to 1e-2.
MSE_SCALE <- 1000

mse_tick <- function(x) {
  vapply(x, function(v) {
    if (!is.finite(v)) return("")
    if (v >= 0.001) format(signif(v, 3), trim = TRUE, scientific = FALSE, drop0trailing = TRUE)
    else format(signif(v, 2), trim = TRUE, scientific = TRUE, drop0trailing = TRUE)
  }, character(1))
}

# One line per estimator. Y is Monte Carlo coefficient MSE, shown times MSE_SCALE.
estimator_lines <- function(df, x, xlab, title, subtitle, log_x = FALSE) {
  if (nrow(df) == 0) return(NULL)
  plot <- ggplot(df, aes(x = .data[[x]], y = mean_mse * MSE_SCALE, color = method, group = method)) +
    geom_line(linewidth = 0.8) +
    geom_point(size = 1.7) +
    scale_y_log10(labels = mse_tick) +
    scale_color_manual(values = METHOD_COLORS, labels = METHOD_LABELS, name = NULL) +
    labs(x = xlab, y = expression(MSE %*% 1000), title = title, subtitle = subtitle) +
    theme_oi() +
    theme(legend.text = element_text(size = 11)) +
    guides(color = guide_legend(nrow = 2, override.aes = list(linewidth = 0.8)))
  if (log_x) plot <- plot + scale_x_log10()
  plot
}

# Bilinear fill on a rectangle, so a 5-by-7 grid can be drawn as a smooth phase map.
interp_grid <- function(x, y, z, n = 70) {
  xs <- sort(unique(x))
  ys <- sort(unique(y))
  zmat <- matrix(NA_real_, length(xs), length(ys))
  zmat[cbind(match(x, xs), match(y, ys))] <- z
  xf <- seq(xs[1], xs[length(xs)], length.out = n)
  yf <- seq(ys[1], ys[length(ys)], length.out = n)
  i0 <- pmin(pmax(findInterval(xf, xs, rightmost.closed = TRUE), 1), length(xs) - 1)
  j0 <- pmin(pmax(findInterval(yf, ys, rightmost.closed = TRUE), 1), length(ys) - 1)
  tx <- (xf - xs[i0]) / (xs[i0 + 1] - xs[i0])
  ty <- (yf - ys[j0]) / (ys[j0 + 1] - ys[j0])
  tx[!is.finite(tx)] <- 0
  ty[!is.finite(ty)] <- 0
  grid <- expand.grid(i = seq_along(xf), j = seq_along(yf))
  ii <- i0[grid$i]
  jj <- j0[grid$j]
  txx <- tx[grid$i]
  tyy <- ty[grid$j]
  data.frame(
    x = xf[grid$i],
    y = yf[grid$j],
    z = (1 - txx) * (1 - tyy) * zmat[cbind(ii, jj)] +
      txx * (1 - tyy) * zmat[cbind(ii + 1, jj)] +
      (1 - txx) * tyy * zmat[cbind(ii, jj + 1)] +
      txx * tyy * zmat[cbind(ii + 1, jj + 1)]
  )
}

# log_x / log_y interpolate in log space. contour_zero draws the MSE = PCA curve.
phase_plot <- function(df, x, y, z, xlab, ylab, title, subtitle,
                       log_x = FALSE, log_y = FALSE, x_breaks = NULL, y_breaks = NULL,
                       x_labels = NULL, y_labels = NULL, vs_pca = FALSE) {
  if (nrow(df) == 0 || dplyr::n_distinct(df[[x]]) < 2 || dplyr::n_distinct(df[[y]]) < 2) {
    return(NULL)
  }
  fine <- bind_rows(lapply(split(df, df$method), function(d) {
    xx <- d[[x]]
    yy <- d[[y]]
    grid <- interp_grid(if (log_x) log10(xx) else xx, if (log_y) log10(yy) else yy, d[[z]])
    grid$method <- d$method[1]
    grid
  }))
  fine$method <- factor(fine$method, levels = METHODS)

  plot <- ggplot(fine, aes(x = x, y = y, fill = z)) +
    geom_raster() +
    facet_wrap(~ method, labeller = as_labeller(METHOD_LABELS), ncol = 4) +
    labs(x = xlab, y = ylab, title = title, subtitle = subtitle) +
    theme_oi() +
    theme(
      legend.position = "right",
      strip.text = element_text(size = 11, hjust = 0.5),
      axis.text = element_text(size = 10),
      panel.border = element_rect(colour = "#D0D0D0", fill = NA)
    )
  if (!is.null(x_breaks)) {
    plot <- plot + scale_x_continuous(
      breaks = if (log_x) log10(x_breaks) else x_breaks,
      labels = if (is.null(x_labels)) x_breaks else x_labels
    )
  }
  if (!is.null(y_breaks)) {
    plot <- plot + scale_y_continuous(
      breaks = if (log_y) log10(y_breaks) else y_breaks,
      labels = if (is.null(y_labels)) y_breaks else y_labels
    )
  }
  if (vs_pca) {
    # Isaac's phase: blue is better than PCA, red is worse, black curve is equal risk.
    # Only panels that actually cross 1 get a contour; a flat panel has no boundary.
    crosses <- fine %>%
      group_by(method) %>%
      filter(min(z, na.rm = TRUE) < -0.05, max(z, na.rm = TRUE) > 0.05) %>%
      ungroup()
    if (nrow(crosses) > 0) {
      plot <- plot + geom_contour(
        data = crosses, aes(x = x, y = y, z = z), inherit.aes = FALSE,
        breaks = 0, colour = "#263746", linewidth = 0.4
      )
    }
    plot <- plot + scale_fill_gradient2(
      low = "#0073A2", mid = "white", high = "#E54060", midpoint = 0,
      limits = c(-2, 2), oob = scales::squish,
      breaks = -2:2, labels = c("0.01", "0.1", "1", "10", "100"),
      name = "MSE / PCA"
    )
  } else {
    plot <- plot + scale_fill_gradient(low = "#E8F6F3", high = "#003A4F", name = "log10(MSE × 1000)")
  }
  plot
}

# Penalty 0 cannot sit on a log axis. Park it just left of the smallest positive penalty.
floor_penalty <- function(penalty) {
  positive <- penalty[penalty > 0]
  ifelse(penalty <= 0, min(positive) / 5, penalty)
}

tuned <- summary_df %>% filter(penalty_mode == "default")
grid <- summary_df %>% filter(penalty_mode == "grid")

sigma_y_vals <- sort(unique(summary_df$sigma_eps_y))
sigma_w_vals <- sort(unique(summary_df$sigma_eps_w))
endogeneity_vals <- sort(unique(summary_df$endogeneity))
rho_vals <- sort(unique(summary_df$shared_error_rho))

# One folder per figure. The file name is only the parameters held fixed.
fig_dir <- function(name) {
  path <- file.path(OUT_DIR, name)
  dir.create(path, recursive = TRUE, showWarnings = FALSE)
  path
}

# ---------- Figure 1. MSE against sigma_y, for every other combination ----------
dir1 <- fig_dir("fig1")
for (sw in sigma_w_vals) {
  for (en in endogeneity_vals) {
    for (rho in rho_vals) {
      slice <- at_params(tuned, sw = sw, en = en, rho = rho)
      plot <- estimator_lines(
        slice, "sigma_eps_y", expression(sigma[y]),
        "MSE vs. outcome noise",
        slice_subtitle(sw = sw, en = en, rho = rho, note = "tuned penalty"),
        log_x = TRUE
      )
      save_plot(plot, file.path("fig1", param_tag(sw = sw, en = en, rho = rho)))
    }
  }
}

# ---------- Figure 2. MSE against the penalty grid, for every DGP cell ----------
# Each penalty gets the same horizontal length. A numeric axis piles 0, 0.001, and 0.01 together.
# Unpenalized estimators ignore the penalty, so their lines are flat.
dir2 <- fig_dir("fig2")
for (sy in sigma_y_vals) {
  for (sw in sigma_w_vals) {
    for (en in endogeneity_vals) {
      for (rho in rho_vals) {
        slice <- at_params(grid, sy = sy, sw = sw, en = en, rho = rho)
        lev <- sort(unique(round(slice$grid_penalty, 6)))
        penalty_labels <- ifelse(
          abs(lev) < 1e-8, "0",
          format(signif(lev, 3), trim = TRUE, scientific = FALSE, drop0trailing = TRUE)
        )
        slice$penalty_axis <- factor(round(slice$grid_penalty, 6), levels = lev, labels = penalty_labels)
        plot <- estimator_lines(
          slice, "penalty_axis", "Penalty",
          "MSE vs. penalty",
          slice_subtitle(sy = sy, sw = sw, en = en, rho = rho, note = "fixed penalty grid")
        )
        save_plot(plot, file.path("fig2", param_tag(sy = sy, sw = sw, en = en, rho = rho)))
      }
    }
  }
}

# ---------- Figure 3. MSE against endogeneity ----------
dir3 <- fig_dir("fig3")
for (sy in sigma_y_vals) {
  for (sw in sigma_w_vals) {
    for (rho in rho_vals) {
      slice <- at_params(tuned, sy = sy, sw = sw, rho = rho)
      plot <- estimator_lines(
        slice, "endogeneity", "Endogeneity",
        "MSE vs. endogeneity",
        slice_subtitle(sy = sy, sw = sw, rho = rho, note = "tuned penalty")
      )
      save_plot(plot, file.path("fig3", param_tag(sy = sy, sw = sw, rho = rho)))
    }
  }
}

# ---------- Figure 4. Phase over SNR and penalty ----------
# Two versions: raw MSE, and Isaac's benchmark (color is MSE relative to PCA).
dir4 <- fig_dir("fig4")
for (sy in sigma_y_vals) {
  for (en in endogeneity_vals) {
    for (rho in rho_vals) {
      slice <- at_params(grid, sy = sy, en = en, rho = rho) %>%
        mutate(
          penalty_axis = floor_penalty(grid_penalty),
          log_mse = log10(mean_mse * MSE_SCALE),
          log_ratio = log10(mse_ratio)
        )
      penalty_breaks <- sort(unique(slice$penalty_axis))
      penalty_labels <- ifelse(
        penalty_breaks < 1e-3, "0",
        format(signif(sort(unique(slice$grid_penalty)), 3), drop0trailing = TRUE)
      )
      snr_breaks <- sort(unique(slice$snr_x))
      snr_labels <- format(signif(snr_breaks, 2), drop0trailing = TRUE)
      tag <- param_tag(sy = sy, en = en, rho = rho)

      plot_mse <- phase_plot(
        slice, "snr_x", "penalty_axis", "log_mse",
        expression(SNR[X]), "Penalty",
        "Phase: MSE over SNR and penalty",
        slice_subtitle(sy = sy, en = en, rho = rho, note = "SNR of W is 0.79 times SNR of X"),
        log_x = TRUE, log_y = TRUE,
        x_breaks = snr_breaks, x_labels = snr_labels,
        y_breaks = penalty_breaks, y_labels = penalty_labels,
        vs_pca = FALSE
      )
      save_plot(plot_mse, file.path("fig4", paste0("mse_", tag)), width = 12, height = 8)

      plot_pca <- phase_plot(
        slice, "snr_x", "penalty_axis", "log_ratio",
        expression(SNR[X]), "Penalty",
        "Phase: MSE relative to PCA",
        slice_subtitle(sy = sy, en = en, rho = rho, note = "blue beats PCA; black curve is equal risk"),
        log_x = TRUE, log_y = TRUE,
        x_breaks = snr_breaks, x_labels = snr_labels,
        y_breaks = penalty_breaks, y_labels = penalty_labels,
        vs_pca = TRUE
      )
      save_plot(plot_pca, file.path("fig4", paste0("pca_", tag)), width = 12, height = 8)
    }
  }
}

# ---------- Figure 5. MSE against SNR of X ----------
dir5 <- fig_dir("fig5")
for (sy in sigma_y_vals) {
  for (en in endogeneity_vals) {
    for (rho in rho_vals) {
      slice <- at_params(tuned, sy = sy, en = en, rho = rho)
      plot <- estimator_lines(
        slice, "snr_x", expression(SNR[X]),
        "MSE vs. SNR of X",
        slice_subtitle(sy = sy, en = en, rho = rho, note = "tuned penalty"),
        log_x = TRUE
      )
      save_plot(plot, file.path("fig5", param_tag(sy = sy, en = en, rho = rho)))
    }
  }
}

# ---------- Figure 6. Same slice, with SNR of W on a second axis ----------
# sigma_x = sigma_w, so the two SNRs stay in a fixed ratio.
dir6 <- fig_dir("fig6")
for (sy in sigma_y_vals) {
  for (en in endogeneity_vals) {
    for (rho in rho_vals) {
      slice <- at_params(tuned, sy = sy, en = en, rho = rho)
      plot <- estimator_lines(
        slice, "snr_x", expression(SNR[X]),
        "MSE vs. SNR of X and W",
        slice_subtitle(sy = sy, en = en, rho = rho, note = "top axis is SNR of W"),
        log_x = FALSE
      ) +
        scale_x_log10(
          name = expression(SNR[X]),
          sec.axis = sec_axis(~ . * SIGNAL_W / SIGNAL_X, name = expression(SNR[W]))
      )
      save_plot(plot, file.path("fig6", param_tag(sy = sy, en = en, rho = rho)))
    }
  }
}

# ---------- Figure 7. Phase over SNR and rho_epsilon ----------
dir7 <- fig_dir("fig7")
for (sy in sigma_y_vals) {
  for (en in endogeneity_vals) {
    slice <- at_params(tuned, sy = sy, en = en) %>%
      mutate(log_ratio = log10(mse_ratio))
    snr_breaks <- sort(unique(slice$snr_x))
    plot <- phase_plot(
      slice, "snr_x", "shared_error_rho", "log_ratio",
      expression(SNR[X]), expression(rho[epsilon]),
      "Phase: MSE relative to PCA",
      slice_subtitle(sy = sy, en = en, note = "tuned penalty; blue beats PCA"),
      log_x = TRUE, log_y = FALSE,
      x_breaks = snr_breaks,
      x_labels = format(signif(snr_breaks, 2), drop0trailing = TRUE),
      y_breaks = sort(unique(slice$shared_error_rho)),
      vs_pca = TRUE
    )
    save_plot(plot, file.path("fig7", param_tag(sy = sy, en = en)), width = 12, height = 8)
  }
}

# ---------- Figure 8. MSE against rho_epsilon ----------
dir8 <- fig_dir("fig8")
for (sy in sigma_y_vals) {
  for (sw in sigma_w_vals) {
    for (en in endogeneity_vals) {
      slice <- at_params(tuned, sy = sy, sw = sw, en = en)
      plot <- estimator_lines(
        slice, "shared_error_rho", expression(rho[epsilon]),
        "MSE vs. shared-error correlation",
        slice_subtitle(sy = sy, sw = sw, en = en, note = "tuned penalty")
      )
      save_plot(plot, file.path("fig8", param_tag(sy = sy, sw = sw, en = en)))
    }
  }
}
