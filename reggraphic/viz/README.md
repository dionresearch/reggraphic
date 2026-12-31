# Modules

## Common
- _to_frame
- _model_title
- _hat_matrix_and_p
- residual_metrics
- value_count

## Correlation
- acv_residuals(y, y_pred, lags=25, reference=True) - ACF of residuals / lag plot (alias acv)
- predictor_correlation_matrix(X, y=None, corr_type="pearson", hide_dup=True) - Correlation matrix heatmap (alias pcm)
- vif_bar(X, reference_lines=(5, 10), color=None) - variance inflation factor plot
- vif_values(X) - variance inflation factor

## Diagnostic
- cooks_d(y, y_pred, X=None, threshold=0.5, reference=True) - Cook's distance
- normal_pp(model=None, y=None, y_pred=None, X=None, reference=True) - normal P-P plot
- normal_qq(model=None, y=None, y_pred=None, X=None, reference=True) - normal Q-Q plot
- observed_vs_predicted(model=None, y=None, y_pred=None, X=None, reference=True) - observed vs predicted (alias obs_v_pred)
- scale_location(model=None, y=None, y_pred=None, X=None, reference=True) - scale-location plot

## Distribution
- residual_histogram(model=None, y=None, y_pred=None, X=None, bins=None, reference=True) - residual histogram
- residual_density(model=None, y=None, y_pred=None, X=None, reference=True) - residual density plot with gaussian kde

## GLM
- glm_quad(model=None, y=None, y_pred=None, X=None) - GLM diagnostic 2x2 grid

## Monitoring
- model_monitor(y, y_pred, y_test=None, y_pred_test=None, split_labels=("training", "test")) - regression metrics over time
- missing(X, warning=True) - Missing data heatmap.
- view(X=None, y=None, y_pred=None, n=12, color=None) - Scatter view of X, for y and predicted
- training_curve(model=None, y=None, y_pred=None, y_test=None, y_pred_test=None, metric=None) - Learning curve for training and validation

## Parallel
- parallel_coords(X, y, dimension, dimension_sort=None, by="value", text=None) - parallel coordinates plot

## Residuals
- residuals_vs_fitted(model=None, y=None, y_pred=None, X=None, reference=True) - residuals vs fitted (res_v_fit)
- residuals_vs_leverage(model=None, y=None, y_pred=None, X=None, contour=True) - residuals vs leverage (res_v_lev)
- residuals_vs_predictors(model=None, y=None, y_pred=None, X=None, reference=True) - residuals vs each predictor (res_v_pred)

All those with model parameter use sklearn models (with coef_, predict, and we compute residuals, leverage via hat matrix). When no y_pred is given, predictions are computed via model.predict(X).