"""Essential components for quick visualization."""

from reggraphic.table import (
    mean_absolute_error_table,
    mean_squared_error_table,
    r2_table,
    describe,
    residuals_table,
    table,
    metrics_table,
)

from reggraphic.template import set_default_template

from reggraphic.viz.correlation import (
    acv,
    acv_residuals,
    pcm,
    predictor_correlation_matrix,
    vif_bar,
    vif_values,
)
from reggraphic.viz.diagnostic import (
    cooks_d,
    normal_pp,
    normal_qq,
    obs_v_pred,
    observed_vs_predicted,
    scale_location,
)
from reggraphic.viz.distribution import (
    residual_density,
    residual_histogram,
)
from reggraphic.viz.glm import glm_quad

from reggraphic.viz.monitoring import (
    missing,
    model_monitor,
    training_curve,
    view,
)

from reggraphic.viz.parallel import parallel_coords

from reggraphic.viz.residuals import (
    res_v_fit,
    residuals_vs_fitted,
    res_v_lev,
    residuals_vs_leverage,
    residuals_vs_predictors,
    res_v_pred,
)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

set_default_template()
