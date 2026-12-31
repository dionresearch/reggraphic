# reggraphic package
Interactive regression diagnostic plots and tables for scikit-learn.

![early mechanical calculator](calculator_patent.png)

> “For us the most useful plot will be one that might reveal the unexpected or the unobvious. Sometimes a plot 'in the large' will do this. Usually, however, it is the plot of residuals that has the greatest use and the greatest impact. ” – John W Tukey, *Exploratory Data Analysis* (1977)

## Module contents

```{eval-rst}
.. automodule:: reggraphic
   :members:
   :inherited-members:
   :show-inheritance:
```
## Submodules

### reggraphic.common

```{eval-rst}
.. automodule:: reggraphic.common
   :members:
   :inherited-members:
   :show-inheritance:
```

### reggraphic.essential

By starting a python script or a notebook with `from classgraphic.essential import *`,
all the basic elements are loaded to start exploring data, build linear classification
models and evaluate them.

Specifically, essential exposes the following tables:

- **`metrics_table`** – MAE, MSE, RMSE, MAPE, sMAPE, R‑squared, adjusted R‑squared
- **`mean_absolute_error_table`** – Mean Absolute Error
- **`mean_squared_error_table`** – Mean Squared Error
- **`r2_table`** – R‑squared
- **`residuals_table`** – Residuals
- **`describe`** – Dataframe statistics (quantiles, mode, frequency, etc.)
- **`table`** – Generic helper to build any table

And the following charts:

- **`scale_location`** – Scale‑location plot
- **`normal_qq`** – Normal Q‑Q plot
- **`cooks_d`** – Cook’s D (distance)
- **`observed_vs_predicted`** – Observed vs. predicted
- **`residuals_vs_leverage`** – Residuals vs. leverage
- **`residuals_vs_predictors`** – Residuals vs. each predictor
- **`residuals_vs_fitted`** – Residuals vs. fitted values
- **`residual_histogram`** – Residual histogram
- **`residual_density`** – Residual density with Gaussian KDE
- **`glm_diagnostics`** – GLM diagnostic 2×2 grid
- **`model_monitor`** – Regression metrics over time
- **`missing`** – Heatmap of missing data
- **`view`** – Scatter view of predictors, target and predictions
- **`training_curve`** – Learning curve for training and validation

For templates:

- set_default_template

`reggraphic.essential` also sets the default template to "dion", which unifies
the look of all visualizations and tables around a gradient of cyan, with light background and
lines.

Finally, it also imports `numpy as np`, `pandas as pd`, `plotly.express as px`, `plotly.graph_objects as go`
and `make_regression`, `train_test_split` and `LinearRegression` from `sklearn`.

### reggraphic.table

```{eval-rst}
.. automodule:: reggraphic.table
   :members:
   :inherited-members:
   :show-inheritance:
```

### reggraphic.template

```{eval-rst}
.. automodule:: reggraphic.template
   :members:
   :inherited-members:
   :show-inheritance:
```

### reggraphic.viz

```{eval-rst}
.. automodule:: reggraphic.viz
   :members:
   :inherited-members:
   :show-inheritance:
```

### reggraphic.viz.common

```{eval-rst}
.. automodule:: reggraphic.viz.common
   :members:
   :inherited-members:
   :show-inheritance:
```

### reggraphic.viz.correlation

```{eval-rst}
.. automodule:: reggraphic.viz.correlation
   :members:
   :inherited-members:
   :show-inheritance:
```

### reggraphic.viz.diagnostic

```{eval-rst}
.. automodule:: reggraphic.viz.diagnostic
   :members:
   :inherited-members:
   :show-inheritance:
```

### reggraphic.viz.distribution

```{eval-rst}
.. automodule:: reggraphic.viz.distribution
   :members:
   :inherited-members:
   :show-inheritance:
```

### reggraphic.viz.glm

```{eval-rst}
.. automodule:: reggraphic.viz.glm
   :members:
   :inherited-members:
   :show-inheritance:
```

### reggraphic.viz.monitoring

```{eval-rst}
.. automodule:: reggraphic.viz.monitoring
   :members:
   :inherited-members:
   :show-inheritance:
```

### reggraphic.viz.residuals

```{eval-rst}
.. automodule:: reggraphic.viz.residuals
   :members:
   :inherited-members:
   :show-inheritance:
```
