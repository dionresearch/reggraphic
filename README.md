# reggraphic

[![made-with-python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg)](https://www.python.org/)
[![image](https://img.shields.io/pypi/v/reggraphic.svg)](https://pypi.python.org/pypi/reggraphic)

![Dev](https://github.com/dionresearch/reggraphic/actions/workflows/dev.yml/badge.svg)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/dionresearch/reggraphic/HEAD?labpath=notebooks%2FRegGraphic_iris_demo.ipynb)

Interactive regression diagnostic plots for scikit-learn.

![drafting machine](https://github.com/dionresearch/reggraphic/raw/main/docs/source/calculator_patent.png)

> "For us the most useful plot will be one that might reveal the unexpected or the unobvious. Sometimes a plot 'in the large' will do this. Usually, however, it is the plot of residuals that has the greatest use and the greatest impact. " – John W Tukey, *Exploratory Data Analysis* (1977)

# Major features

## Tables (Plotly & Pandas)

- **`metrics_table`** – MAE, MSE, RMSE, MAPE, sMAPE, R-squared, adjusted R-squared
- **`mean_absolute_error_table`** – Mean Absolute Error
- **`mean_squared_error_table`** – Mean Squared Error
- **`r2_table`** – R-squared
- **`residuals_table`** – Residuals
- **`describe`** – Dataframe statistics (quantiles, mode, frequency, etc.)
- **`table`** – Generic helper to build any table

## Charts (Plotly)

- **`acv_residuals`** - ACF of residuals / lag plot (alias acv)
- **`predictor_correlation_matrix`** - Correlation matrix heatmap (alias pcm)
- **`vif_bar`** - variance inflation factor plot
- **`scale_location`** – Scale-location plot
- **`normal_pp`** – Normal P-P plot
- **`normal_qq`** – Normal Q-Q plot
- **`cooks_d`** – Cook's D (distance)
- **`observed_vs_predicted`** – Observed vs. predicted
- **`residuals_vs_leverage`** – Residuals vs. leverage
- **`residuals_vs_predictors`** – Residuals vs. each predictor
- **`residuals_vs_fitted`** – Residuals vs. fitted values
- **`residual_histogram`** – Residual histogram
- **`residual_density`** – Residual density with Gaussian KDE
- **`glm_quad`** – GLM diagnostic 2x2 grid
- **`model_monitor`** – Regression metrics over time
- **`missing`** – Heatmap of missing data
- **`training_curve`** – Learning curve for training and validation
- **`view`** – Scatter view of predictors, target and predictions

# Quickstart

```python
from reggraphic.essential import *

# load data (example: the iris dataset)
import plotly.express as px

df = px.data.iris()

# show dataframe statistics
describe(df, transpose=True).show()
```

![describe](https://github.com/dionresearch/reggraphic/raw/main/docs/source/describe.png)

```python
# check missing data
missing(df)
```

![missing](https://github.com/dionresearch/reggraphic/raw/main/docs/source/missing.png)

```python
# split features / target (species_id is the numeric encoding of species)
X = df.drop(columns=["species", "species_id"])
y = df["species_id"]

# quick regression demo
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42
)

# fit model
model = LinearRegression()
model.fit(X_train, y_train)

# predictions
y_pred = model.predict(X_test)

# regression metrics table
metrics_table(y_test, y_pred).show()
```

![metrics](https://github.com/dionresearch/reggraphic/raw/main/docs/source/metrics.png)

```python
# residuals vs. fitted
residuals_vs_fitted(model, y=y_train, X=X_train).show()
```

![residuals_vs_fitted](https://github.com/dionresearch/reggraphic/raw/main/docs/source/residuals_vs_fitted.png)

```python
# GLM diagnostics
glm_quad(model, y=y_train, X=X_train).show()
```

![glm_quad](https://github.com/dionresearch/reggraphic/raw/main/docs/source/glm_quad.png)

This concludes the quickstart. For more examples, see the `notebooks` and `docs` folders on GitHub and the full documentation at [dionresearch.github.io/reggraphic](https://dionresearch.github.io/reggraphic/).

# Requirements

- Python 3.11 or later
- numpy
- pandas
- plotly ≥ 5.0
- scikit-learn

# Install

## Conda

```sh
conda create -n reggraphic python=3.10
conda activate reggraphic
```

## UV

```sh
uv sync
uv run python -m pip install -e . --extra dev
```

## From source

```sh
python -m pip install -e .
```

## From GitHub

```sh
pip install git+https://github.com/dionresearch/reggraphic
```

# Tests

Run the test suite with `uv`:

```sh
uv sync
uv run pytest tests/ -v
```

# Credits & history

- [AUTHORS.md](AUTHORS.md) – development lead and credits
- [HISTORY.md](HISTORY.md) – release history

# See also

- [classgraphic](https://github.com/dionresearch/classgraphic) – like reggraphic but for clasification
- [stemgraphic](https://github.com/dionresearch/stemgraphic) – visualization of data and text
- [Hotelling](https://github.com/dionresearch/hotelling) – Hotelling T2 tests and anomaly detection

