import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from apputil import *

COFFEE_URL = ("https://raw.githubusercontent.com/leontoddjohnson/datasets/"
              "refs/heads/main/data/coffee_analysis.csv")

sns.set_theme(context='notebook', style='whitegrid', font_scale=1.2)


@st.cache_data
def load_coffee():
    '''Download the coffee analysis data once and reuse it between reruns.'''
    return pd.read_csv(COFFEE_URL)


def simple_regression_plot(model, data, feature="100g_USD", target="rating",
                           log_x=True):
    '''
    Fit a regression model on a single feature of the coffee data and plot
    its predictions. Prices are very skewed (median about $6, max over $130),
    so the x-axis is log-scaled by default.

    Returns the matplotlib figure, so streamlit can display it.
    '''
    X = data[[feature]].to_numpy()
    y = data[target].to_numpy()

    # fit the model *in place*
    model.fit(X, y)

    # predict along an evenly spaced grid of prices, so the fitted line is
    # smooth (and a tree's steps show)
    spacing = np.geomspace if log_x else np.linspace
    x_grid = spacing(X.min(), X.max(), 500)
    y_preds = model.predict(x_grid.reshape(-1, 1))

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(x=X.reshape(-1), y=y, label="coffees", alpha=0.3, ax=ax)
    sns.lineplot(x=x_grid, y=y_preds, label="predictions", color="orange",
                 ax=ax)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(feature)
    ax.set_ylabel(target)
    return fig


st.write(
'''
# Week 10: Supervised Learning

Predicting a coffee's `rating` from its price per 100 grams (`100g_USD`),
using the [coffee analysis data](https://raw.githubusercontent.com/leontoddjohnson/datasets/refs/heads/main/data/coffee_analysis.csv).
''')

coffee = load_coffee()

model_name = st.radio("Model", ["Linear Regression", "Decision Tree"],
                      horizontal=True)

if model_name == "Linear Regression":
    model = LinearRegression()
else:
    max_depth = st.slider("Maximum tree depth", min_value=1, max_value=10,
                          value=2)
    model = DecisionTreeRegressor(max_depth=max_depth)

log_x = st.checkbox("Log-scale the price axis", value=True)

fig = simple_regression_plot(model, coffee, log_x=log_x)
fig.axes[0].set_title(f"{model_name}: rating vs. price")
st.pyplot(fig)

if model_name == "Linear Regression":
    st.write(f"Each extra dollar per 100g changes the predicted rating by "
             f"**{model.coef_[0]:.3f}** points "
             f"(intercept {model.intercept_:.2f}).")
