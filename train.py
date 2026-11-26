'''
Train models that predict a coffee's `rating`, and save them as pickle files.

- model_1.pickle: linear regression on `100g_USD`
- model_2.pickle: decision tree regressor on `100g_USD` and `roast_cat`
'''

import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

COFFEE_URL = ("https://raw.githubusercontent.com/leontoddjohnson/datasets/"
              "refs/heads/main/data/coffee_analysis.csv")

# Roast levels from lightest to darkest, so the numbers keep their order
ROAST_LEVELS = {
    "Light": 0,
    "Medium-Light": 1,
    "Medium": 2,
    "Medium-Dark": 3,
    "Dark": 4,
}


def roast_category(roast):
    '''
    Map a roast name to a number from 0 (Light) to 4 (Dark).

    Missing or unknown roasts become NaN, which the decision tree can handle.
    '''
    return ROAST_LEVELS.get(roast, np.nan)


def save_model(model, path):
    with open(path, "wb") as file:
        pickle.dump(model, file)


if __name__ == "__main__":
    coffee = pd.read_csv(COFFEE_URL)
    coffee["roast_cat"] = coffee["roast"].map(roast_category)

    # Exercise 1: linear regression on price alone
    lr = LinearRegression()
    lr.fit(coffee[["100g_USD"]], coffee["rating"])
    save_model(lr, "model_1.pickle")

    # Exercise 2: decision tree on price and roast
    dtr = DecisionTreeRegressor()
    dtr.fit(coffee[["100g_USD", "roast_cat"]], coffee["rating"])
    save_model(dtr, "model_2.pickle")
