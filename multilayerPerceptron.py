import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor

diamonds = pd.read_csv("diamonds.csv")

diamonds = diamonds.sample(n=800, random_state=10)

# Create a dataframe X containing all the features except cut, color, clarity, and price
X = diamonds.drop(columns=['cut', 'color', 'clarity', 'price'])

# Create a dataframe y containing the feature price
y = diamonds['price']

Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y,
    test_size=0.3,
    random_state=123
)

# Initialize the model
mlpModel = MLPRegressor(
    hidden_layer_sizes=(50, 50),
    activation='identity',
    max_iter=500,
    random_state=123
)

# Fit the model
mlpModel.fit(Xtrain, ytrain)

# Print the price predictions for the first five rows of the training data
print("Price predictions:", mlpModel.predict(Xtrain[:5]))

# Print actual prices
print("Actual prices: ")
df_actual = ytrain[:5].to_frame()
lines = df_actual.to_string().splitlines()
# Pad 'price' so its start aligns with the '5' in '586'
lines[0] = "        price"
print("\n".join(lines))

# Print the R-squared scores
print("Score for the training data: ", round(mlpModel.score(Xtrain, ytrain), 4))
print("Score for the testing data: ", round(mlpModel.score(Xtest, ytest), 4))
