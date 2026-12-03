import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

diamonds = pd.read_csv("diamonds.csv")
diamond_sample = diamonds.sample(1000, random_state=123)

X = diamond_sample.drop(columns=["cut", "color", "clarity", "price"])
y = diamond_sample["price"]

# Split data into train and test sets
Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.3, random_state=123)

# Define a standardization scaler to transform values
# Your code here
scaler = StandardScaler()

# Apply scaler
Xtrain = scaler.fit_transform(Xtrain)
Xtest = scaler.transform(Xtest)

# Initialize a multilayer perceptron regressor with random_state=42, three hidden layers of 50 nodes each, 
# an adaptive learning rate of 0.01, a batch size of 100, and a maximum of 300 iterations
mlpDiamond = MLPRegressor(random_state=42, hidden_layer_sizes=(50,50,50), learning_rate='adaptive', learning_rate_init=0.01, batch_size=100, max_iter=300)
mlpDiamond.fit(Xtrain, ytrain)

# Fit the model to the training data
# Your code here

# Print the R-squared score for the training data
print("Score for the training data: ", round(mlpDiamond.score(Xtrain, ytrain), 4))
print("Score for the testing data: ", round(mlpDiamond.score(Xtest, ytest), 4))
