#Diff b/w ML and DL:
#In ML, you are the feature engineer yourself. If u want a model to predict whether its a cat or dog; 
#you provide the features yourself  whereas in DL , the computer detects itself.
#So we can say that DL is a specialized subset of ML.

"""
Machine Learning:  Human ---> Feature Engineering ---> Model
Deep Learning:     Raw Data ---> Neural Network ---> Learns ---> Predicts

"""


import numpy as np

inputs = np.array([2, 3])
weights = np.array([0.5, 0.8])
bias = 1

z = np.dot(inputs, weights) + bias  

print(z)

#sigmoid --> bw 0 and 1
#tanh --> bw -1 and 1
#relU --> bw 0 to infinity (THE KING!)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))

print(sigmoid(2))
print(sigmoid(-2))



print(np.tanh(2))
print(np.tanh(-2))



def relu(x):
    return np.maximum(0, x)

print(relu(-5))
print(relu(6))


#weight update using back prop.
learning_rate = 0.1

weight = 1

gradient = -4

new_weight = weight - learning_rate * gradient

print(new_weight)

##########################################
# Input
x = 2

# Actual Output
y = 6

# Initial Weight
w = 1

# Bias
b = 0

# Learning Rate
lr = 0.1

# Forward Pass
prediction = x * w + b

# Loss
loss = 0.5 * (y - prediction) ** 2

print("Prediction:", prediction)
print("Loss:", loss)

# Backpropagation
gradient = (prediction - y) * x

print("Gradient:", gradient)

# Weight Update
w = w - lr * gradient

print("Updated Weight:", w)

# New Prediction
prediction = x * w + b

print("New Prediction:", prediction)