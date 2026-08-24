#TensorFlow:
#--> Think of tensor as the "language" TensorFlow understands

#A tensor is basically a container for numbers
#more like a general version of number, list , table , multi dimensional array

#0D Tensor( scalar ) --> 1 single value
import tensorflow as tf
import os

#os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"    #this hides the info messages and most startup messages
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

scalar=tf.constant(20)
print(scalar)

#1D Tensor (vector) --> multiple values
#--> like 1 row

vector =tf.constant([10,20,30])
print(vector)

#2D Tensor ( matrix) --> rows & columns
matrix=tf.constant([
    [1,2],
    [3,4]
])
print(matrix)

#3D Tensor --> imagine multiple matrices stacked together
tensor3d = tf.constant([
    [
        [1,2],
        [3,4]
    ],
    [
        [5,6],
        [7,8]
    ]
])

print(tensor3d)

#4D Tensor (a batch of images)

#Now why does DL use Tensors?? Suppose we are training on 10,000 images . Now tensorFlow will obv not go thru them one by one. 
#Instead it stores everything in 1 giant Tensor
#Every Tensor has a shape

#There is a difference bw Rank and Shape
#Rank= number of dimensions
#suppose Tensor=[1,2,3] , then shape=(3,), rank=1

#TensorFLow has advantages over Numpy as it can integrate with neural networks and compute gradients

#Operations:
a=tf.constant([1,2,3])
b=tf.constant([4,5,6])

print(a+b)

A = tf.constant([
    [1,2],
    [3,4]
])

B = tf.constant([
    [5,6],
    [7,8]
])

print(tf.matmul(A,B))  #matrix multiplication


###################
# You make a model, compile , then train

#Creation
from tensorflow.keras.models import Sequential  #one layer after another is called Sequential
from tensorflow.keras.layers import Dense   #means every neuron connects to every neuron in the previous layer; hence called the fully connected layer

model=Sequential()
model.add(Dense(8,activation="relu", input_shape=(3,)))  # it means create 8 neurons with activation and 3 input features
model.add(Dense(4,activation="relu"))
model.add(Dense(1))

model.summary()

#Compilation (tells the model how to learn)
model.compile(
    optimizer="adam",
    loss="mse",  #for regression , binary_crossentropy for binary classfication ....
    metrics=["mae"]
)

#Training
history = model.fit(   #history object is stored

  #  X_train,

   # y_train,

    epochs=20,   # means the dataset completely 20 times

    batch_size=32   # means divide the entries into 32 portions or batches

)

#Evaluation
#loss, accuracy = model.evaluate(X_test, y_test)   bcz obv we want to test on the testing data not the training one

#Prediction
#--> gives individual prediction

#history object printing what it contains:
print(history.history.keys())


#plotting accuracy vs epochs
import matplotlib.pyplot as plt

plt.plot(history.history["accuracy"], label="Training Accuracy")

plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.show()

#plotting loss
plt.plot(history.history["loss"])

plt.plot(history.history["val_loss"])

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.show()

#Validation accuracy ---> accuracy on the unseen testing data


