
#CNN and its Concepts...
#Filters(kernels)...
#Filters actually check the left side, middle and right side and when the brightness changes sharply , the result is large

#e.g:- of vertical edge:
"""
[ 1  0 -1 ]
[ 1  0 -1 ]
[ 1  0 -1 ]

"""

#e.g of horizontal edge:
"""
[ 1  1  1 ]
[ 0  0  0 ]
[-1 -1 -1 ]

"""

#e.g of blurring:
"""
[ 1/9  1/9  1/9 ]
[ 1/9  1/9  1/9 ]      --> smoothing filter
[ 1/9  1/9  1/9 ]

"""

#e.g of sharpening:
"""
[ 0 -1  0 ]
[-1  5 -1 ]           --> This makes details stand out more clearly
[ 0 -1  0 ]

"""

#we write :
# tf.keras.layers.Conv2D(
#     32,                       #--> 32 filters are created and each learns something different
#     (3,3),                   #--> with 3x3 size
#     activation="relu"
# )


#Stride: It is the number of pixels by which we slide the filter across the image. If stride=1, we move the filter one pixel at a time. If stride=2, we move it two pixels at a time, and so on.
#Output size : (N-F)/S +1 (N=input size, F=filter size, S=stride)

#Larger the stride , lesser the memory consumed and faster the training but less accurate the model will be.
#But in this case , some fine details might get lost and the model might not be able to learn them.

#Padding: It is the process of adding extra pixels around the border of an image before applying a convolution operation. Padding helps to control the spatial dimensions of the output feature map and can also help preserve important information at the edges of the image.
#Types: Valid Padding & Same Padding

#Valid --> No padding is applied, and the output feature map will be smaller than the input image. The convolution operation is performed only on the valid regions of the input image, which means that the filter will not go beyond the boundaries of the image.
#Same --> Padding is applied to the input image so that the output feature map has the same spatial dimensions as the input image. 


###NOW to make fair comparisons, the Ai community uses benchmark datasets like MNIST, CIFAR-10, and ImageNet. These datasets are widely used for training and evaluating machine learning models, and they provide a standard set of images that researchers can use to compare the performance of different algorithms.
#MNIST --> contains 60,000 training images and 10,000 test images of handwritten digits (0-9) in grayscale format. Each image is 28x28 pixels in size.
#CIFAR-10 --> contains 60,000 color images in 10 classes, with 6,000 images per class. The images are 32x32 pixels in size and are divided into 50,000 training images and 10,000 test images.
#CIFAR is much more complex than MNIST because it contains images of real-world objects, such as airplanes, cars, and animals, which can vary in size, orientation, and lighting conditions. In contrast, MNIST contains simple images of handwritten digits that are relatively uniform in size and shape.


#A point to remember is that a filter is always learned, not manually designed
#Every filter specializes in detection of patterns
#If filters look random after training it indicates insufficient training, learning rate issues or network didnt learn useful patterns

#Now what the CNN learns-> filters
#What the CNN produces-> feature maps ( Activations)

#Activations are diff for every input image
#Every filter produces 1 one filter map

#If the img is actually of a Paper, suppose your model predicts a Rock,  FEATURE MAP helps u answer What was the CNN paying attention to?

# import tensorflow as tf
# import matplotlib.pyplot as plt
# import numpy as np

# # ==============================
# # LOAD MNIST
# # ==============================

# (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# x_train = x_train.astype("float32") / 255.0
# x_test = x_test.astype("float32") / 255.0

# x_train = np.expand_dims(x_train, axis=-1)
# x_test = np.expand_dims(x_test, axis=-1)

# # ==============================
# # BUILD CNN
# # ==============================

# model = tf.keras.Sequential([

#     tf.keras.layers.Input(shape=(28,28,1)),

#     tf.keras.layers.Conv2D(
#         32,
#         (3,3),
#         padding="same",
#         activation="relu"
#     ),

#     tf.keras.layers.MaxPooling2D((2,2)),

#     tf.keras.layers.Conv2D(
#         64,
#         (3,3),
#         padding="same",
#         activation="relu"
#     ),

#     tf.keras.layers.MaxPooling2D((2,2)),

#     tf.keras.layers.Flatten(),

#     tf.keras.layers.Dense(
#         128,
#         activation="relu"
#     ),

#     tf.keras.layers.Dense(
#         10,
#         activation="softmax"
#     )

# ])

# # ==============================
# # COMPILE
# # ==============================

# model.compile(

#     optimizer="adam",

#     loss="sparse_categorical_crossentropy",

#     metrics=["accuracy"]

# )

# # ==============================
# # TRAIN
# # ==============================

# history = model.fit(

#     x_train,
#     y_train,

#     validation_split=0.2,

#     epochs=5,

#     batch_size=32

# )

# # ==============================
# # TEST
# # ==============================

# loss, accuracy = model.evaluate(

#     x_test,
#     y_test

# )

# print(f"\nTest Accuracy: {accuracy:.4f}")

# # ==============================
# # VISUALIZE FILTERS
# # ==============================

# filters = model.layers[0].get_weights()[0]

# plt.figure(figsize=(8,8))

# for i in range(16):

#     plt.subplot(4,4,i+1)

#     plt.imshow(filters[:,:,0,i], cmap="gray")

#     plt.axis("off")

# plt.suptitle("First Layer Filters")

# plt.show()

# # ==============================
# # VISUALIZE FEATURE MAPS
# # ==============================

# activation_model = tf.keras.Model(

#     inputs=model.input,

#     outputs=model.layers[0].output

# )

# sample = np.expand_dims(x_test[0], axis=0)

# feature_maps = activation_model.predict(sample)

# plt.figure(figsize=(12,12))

# for i in range(16):

#     plt.subplot(4,4,i+1)

#     plt.imshow(feature_maps[0,:,:,i], cmap="viridis")

#     plt.axis("off")

# plt.suptitle("Feature Maps")

# plt.show()

# # ==============================
# # PREDICTION
# # ==============================

# prediction = model.predict(sample)

# print("\nPredicted Digit :", np.argmax(prediction))

# print("Actual Digit    :", y_test[0])