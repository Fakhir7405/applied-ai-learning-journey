# import tensorflow as tf

# from tensorflow.keras.applications import ResNet50

# base_model = ResNet50(

#     weights="imagenet",

#     include_top=True   #keeps GoogleNet's final layer (1000 classes) intact

# )
# base_model.summary()

# #Now if we write this:
# base_model = ResNet50(

#     weights="imagenet",

#     include_top=False,   #This included only te feature maps

#     input_shape=(224,224,3)


# )


# ###########NEW MODEL:

# model = tf.keras.Sequential([

#     base_model,

#     tf.keras.layers.GlobalAveragePooling2D(),     #Now instead of Flatten we use GlobalAveragePooling2D which takes the average of each feature map and reduces the number of parameters(much faster)


#     tf.keras.layers.Dense(
#         128,
#         activation="relu"
#     ),

#     tf.keras.layers.Dropout(0.3),

#     tf.keras.layers.Dense(
#         3,
#         activation="softmax"
#     )

# ])


# ##########################################

# #from tensorflow.keras.applications.resnet50 import preprocess_input

# IMG_SIZE = (224,224)

# BATCH_SIZE = 32

# train_dataset = tf.keras.utils.image_dataset_from_directory(

#    # train_dir,

#     image_size=IMG_SIZE,

#     batch_size=BATCH_SIZE

# )

# test_dataset = tf.keras.utils.image_dataset_from_directory(

#  #   test_dir,

#     image_size=IMG_SIZE,

#     batch_size=BATCH_SIZE

# )

# train_dataset = train_dataset.map(  #map is used to apply a function to each element of the dataset

#     lambda x,y: (preprocess_input(x), y)

# )

# test_dataset = test_dataset.map(

#     lambda x,y: (preprocess_input(x), y)

# )

# AUTOTUNE = tf.data.AUTOTUNE     #we perform performance optiization by prefetching the data. If not , the model will have to wait for the data to be loaded into memory before it can start training.

# train_dataset = train_dataset.prefetch(AUTOTUNE)

# test_dataset = test_dataset.prefetch(AUTOTUNE)

# base_model = ResNet50(

#     weights="imagenet",

#     include_top=False,

#     input_shape=(224,224,3)

# )

# base_model.trainable = False   #freeze the resnet ( only our classifier will learn)

# model = tf.keras.Sequential([

#     base_model,

#     tf.keras.layers.GlobalAveragePooling2D(),

#     tf.keras.layers.Dense(

#         128,

#         activation="relu"

#     ),

#     tf.keras.layers.Dropout(

#         0.3

#     ),

#     tf.keras.layers.Dense(

#         3,

#         activation="softmax"

#     )

# ])

# model.compile(

#     optimizer="adam",

#     loss="sparse_categorical_crossentropy",

#     metrics=["accuracy"]

# )

# model.summary()

# history = model.fit(

#     train_dataset,

#     validation_data=test_dataset,

#     epochs=10

# )


# loss,accuracy = model.evaluate(

#     test_dataset

# )

# print(f"Accuracy : {accuracy:.4f}")

# print(f"Loss : {loss:.4f}")

# model.save(

#     "saved_model/resnet_rps.keras"

# )