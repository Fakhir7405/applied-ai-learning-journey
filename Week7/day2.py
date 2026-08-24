#Transfer Day:
#Its the process of taking a model that has already been trained on a large dataset and using it as a starting point for a new task. This is especially useful when you have limited data for the new task, as the pre-trained model has already learned useful features from the large dataset.

#Companies like Meta, Google and Microsoft train models on datsets containing millions of images
#Some famous CNNS that are commonly used for transfer learning are VGG16, ResNet50, InceptionV3, and MobileNet. These models have been trained on large datasets like ImageNet and can be fine-tuned for specific tasks.

#How does a model trained on images of cats and dogs help in identifying images of cars and trucks? The answer lies in the fact that the early layers of a CNN learn to detect low-level features like edges, corners, and textures, which are common across different types of images.
#These features can be useful for a wide range of tasks, including object detection, image classification, and segmentation.
#Almost every img contains edges, lines , corners, curves and textures
#|
#|-> These are called low-level features and are learned by the early layers of a CNN

#High-Level Features: As we go deeper, the CNN combines them into faces, fingers, paws , windows etcc etcc

#Now which layers are useful?
#Early layers-> reusable
#Middle layers-> mostly reusable
#Final layers-> veryyy task- specific

#Now ResNet( residual network ).
#Before resNet, people thought adding more CNN layers would increase accuracy but that wasnt the case!
#After experiments, the network wasnt overfitting, underfitting but rather it was something called the Vanishing Gradient Problem

#Gradient: Basically Instructions telling every layer how to improve
#as networks became deeper , training slowed down ,early layers stopped learning.

#NOw instead of forcing data thru every layer, they created a shortcut called the Residual Connection or Skip Connection which allows the data to skip one or more layers and go directly to a later layer. 
#This helps to preserve the gradient and allows the early layers to continue learning.

#In our feature extraction model, only the dense layer learned.
#but if we want to move from cats , dogs to cars and trucks, we need to retrain the model on the new dataset. This is called Fine-Tuning. In fine-tuning, we unfreeze some of the layers of the pre-trained model and train them on the new dataset.
#This allows the model to learn new features that are specific to the new task while still leveraging the knowledge it has gained from the original task.


