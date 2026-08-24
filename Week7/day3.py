#Img Classification vs Object Detection vs Segmentation

#Image Classification : " A cat sitting on a chair"  --> model will only tell that there is a cat
#Object Detection : " A cat sitting on a chair"  --> model will tell that there is a cat and also draw a bounding box around the cat(every object gets a label and confidence score)
#Segmentation : " A cat sitting on a chair"  --> model will tell that there is a cat and also draw a mask around the cat (colors every pixel with a label)  --> basically the exact cat shape

#Now comes YOLO (You only look once) -> which is an object detection model that is very fast and accurate(its not a classifier)
#Older models look again and again and again but YOLO looks only once and predicts the bounding boxes and class probabilities for each object in the image.
#YOLO is widely used in real-time applications like self-driving cars, surveillance systems, and robotics.

#CNN does this :- img -> cnn -> "rock"
#YOLO:- img -> dog, cat, car, person etc (all in one forward pass)

#And how it does that?? It divides the image into a grid and for each grid cell, it predicts a fixed number of bounding boxes and class probabilities. 
#It then applies non-max suppression to remove duplicate boxes and keep only the best ones.
#We get parameters like x,y, width, height, confidence score and class probabilities for each bounding box.

#Basically detection tells u "I know where the dog is"   --> itll draw a bounding box around the dog and tell u "this is a dog"  --> but it doesnt know which pixels belong to the dog
#And segementation tells u "I know where the dog is and also which pixels belong to the dog"  --> so it knows where the dog starts and ends

#Types of Segmentation :-
#1. Semantic Segmentation : It classifies each pixel into a class label but doesnt differentiate
#2. Instance Segmentation : It classifies each pixel into a class label and also differentiates between different instances of the same class  (yolov8 supports this)

#Detection is faster than segmentation because it only needs to predict bounding boxes and class probabilities, while segmentation needs to predict a mask for each object.
#Detection predicts only 4 parameters (x,y,width,height) for each object, while segmentation predicts a mask for each object which is more complex and requires more computation.
