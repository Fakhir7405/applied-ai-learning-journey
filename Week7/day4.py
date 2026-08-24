#Feature extraction --> when dataset is small(500-5000 images)
#Fine Tuning --> when dataset is large(5000-20000 images)
#Fine Tuning or training from scratch --> when dataset is very large(100000+ images)

#CLIP(Contrastive Language-Image Pretraining) is a model developed by OpenAI that can understand images and text together.
# It can be used for various tasks such as image classification, object detection, and more.
#Its basically like connecting the image and text together in a way that the model can understand both modalities.

#It has 2 networks: Image Encoder and Text Encoder.
#The image encoder takes an image as input and produces a feature vector that represents the image. 
#The text encoder takes a text description as input and produces a feature vector that represents the text.
#The model is trained to maximize the similarity between the image and text feature vectors for matching pairs, while minimizing the similarity for non-matching pairs.

#This ability is basically called Zero-Shot Learning, which means that the model can recognize objects or concepts that it has never seen before, based on their textual descriptions.

#Text Prompts a panda, a lion , at tiger.  Then CLIP computes Image Encoder-> Image Vector and Text Encoder -> Text Vector.
# Then it computes the similarity between the two vectors. The higher the similarity, the more likely the image matches the text description.
#This similarity is called cosine similarity, which is a measure of similarity between two non-zero vectors of an inner product space that measures the cosine of the angle between them.


"""
Model	   Task	                        Needs Training?	                   Output
CNN	Image Classification	            ✅ Yes	                       One class
ResNet	Advanced Image Classification	✅Usually fine-tune	           One class
YOLO	Object Detection	            ✅ Pretrained/Fine-tune	       Many objects + locations
CLIP	Vision + Language	            ❌ No (for zero-shot)	       Best text match

"""