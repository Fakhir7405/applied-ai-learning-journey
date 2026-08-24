#Serialization means converting a Python object into a file so that it can be stored and loaded later.
#Even an entire Pipeline can also be serialized.
#Lib:- Pickle and Joblib ( just like USB drives)

import pickle

#with open("model.pkl","wb") as file:  # wb means write binary

   # pickle.dump(model,file)


#with open("model.pkl","rb") as file:            rb means read binary

  #  model = pickle.load(file)    


#pickle is slower for large Numpy arrays but can save almost every Python object
#wheras Joblib is faster, optimized for Numpy arrays, efficient storage, serialization and deserialization

#JOBlib:
# from joblib import dump

# dump(model, "model.pkl")

# model = load("model.pkl")   --> loading



##What actually gets saved in .pkl??
#---> learned coefficients, intercept, config. , info. for predictions


##What does not??
#---> Your dataset, entire python script, comments , plots, readME etc...


##Concept of Model Versioning:
#Model versioning allows us to track improvements, reproduce previous results, roll back to older models if needed, and maintain a reliable deployment history.
#Like customer_segmentation_v1.pkl  then v2 and so on...