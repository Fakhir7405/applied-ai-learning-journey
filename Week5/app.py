from flask import Flask, request
app=Flask(__name__)  #creates your web application

@app.route("/") # means when someone visits local host, Flask runs the home() function  --> basically connects a URL to python function
def home():
    return " <h1>Hello World!</h1>"  #or simple  "Hello World!"

#now a route is basically a URL
#@ is a decorator
#when we open browser we see Hello World even tho we didnt define GET method (which is assigned by Default.)

@app.route("/about")
def about():
    return "This is my API"

#so we have 2 URLS and 1 Flask App till now.

@app.route("/search")
def search():
    movie=request.args.get("movie")
    return f"You searched for {movie}."

#POST method:
@app.route("/login", methods=["POST"])
def login():

    username = request.form.get("username")

    return f"Welcome {username}"

#But can this be tested in chrome ? NO!!
#http://127.0.0.1:5000/login  always sends a GET request. So for POST, we use tools like POSTMAN, Insomnia, Curl



#JSON --> THE language of APIs
@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()  # reads the JSON body and converts to Python Dictionary

    age = data["age"]

    salary = data["salary"]

    return f"Age: {age}, Salary: {salary}"


#Now what do companies do actually? They train the model once, save it and then use forever.
#Python gives a lib called the JOblib--> for saving
#from joblib import dump

#dump(model, "house_price_model.pkl")   --> .pkl means pickle file . Think of it like saving data to disk like docs, instead here its an ML model.



if __name__=="__main__":
    app.run(debug=True)  #With debug, flask automatically reloads whenever you save the file


#now lets suppose we extract like this:-
#area=data["area"]
#but we cant do model.predict() after it bcz sckit learn still expects 2D arrays( one sample must be inside another sample)



#Why don't we train the model inside the Flask route?
#Because training is computationally expensive. The model is trained once offline, saved to disk,
#loaded once when the server starts, and reused for every prediction request.


#Now comes Postman
