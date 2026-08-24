from flask import Flask, request, jsonify
from joblib import load

app = Flask(__name__)

#model = load("house_price_model.pkl")     #we loaded the model once, instead of training it

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()    #when client sends data we receive in the form of JSON , which is then converted into a Python Dictionary

    area = data["area"]
    bedrooms = data["bedrooms"]

    # prediction = model.predict(    #since scikit learn accepts 2D , we need double brackets
    #     [[area, bedrooms]]
    # )

    return jsonify({
        "area": area,
        "bedrooms": bedrooms,
        "message": "API is working successfully!"
    })

if __name__ == "__main__":

    app.run(debug=True)