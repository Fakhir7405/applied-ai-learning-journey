from flask import Flask, request, jsonify

app = Flask(__name__)


@app.route("/student", methods=["POST"])
def student():

    data = request.get_json()

    return jsonify({

        "message": "Student received successfully!",

        "student": {

            "name": data["name"],
            "age": data["age"],
            "city": data["city"]

        }

    })


if __name__ == "__main__":
    app.run(debug=True)