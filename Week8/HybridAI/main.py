from local_classifier import classify_review
from gemini_pipeline import explain_review

review = input("Enter review: ")

prediction = classify_review(review)

print("\nLocal Prediction")
print(prediction)

print("\nGenerating Explanation...")

response = explain_review(
    review,
    prediction["label"]
)

print(response)