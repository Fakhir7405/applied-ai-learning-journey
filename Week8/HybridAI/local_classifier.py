from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",                                        #This model will predict positive or negative reviews along with a confidence score
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

def classify_review(review):
    result = classifier(review)[0]

    return {
        "label": result["label"],
        "score": float(result["score"])
    }