#3 types of classification:
# binary , multi level , multi label

#Odds:
# Probability of event happening / Probability of event not happening
# P/1-P

#logit (log-odds)
#log (p/1-p)= B0+B1x

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = load_breast_cancer(as_frame=True)

df = data.frame

print(df.head())

# ---------------------------------------------------
# Features & Target
# ---------------------------------------------------

X = df.drop("target", axis=1)

y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ---------------------------------------------------
# Create Model
# ---------------------------------------------------

model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)
predictions = model.predict_proba(X_test)   #or if simple 0 or 1 then model.predict
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

"""
False Positive (FP)

The model says YES, but reality is NO.

"""       #---> this indicates HIGH RECALL  and in case of FN then HIGH PRECISION


from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

# Get probabilities for the positive class
probabilities = model.predict_proba(X_test)[:, 1]

# Compute ROC values
fpr, tpr, thresholds = roc_curve(y_test, probabilities)

# Compute AUC
auc = roc_auc_score(y_test, probabilities)

print("AUC Score:", auc)

# Plot
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")

# Random classifier reference
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.show()

#now Decision Trees:
#how does tree separate the data?? 
#it chooses the question that separates the BESTTT . BUt how to decide the BEST?? we use Entropy ( disorder or
#uncertainty)

#machine learning always wants Low entropy in order to reduce the uncertainty

#Information gain = Entropy (before )- Entropy ( After)  --- > the thing that reduces the entropy the most

#Gini impurity:
#Only entropy isnt used. Scikit learn used Gini by default;   1- sigma P^2

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris(as_frame=True)
df = iris.frame

# Features
X = df.drop("target", axis=1)

# Target
y = df["target"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Decision Tree
tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,   #imp hyperparameter; it means "you may ask at most 3 levels of questions" in order to prevent overfitting
    random_state=42
)

# Train
tree.fit(X_train, y_train)

# Predict
predictions = tree.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy:.4f}")


#SVM (Support Vector Machines)
# ----> Support Vectors ( They are called such because if the far away points are deleted or something,
# nothing happens to the SVM line, but if they are removed or change, the SVM line changes , hence the name!)
#--> formula : w^t x + b (w=weights , x =input features , b = bias)

#hard margin vs soft margin

#SVC(C=1) ; C measure strictness  ---> higher the C , higher the strictness leading to overfitting
#THE KERNEL TRICK!!---> the paper example
#The kernel trick lets SVM compute the effect of 
#that transformation without explicitly creating all those new dimensions.

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris(as_frame=True)
df = iris.frame

# Features
X = df.drop("target", axis=1)

# Labels
y = df["target"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create SVM
model = SVC()

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)