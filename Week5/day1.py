#A Hyperparameter is a value that is choosen before training a model . A model obv cannot
#learn by itself...
#---> Hyperparamters vs Parameters

#we do hyperparamter tuning in order to prevent over and under fitting

#Decision Tree :-
#---> max_depth 
#---> min_samples_split
#example min_samples_split=5  ---> it means you are allowed to split until '5' samples remain
#min_samples_leaf=7 ---> means every final prediction/leaf must contain '7' samples
#criterion= entropy or gini (default one)
#max_features--> number of features considered at each split

#Concept of Grid Search:

# from sklearn.tree import DecisionTreeClassifier
# from sklearn.model_selection import GridSearchCV

# model = DecisionTreeClassifier()

# parameters = {

#     "max_depth":[2,4,6,8],

#     "criterion":[
#         "gini",
#         "entropy"
#     ]

# }

# #explanation of all the paramaters
# grid = GridSearchCV(

#     estimator=model,  #choose which model u want SVM, Random forest ???

#     param_grid=parameters,   #all the paramters like max depth, gini or entropy ....

#     cv=5,    #folds required

#     scoring="accuracy",

#     n_jobs=-1,   #cpu cores required ; 1 = 1 core , 2= cores, -1= all available

#     verbose=2,  #output provided on runtime continously,  0 or 1 or 2

#     refit=True   #train the BEST model once again or not

# )

# #grid.fit(X_train,y_train)

# print(grid.best_params_)

# print(grid.best_score_)


#The major disadvantage of Grid Search:- Combinatorial explosion(rapid or exponential growth of the possible combinations)
#that is why random search for invented
#another problem with grid search is that max depth allows ; max depth= 1-10... and min_Samples_split=2 or 4 or 6 or 8 or 10


#NOW Random Search:
#INstead of checking all the combinations , random search just checks for some random features
#But wouldnt this reduce the percentage of finding the best solution??
#NAHH Research by Bergstra & Bengio (2012) showed that in many real problems,
#Random Search finds solutions just as good as Grid Search while evaluating far fewer combinations.
#Bcz not every hyperparamater matters equally!!
#The only thing diff in its paramaters is n_iter= ? . The rest is same!

#if the search space is:
#small--> grid
#medium or large--> random
#huge and expensive --> Bayesian optimization

#Now comes the Bayesian Optimization:
#This learns from its previous searches.
#Its like: "Based on everything I've learned so far... where is the next most promising place to look? "
#Thats basically the method the big companies like OpenAI, Google DeepMind, Tesla, Uber, Microsoft, and Netflix use...
#But its the same as Random as it doesnt guarantee the best result but usually finds excellent sol. with far less eval.



#CODE

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from scipy.stats import randint

# =====================================================
# LOAD DATASET
# =====================================================

data = load_breast_cancer()

X = data.data
y = data.target

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# BASE MODEL
# =====================================================

print("=" * 60)
print("BASE DECISION TREE")
print("=" * 60)

base_model = DecisionTreeClassifier(random_state=42)

base_model.fit(X_train, y_train)

predictions = base_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Test Accuracy: {accuracy:.4f}")

# =====================================================
# CROSS VALIDATION
# =====================================================

print("\n" + "=" * 60)
print("5-FOLD CROSS VALIDATION")
print("=" * 60)

cv_scores = cross_val_score(
    base_model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("Individual Fold Scores:")

for i, score in enumerate(cv_scores, start=1):
    print(f"Fold {i}: {score:.4f}")

print(f"\nAverage CV Score: {cv_scores.mean():.4f}")

# =====================================================
# GRID SEARCH
# =====================================================

print("\n" + "=" * 60)
print("GRID SEARCH")
print("=" * 60)

param_grid = {

    "max_depth": [2, 4, 6, 8, 10],

    "min_samples_split": [2, 5, 10],

    "criterion": [
        "gini",
        "entropy"
    ]

}

grid_search = GridSearchCV(

    estimator=DecisionTreeClassifier(random_state=42),

    param_grid=param_grid,

    cv=5,

    scoring="accuracy",

    n_jobs=-1,

    verbose=1

)

grid_search.fit(X_train, y_train)

print("\nBest Parameters:")

print(grid_search.best_params_)

print(f"\nBest CV Score: {grid_search.best_score_:.4f}")

grid_predictions = grid_search.predict(X_test)

grid_accuracy = accuracy_score(
    y_test,
    grid_predictions
)

print(f"Test Accuracy: {grid_accuracy:.4f}")

# =====================================================
# RANDOM SEARCH
# =====================================================

print("\n" + "=" * 60)
print("RANDOM SEARCH")
print("=" * 60)

param_distributions = {

    "max_depth": randint(2, 20),

    "min_samples_split": randint(2, 20),

    "criterion": [
        "gini",
        "entropy"
    ]

}

random_search = RandomizedSearchCV(

    estimator=DecisionTreeClassifier(random_state=42),

    param_distributions=param_distributions,

    n_iter=20,

    cv=5,

    scoring="accuracy",

    random_state=42,

    n_jobs=-1,

    verbose=1

)

random_search.fit(X_train, y_train)

print("\nBest Parameters:")

print(random_search.best_params_)

print(f"\nBest CV Score: {random_search.best_score_:.4f}")

random_predictions = random_search.predict(X_test)

random_accuracy = accuracy_score(
    y_test,
    random_predictions
)

print(f"Test Accuracy: {random_accuracy:.4f}")

# =====================================================
# FINAL COMPARISON
# =====================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(f"Base Model Accuracy     : {accuracy:.4f}")
print(f"Grid Search Accuracy    : {grid_accuracy:.4f}")
print(f"Random Search Accuracy  : {random_accuracy:.4f}")