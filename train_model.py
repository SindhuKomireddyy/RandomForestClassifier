import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Loading dataset
df = pd.read_csv("data/Titanic-Dataset.csv")

# Removing unnecessary columns
df.drop(
    columns=["PassengerId", "Name", "Ticket", "Cabin"],
    inplace=True
)

# Handling missing values
age_imputer = SimpleImputer(strategy="median")

df["Age"] = age_imputer.fit_transform(
    df[["Age"]]
)

embarked_imputer = SimpleImputer(
    strategy="most_frequent"
)

df["Embarked"] = embarked_imputer.fit_transform(
    df[["Embarked"]]
).ravel()

# Feature Engineering

# Total family members
df["FamilySize"] = (
    df["SibSp"] +
    df["Parch"] + 1
)

# Passenger travelling alone or not
df["IsAlone"] = np.where(
    df["FamilySize"] == 1,
    1,
    0
)

# Age groups
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 19, 35, 60, 100],
    labels=[
        "Child",
        "Teen",
        "YoungAdult",
        "Adult",
        "Senior"
    ]
)

# Encoding categorical columns

le_sex = LabelEncoder()
df["Sex"] = le_sex.fit_transform(df["Sex"])

le_embarked = LabelEncoder()
df["Embarked"] = le_embarked.fit_transform(
    df["Embarked"]
)

le_agegroup = LabelEncoder()
df["AgeGroup"] = le_agegroup.fit_transform(
    df["AgeGroup"]
)

# Features and Target

X = df.drop("Survived", axis=1)

y = df["Survived"]

# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42,

    stratify=y

)

# Base Model

rf = RandomForestClassifier(
    random_state=42
)

# Hyperparameter Tuning

param_grid = {

    "n_estimators": [100, 200],

    "max_depth": [4, 6, 8],

    "min_samples_split": [2, 5],

    "min_samples_leaf": [1, 2],

    "max_features": ["sqrt"]

}

grid_search = GridSearchCV(

    estimator=rf,

    param_grid=param_grid,

    cv=5,

    scoring="accuracy",

    n_jobs=-1

)

grid_search.fit(
    X_train,
    y_train
)

# Best Model

best_rf = grid_search.best_estimator_

best_rf.fit(
    X_train,
    y_train
)

# Predictions

y_pred = best_rf.predict(
    X_test
)

# Evaluation

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("Accuracy Score:", accuracy)

print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)

print("\nConfusion Matrix\n")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

print("\nBest Parameters\n")

print(
    grid_search.best_params_
)

# Feature Importance

importance_df = pd.DataFrame({

    "Feature": X.columns,

    "Importance":
    best_rf.feature_importances_

})

importance_df = importance_df.sort_values(

    by="Importance",

    ascending=False

)

print("\nFeature Importance\n")

print(importance_df)

# Saving Model

pickle.dump(

    best_rf,

    open(
        "models/random_forest_classifier.pkl",
        "wb"
    )

)

print("\nModel Saved Successfully")