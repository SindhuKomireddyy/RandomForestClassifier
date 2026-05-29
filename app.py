import streamlit as st
import numpy as np
import pickle

# Loading trained model

model = pickle.load(
    open(
        "models/random_forest_classifier.pkl",
        "rb"
    )
)

st.set_page_config(
    page_title="Titanic Survival Prediction",
    layout="centered"
)

st.title("Titanic Survival Prediction")

st.write(
    "Enter passenger details below"
)

# User Inputs

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.selectbox(
    "Sex",
    ["Male", "Female"]
)

age = st.slider(
    "Age",
    1,
    80,
    25
)

sibsp = st.number_input(
    "Siblings / Spouses",
    min_value=0,
    max_value=10,
    value=0
)

parch = st.number_input(
    "Parents / Children",
    min_value=0,
    max_value=10,
    value=0
)

fare = st.number_input(
    "Fare",
    min_value=0.0,
    value=50.0
)

embarked = st.selectbox(
    "Embarked",
    ["C", "Q", "S"]
)

# Encoding Inputs

sex = 1 if sex == "Male" else 0

embarked_map = {

    "C": 0,

    "Q": 1,

    "S": 2

}

embarked = embarked_map[embarked]

# Feature Engineering

family_size = sibsp + parch + 1

is_alone = 1 if family_size == 1 else 0

# Age Group Encoding

if age <= 12:
    age_group = 0

elif age <= 19:
    age_group = 1

elif age <= 35:
    age_group = 4

elif age <= 60:
    age_group = 2

else:
    age_group = 3

# Final Input

features = np.array([[

    pclass,
    sex,
    age,
    sibsp,
    parch,
    fare,
    embarked,
    family_size,
    is_alone,
    age_group

]])

# Prediction

if st.button("Predict Survival"):

    prediction = model.predict(
        features
    )[0]

    if prediction == 1:

        st.success(
            "Passenger is likely to survive."
        )

    else:

        st.error(
            "Passenger is unlikely to survive."
        )