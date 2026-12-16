import streamlit as st
import numpy as np
import joblib
 
# ==========================================

# 1. Configure the Application

# ==========================================
 
st.set_page_config(
    page_title="Infectious Disease Classification",
    layout="centered"
)

st.title("Symptom-Based Infectious Disease Classification")

st.write(
    "Select the symptoms reported by the user "
    "to obtain a preliminary disease classification "
    "and its Risk Error Score (RES)."
)

st.warning(
    "This tool provides preliminary screening support only. "
    "It does not provide a medical diagnosis or replace "
    "professional medical assessment."
)
 
 
# ==========================================

# 2. Load the Saved Model Package

# ==========================================
 
@st.cache_resource
def load_model_package():

    return joblib.load(
        "saved_model/random_forest_res_model.joblib"
    )


try:

    model_package = load_model_package()

    model = model_package["model"]

    mlb = model_package["multilabel_binarizer"]

    le = model_package["label_encoder"]

    cost_matrix = np.asarray(
        model_package["cost_matrix"],
        dtype=float
    )

    feature_columns = list(
        model_package["feature_columns"]
    )


    disease_classes = list(
        model_package["disease_classes"]
    )

except Exception as error:

    st.error(
        "The saved model package could not be loaded. "
        "Please check the model file and its components."
    )

    st.stop()

 
# ==========================================

# 3. Validate the Saved Model Components

# ==========================================
 
number_of_classes = len(le.classes_)

if cost_matrix.shape != (
    number_of_classes,
    number_of_classes
):

    st.error(
        "The cost matrix dimensions do not match "
        "the number of disease classes."
    )

    st.stop()


if not np.all(np.isfinite(cost_matrix)):

    st.error(
        "The cost matrix contains invalid values."
    )

    st.stop()


if np.any(cost_matrix < 0):

    st.error(
        "The cost matrix contains negative values."

    )
 
    st.stop()
 
 
if np.any(cost_matrix < 0):
 
    st.error(

        "The cost matrix contains negative values."    
     )

    st.stop()


if feature_columns != list(mlb.classes_):

    st.error(
        "The feature columns do not match "
        "the saved MultiLabelBinarizer."
    )

    st.stop()


if len(disease_classes) != number_of_classes:

    st.error(
        "The disease class list does not match "
        "the LabelEncoder."
    )

    st.stop()


if not np.array_equal(
    np.asarray(model.classes_),
    np.arange(number_of_classes)
):

 
    st.error(
        "The model class order does not match "
        "the LabelEncoder class order."
    )

    st.stop()
 
 
# ==========================================

# 4. RES Threshold

# ==========================================
 
# Agreed classification threshold:

# Low  = RES below 60%

# High = RES equal to or above 60%
 
RES_THRESHOLD = 60.0
 
 
# ==========================================

# 5. Symptom Selection

# ==========================================

st.subheader("Enter Reported Symptoms")
 
selected_symptoms = st.multiselect(

    "Select the symptoms:",

    options=feature_columns,

    help=(

        "Select only the symptoms that have actually "

        "been observed or reported."

    )

)
 
st.caption(

    f"Number of selected symptoms: {len(selected_symptoms)}"

)
 
 
# ==========================================

# 6. Classification Process

# ==========================================
 
if st.button("Classify Symptoms", type="primary"):
 
    # --------------------------------------

    # 6.1 Validate User Input

    # --------------------------------------
 
    if len(selected_symptoms) == 0:
 
        st.error(                                                                                                                                                                                  "Please select at least one symptom "

            "before classification."

        )
 
        st.stop()
 
 
    if len(selected_symptoms) < 4:
 
        st.warning(

            "Limited symptom information. "

            "At least four symptoms are required "

            "for classification within the validated "

            "input range."

        )
 
        st.stop()
 
 
    if len(selected_symptoms) > 12:
 
        st.warning(

            "The maximum supported number of symptoms is 12."

        )
 
        st.stop()
 
 
    # ======================================                                                                                       # 7. Transform the Selected Symptoms

    # ======================================
 
    input_data = mlb.transform(

        [selected_symptoms]

    ).astype(int)
 
 
    if input_data.shape[1] != len(feature_columns):
 
        st.error(

            "The transformed input does not match "

            "the model's expected feature dimensions."

        )
 
        st.stop()
 
 
    # ======================================

    # 8. Obtain Classification Probabilities

    # ======================================
 
    probabilities = model.predict_proba(

        input_data

    )[0]
 
 
    predicted_class = int(

        model.predict(input_data)[0]                                                                                                                                       )
 
 
    # Align probabilities with LabelEncoder class order
 
    aligned_probabilities = np.zeros(

        number_of_classes,

        dtype=float

    )
 
    for index, class_id in enumerate(model.classes_):
 
        aligned_probabilities[int(class_id)] = (

            probabilities[index]

        )
 
    probabilities = aligned_probabilities
 
 
    predicted_disease = le.inverse_transform(

        [predicted_class]

    )[0]
 
 
    # ======================================

    # 9. Calculate Normalized Predictive Entropy

    # ======================================                                                                                       positive_probabilities = probabilities[

    positive_probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -np.sum(
        positive_probabilities *
        np.log(positive_probabilities)
    )

    normalized_entropy = (
        entropy / np.log(number_of_classes)
    )
 
 
    # ======================================

    # 10. Calculate Expected Misclassification Cost

    # ======================================
 
    # Cost matrix convention:
    # Rows    = Actual classes
    # Columns = Classified (predicted) classes

    expected_cost = np.sum(
       probabilities *
       cost_matrix[:, predicted_class]
   )


    max_cost = np.max(cost_matrix)

    if max_cost > 0:

       normalized_cost = (
           expected_cost / max_cost
       )

    else:

       normalized_cost = 0.0
 
 
    # ======================================

    # 11. Calculate Risk Error Score (RES)

    # ======================================
 
    res = (

        normalized_entropy + normalized_cost

    ) / 2
 
 
    res = float(

        np.clip(res, 0, 1)

    )
 
 
    # Convert RES to percentage

    res_percentage = res * 100
 
 
    # Apply the agreed 60% threshold
 
    if res_percentage >= RES_THRESHOLD:
 
        res_category = "High"
 
    else:
 
        res_category = "Low"
 
 
    # ======================================

    # 12. Display Classification Results

    # ======================================

    st.subheader("Classification Results")
 
 
    st.success(

        f"Model Classification Result: {predicted_disease}"

    )
 
 
    st.metric(

        label="Risk Error Score (RES)",

        value=f"{res_percentage:.2f}%"

    )
 
 
    st.caption(

        "RES is a relative uncertainty and "

        "misclassification-cost indicator. "

        "It is not the probability that the classification is wrong."

    )
 
 
    # --------------------------------------

    # 12.1 Display RES Category

    # --------------------------------------
 
    if res_category == "High":
 
        st.warning(

            f"RES Category: High "                                                                                                                                                     f"(RES ≥ {RES_THRESHOLD:.0f}%)"

        )
 
        st.write(

            "The RES value is equal to or above 60%. "

            "Further assessment is recommended."

        )
 
    else:
 
        st.success(

            f"RES Category: Low "

            f"(RES < {RES_THRESHOLD:.0f}%)"

        )
 
        st.write(

            "The RES value is below 60%. "

            "A Low category does not guarantee "

            "that the classification is correct."

        )
 
 
    # ======================================

    # 13. Display Detailed RES Components

    # ======================================
 
    with st.expander("View Detailed RES Components"):
 
        st.write(                                                                                                                                                                                 f"Number of Selected Symptoms: "

              f"{len(selected_symptoms)}"

        )
 
        st.write(

            f"Normalized Predictive Entropy: "

            f"{normalized_entropy:.6f}"

        )
 
        st.write(

            f"Expected Misclassification Cost: "

            f"{expected_cost:.6f}"

        )
 
        st.write(

            f"Normalized Misclassification Cost: "

            f"{normalized_cost:.6f}"

        )
 
        st.write(

            f"RES Score: {res:.6f}"

        )

        st.write(

            f"RES Percentage: {res_percentage:.2f}%"

        )
 
        st.write(

            f"RES Threshold: {RES_THRESHOLD:.2f}%"

        )
 
        st.write(

            f"RES Category: {res_category}"

        )


 