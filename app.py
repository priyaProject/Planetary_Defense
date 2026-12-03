
import joblib
import pandas as pd
import numpy as np
import streamlit as st

from pathlib import Path


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="☄️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM ANGLE ENCODER
# IMPORTANT: Keep this before loading saved models
# =========================================================

def encode_angles(X):

    X = np.asarray(X)

    radians = np.deg2rad(X)

    return np.column_stack([
        np.sin(radians),
        np.cos(radians)
    ])


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"

REGRESSION_MODEL_PATH = MODEL_DIR / "asteroid_diameter_regressor.pkl"

CLASSIFICATION_MODEL_PATH = MODEL_DIR / "asteroid_pha_classifier.pkl"


# =========================================================
# CUSTOM STREAMLIT STYLE
# No HTML required
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stSidebar"] p {
    color: #d1d5db;
}

h1, h2, h3 {
    color: #60a5fa;
}

div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: bold;
    width: 100%;
    padding: 10px;
}

div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD TRAINED MODELS
# =========================================================

@st.cache_resource
def load_models():

    if not REGRESSION_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Regression model not found: {REGRESSION_MODEL_PATH}"
        )

    if not CLASSIFICATION_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Classification model not found: {CLASSIFICATION_MODEL_PATH}"
        )

    regression_model = joblib.load(
        REGRESSION_MODEL_PATH
    )

    classification_artifact = joblib.load(
        CLASSIFICATION_MODEL_PATH
    )

    classification_model = classification_artifact["model"]

    threshold = classification_artifact["threshold"]

    return (
        regression_model,
        classification_model,
        threshold
    )


# =========================================================
# LOAD MODELS SAFELY
# =========================================================

try:

    regression_model, classification_model, threshold = load_models()

    models_loaded = True

except Exception as error:

    models_loaded = False

    st.error(f"Model loading error: {error}")

    st.info(
        "Please check both model files inside the models folder."
    )


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def validate_inputs(values):

    for name, value in values.items():

        if not np.isfinite(value):

            st.error(f"{name} must be a valid number.")

            return False

    return True


def show_input_summary(values):

    st.markdown("### Input Parameter Summary")

    summary = pd.DataFrame(
        list(values.items()),
        columns=["Parameter", "Input Value"]
    )

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )


def show_model_card(title, model_name):

    with st.container(border=True):

        st.caption(title)

        st.subheader(model_name)


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("☄️ PLANETARY DEFENSE")

st.sidebar.caption("Asteroid Analytics System")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "PHA Classification",
        "Diameter Prediction"
    ]
)

st.sidebar.divider()



if models_loaded:

    st.sidebar.success("Models Loaded Successfully")

else:

    st.sidebar.error("Model Loading Failed")


# =========================================================
# DASHBOARD PAGE
# =========================================================

if page == "Dashboard":

    st.title("☄️ Planetary Defense Analytics")

    st.caption(
        "Machine Learning System for Asteroid Classification "
        "and Diameter Prediction"
    )

    st.divider()

    st.header("Project Overview")

    st.write("""
    This application uses trained Machine Learning models to:

    - Predict whether an asteroid is potentially hazardous.
    - Estimate asteroid diameter.
    - Display predictions using orbital and physical characteristics.

    The models were trained using the NASA asteroid dataset.
    """)

    st.divider()

    st.header("Trained Machine Learning Models")

    col1, col2 = st.columns(2)

    with col1:

        show_model_card(
            "Classification Model",
            "Logistic Regression"
        )

    with col2:

        show_model_card(
            "Regression Model",
            "Random Forest"
        )

    st.divider()

    st.header("Available Predictions")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.subheader("☄️ PHA Classification")

            st.write("""
            Predict whether an asteroid is potentially hazardous
            using its orbital parameters.
            """)

    with col2:

        with st.container(border=True):

            st.subheader("🌍 Diameter Prediction")

            st.write("""
            Estimate asteroid diameter using physical
            and orbital parameters.
            """)

    st.divider()

    st.header("Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Dataset Records",
            "958,524"
        )

    with col2:

        st.metric(
            "Dataset Columns",
            "45"
        )

    with col3:

        st.metric(
            "Dataset Source",
            "NASA"
        )

    st.divider()

    st.info("""
    These are machine learning predictions, not official
    NASA hazard assessments or orbital-impact predictions.
    """)


# =========================================================
# PHA CLASSIFICATION PAGE
# =========================================================

elif page == "PHA Classification":

    st.title("☄️ PHA Classification")

    st.caption(
        "Predict whether an asteroid is potentially hazardous"
    )

    st.divider()

    st.write("""
    Enter the asteroid's orbital parameters below.
    The classification model will estimate its PHA probability.
    """)

    st.header("Orbital Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:

        e = st.number_input(
            "Eccentricity (e)",
            min_value=0.0,
            max_value=10.0,
            value=0.2,
            step=0.01
        )

        a = st.number_input(
            "Semi-major Axis (a) - AU",
            min_value=0.001,
            max_value=1000.0,
            value=2.5,
            step=0.1
        )

    with col2:

        i = st.number_input(
            "Inclination (i) - Degrees",
            min_value=0.0,
            max_value=180.0,
            value=10.0,
            step=0.1
        )

        om = st.number_input(
            "Longitude of Ascending Node (om)",
            min_value=0.0,
            max_value=360.0,
            value=80.0,
            step=1.0
        )

    with col3:

        w = st.number_input(
            "Argument of Perihelion (w)",
            min_value=0.0,
            max_value=360.0,
            value=150.0,
            step=1.0
        )

        ma = st.number_input(
            "Mean Anomaly (ma)",
            min_value=0.0,
            max_value=360.0,
            value=120.0,
            step=1.0
        )

    st.divider()

    if st.button("Predict PHA", key="pha_predict"):

        if models_loaded:

            values = {
                "Eccentricity": e,
                "Semi-major Axis": a,
                "Inclination": i,
                "Longitude of Ascending Node": om,
                "Argument of Perihelion": w,
                "Mean Anomaly": ma
            }

            if validate_inputs(values):

                input_data = pd.DataFrame(
                    [[e, a, i, om, w, ma]],
                    columns=[
                        "e",
                        "a",
                        "i",
                        "om",
                        "w",
                        "ma"
                    ]
                )

                probability = classification_model.predict_proba(
                    input_data
                )[0][1]

                prediction = probability >= threshold

                st.divider()

                st.header("Prediction Result")

                col1, col2 = st.columns(2)

                with col1:

                    with st.container(border=True):

                        st.caption("PHA Probability")

                        st.metric(
                            "Estimated Probability",
                            f"{probability * 100:.2f}%"
                        )

                with col2:

                    with st.container(border=True):

                        st.caption("Classification Result")

                        if prediction:

                            st.error(
                                "Potentially Hazardous Asteroid (PHA)"
                            )

                        else:

                            st.success(
                                "Non-Potentially Hazardous Asteroid"
                            )

                st.progress(float(probability))

                st.caption(
                    f"Classification threshold: {threshold:.6f}"
                )

                st.divider()

                show_input_summary(values)

                st.info("""
                This is an ML model prediction, not an official
                NASA hazard classification or collision probability.
                """)


# =========================================================
# DIAMETER PREDICTION PAGE
# =========================================================

elif page == "Diameter Prediction":

    st.title("🌍 Asteroid Diameter Prediction")

    st.caption(
        "Estimate asteroid diameter using Machine Learning"
    )

    st.divider()

    st.write("""
    Enter the asteroid's physical and orbital parameters.
    The Random Forest model will estimate its diameter.
    """)

    st.header("Physical Parameters")

    col1, col2 = st.columns(2)

    with col1:

        H = st.number_input(
            "Absolute Magnitude (H)",
            min_value=-10.0,
            max_value=40.0,
            value=18.0,
            step=0.1
        )

    with col2:

        albedo = st.number_input(
            "Albedo",
            min_value=0.0,
            max_value=1.0,
            value=0.15,
            step=0.01
        )

    st.divider()

    st.header("Orbital Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:

        e = st.number_input(
            "Eccentricity (e)",
            min_value=0.0,
            max_value=10.0,
            value=0.2,
            step=0.01,
            key="reg_e"
        )

        a = st.number_input(
            "Semi-major Axis (a) - AU",
            min_value=0.001,
            max_value=1000.0,
            value=2.5,
            step=0.1,
            key="reg_a"
        )

    with col2:

        i = st.number_input(
            "Inclination (i) - Degrees",
            min_value=0.0,
            max_value=180.0,
            value=10.0,
            step=0.1,
            key="reg_i"
        )

        om = st.number_input(
            "Longitude of Ascending Node (om)",
            min_value=0.0,
            max_value=360.0,
            value=80.0,
            step=1.0,
            key="reg_om"
        )

    with col3:

        w = st.number_input(
            "Argument of Perihelion (w)",
            min_value=0.0,
            max_value=360.0,
            value=150.0,
            step=1.0,
            key="reg_w"
        )

        ma = st.number_input(
            "Mean Anomaly (ma)",
            min_value=0.0,
            max_value=360.0,
            value=120.0,
            step=1.0,
            key="reg_ma"
        )

    st.divider()

    if st.button("Predict Diameter", key="diameter_predict"):

        if models_loaded:

            values = {
                "Absolute Magnitude": H,
                "Albedo": albedo,
                "Eccentricity": e,
                "Semi-major Axis": a,
                "Inclination": i,
                "Longitude of Ascending Node": om,
                "Argument of Perihelion": w,
                "Mean Anomaly": ma
            }

            if validate_inputs(values):

                if albedo <= 0:

                    st.error("Albedo must be greater than zero.")

                else:

                    input_data = pd.DataFrame(
                        [[H, albedo, e, a, i, om, w, ma]],
                        columns=[
                            "H",
                            "albedo",
                            "e",
                            "a",
                            "i",
                            "om",
                            "w",
                            "ma"
                        ]
                    )

                    diameter = float(
                        regression_model.predict(input_data)[0]
                    )

                    diameter = max(0.0, diameter)

                    st.divider()

                    st.header("Prediction Result")

                    with st.container(border=True):

                        st.caption("Estimated Asteroid Diameter")

                        st.metric(
                            "Diameter",
                            f"{diameter:.4f} km"
                        )

                        st.write(
                            f"Approximately {diameter * 1000:.2f} meters"
                        )

                    st.divider()

                    st.subheader("Asteroid Size Category")

                    if diameter < 0.14:

                        st.success("Small Asteroid")

                    elif diameter < 1:

                        st.warning("Medium Asteroid")

                    else:

                        st.error("Large Asteroid")

                    st.divider()

                    show_input_summary(values)

                    st.info("""
                    Diameter category is a simple size grouping,
                    not an official hazard classification.
                    """)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Planetary Defense Analytics | Machine Learning Project | "
    "NASA Asteroid Dataset"
)
