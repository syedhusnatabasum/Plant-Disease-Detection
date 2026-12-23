
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #f5f9f5;
}
[data-testid="stSidebar"] {
    background-color: #e7f2e8;
}
.main-title {
    font-size: 36px;
    font-weight: bold;
    color: #176b3a;
}
.subtitle {
    color: #607568;
    font-size: 16px;
}
.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dce9dd;
}
.section-title {
    color: #176b3a;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "plant_disease_resnet50_finetuned.keras"
CLASS_PATH = BASE_DIR / "model" / "class_names.json"

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_class_names():
    with open(CLASS_PATH, "r") as file:
        return json.load(file)

# --------------------------------------------------
# DISEASE INFORMATION
# --------------------------------------------------

disease_info = {
    "Pepper__bell___Bacterial_spot": {
        "symptoms": "Small dark, water-soaked spots on leaves.",
        "recommendation": "Remove badly affected leaves and seek local agricultural guidance.",
        "prevention": "Use clean seeds, avoid overhead watering and maintain good spacing."
    },
    "Pepper__bell___healthy": {
        "symptoms": "Leaves appear green and healthy.",
        "recommendation": "Continue regular plant monitoring.",
        "prevention": "Maintain proper watering, sunlight and nutrition."
    },
    "Potato___Early_blight": {
        "symptoms": "Brown spots with circular or target-like rings.",
        "recommendation": "Remove affected plant debris and seek expert advice if symptoms spread.",
        "prevention": "Rotate crops and avoid wetting leaves during watering."
    },
    "Potato___Late_blight": {
        "symptoms": "Dark irregular leaf patches that may spread quickly.",
        "recommendation": "Isolate affected plants where practical and consult an agricultural expert.",
        "prevention": "Maintain airflow and monitor plants regularly."
    },
    "Potato___healthy": {
        "symptoms": "Leaves show no obvious disease symptoms.",
        "recommendation": "Continue normal plant care.",
        "prevention": "Maintain suitable soil moisture and nutrition."
    },
    "Tomato_Bacterial_spot": {
        "symptoms": "Small dark spots on leaves, sometimes with yellow edges.",
        "recommendation": "Remove affected debris and seek agricultural guidance.",
        "prevention": "Use clean seeds and avoid overhead irrigation."
    },
    "Tomato_Early_blight": {
        "symptoms": "Brown spots with concentric rings on leaves.",
        "recommendation": "Remove severely affected leaves and monitor disease spread.",
        "prevention": "Rotate crops and maintain good air circulation."
    },
    "Tomato_Late_blight": {
        "symptoms": "Large dark, irregular patches on leaves.",
        "recommendation": "Get expert guidance promptly because this disease can spread rapidly.",
        "prevention": "Avoid prolonged leaf wetness and inspect plants regularly."
    },
    "Tomato_Leaf_Mold": {
        "symptoms": "Yellow patches on upper leaf surfaces and mold underneath.",
        "recommendation": "Improve ventilation and remove heavily affected leaves.",
        "prevention": "Reduce excess humidity and provide proper spacing."
    },
    "Tomato_Septoria_leaf_spot": {
        "symptoms": "Small circular spots with dark borders and pale centers.",
        "recommendation": "Remove affected lower leaves and plant debris.",
        "prevention": "Use crop rotation and avoid splashing water onto leaves."
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "symptoms": "Tiny pale spots, leaf discoloration and possible webbing.",
        "recommendation": "Inspect leaf undersides and seek local pest-management guidance.",
        "prevention": "Monitor plants regularly and maintain appropriate plant care."
    },
    "Tomato__Target_Spot": {
        "symptoms": "Brown circular lesions with target-like patterns.",
        "recommendation": "Remove infected debris and seek expert guidance if symptoms continue.",
        "prevention": "Maintain airflow and avoid excessive leaf moisture."
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "symptoms": "Yellowing, upward leaf curling and stunted growth.",
        "recommendation": "Inspect for whiteflies and consult an agricultural expert.",
        "prevention": "Monitor insect activity and use healthy planting material."
    },
    "Tomato__Tomato_mosaic_virus": {
        "symptoms": "Mosaic-like light and dark green leaf patterns.",
        "recommendation": "Remove suspected infected plants according to local agricultural guidance.",
        "prevention": "Sanitize tools and use healthy seeds."
    },
    "Tomato_healthy": {
        "symptoms": "Leaves appear green without obvious disease symptoms.",
        "recommendation": "Continue regular plant care.",
        "prevention": "Maintain balanced watering, sunlight and nutrition."
    }
}

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def display_name(name):
    return (
        name.replace("___", " - ")
        .replace("__", " - ")
        .replace("_", " ")
        .strip()
    )

def predict_leaf(image, model, class_names):
    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    image_array = preprocess_input(image_array)

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    confidence = float(predictions[predicted_index]) * 100

    return (
        class_names[predicted_index],
        confidence,
        predictions
    )

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🌿 PlantCare AI")
st.sidebar.caption("Smart Plant Disease Detection")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Disease Detection",
        "Disease Analytics",
        "Model Performance",
        "Disease Information",
        "Prediction History",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Powered by Deep Learning and ResNet50"
)

# --------------------------------------------------
# LOAD MODEL WHEN NEEDED
# --------------------------------------------------

def get_resources():
    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}")
        return None, None

    if not CLASS_PATH.exists():
        st.error(f"Class names file not found: {CLASS_PATH}")
        return None, None

    try:
        return load_model(), load_class_names()
    except Exception as error:
        st.error(f"Could not load the model: {error}")
        return None, None

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.markdown(
        '<p class="main-title">🌱 Plant Disease Analytics Dashboard</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Deep Learning Based Plant Disease Detection System</p>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Dataset Images", "20,638")

    with col2:
        st.metric("Disease Classes", "15")

    with col3:
        st.metric("Best Test Accuracy", "96.17%")

    with col4:
        st.metric("Final Model", "ResNet50")

    st.markdown("### 📊 Model Accuracy Comparison")

    comparison = pd.DataFrame({
        "Model": ["Baseline CNN", "ResNet50", "Fine-tuned ResNet50"],
        "Accuracy": [82.32, 93.80, 96.17]
    })

    fig = px.bar(
        comparison,
        x="Model",
        y="Accuracy",
        color="Model",
        text="Accuracy",
        title="Test Accuracy of Different Models"
    )

    fig.update_layout(yaxis_range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🌿 Dataset Distribution")

    class_counts = {
        "Pepper Bacterial Spot": 997,
        "Pepper Healthy": 1478,
        "Potato Early Blight": 1000,
        "Potato Late Blight": 1000,
        "Potato Healthy": 152,
        "Tomato Bacterial Spot": 2127,
        "Tomato Early Blight": 1000,
        "Tomato Late Blight": 1909,
        "Tomato Leaf Mold": 952,
        "Tomato Septoria Leaf Spot": 1771,
        "Tomato Spider Mites": 1676,
        "Tomato Target Spot": 1404,
        "Tomato Yellow Leaf Curl Virus": 3208,
        "Tomato Mosaic Virus": 373,
        "Tomato Healthy": 1591
    }

    distribution = pd.DataFrame({
        "Disease": list(class_counts.keys()),
        "Images": list(class_counts.values())
    })

    fig = px.pie(
        distribution,
        names="Disease",
        values="Images",
        title="Image Distribution Across 15 Classes",
        hole=0.4
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🧠 Project Overview")

    st.write("""
    This project uses a fine-tuned ResNet50 deep learning model
    to identify 15 categories of healthy and diseased leaves
    from Pepper, Potato and Tomato plants.

    The model was trained and evaluated using the PlantVillage
    dataset.
    """)

    st.caption(
        "Accuracy represents held-out PlantVillage test performance, "
        "not guaranteed real-world field accuracy."
    )

# --------------------------------------------------
# DISEASE DETECTION
# --------------------------------------------------

elif page == "Disease Detection":

    st.title("🔍 Plant Disease Detection")

    st.write(
        "Upload a clear image of a Pepper, Potato or Tomato leaf."
    )

    uploaded_file = st.file_uploader(
        "Upload Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Leaf Image",
                width=350
            )

            if st.button("🌱 Detect Disease", type="primary"):

                with st.spinner("Analyzing leaf image..."):

                    model, class_names = get_resources()

                    if model is not None:

                        disease, confidence, predictions = predict_leaf(
                            image,
                            model,
                            class_names
                        )

                        st.session_state.history.append({
                            "Date": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "Disease": display_name(disease),
                            "Confidence": round(confidence, 2)
                        })

                        st.markdown("---")
                        st.subheader("Prediction Result")

                        if confidence < 60:
                            st.warning(
                                "Low confidence prediction. "
                                "Please upload a clearer leaf image."
                            )
                        else:
                            st.success(
                                f"Predicted Category: {display_name(disease)}"
                            )

                        st.metric(
                            "Model Confidence Score",
                            f"{confidence:.2f}%"
                        )

                        info = disease_info.get(
                            disease,
                            {
                                "symptoms": "Information unavailable.",
                                "recommendation": "Consult an agricultural expert.",
                                "prevention": "Monitor plant health regularly."
                            }
                        )

                        col1, col2 = st.columns(2)

                        with col1:
                            st.markdown("### 🩺 Symptoms")
                            st.write(info["symptoms"])

                            st.markdown("### 💡 General Recommendation")
                            st.write(info["recommendation"])

                        with col2:
                            st.markdown("### 🛡️ Prevention")
                            st.write(info["prevention"])

                        st.markdown("### 📊 Prediction Scores")

                        score_df = pd.DataFrame({
                            "Disease": [
                                display_name(name)
                                for name in class_names
                            ],
                            "Score": predictions * 100
                        }).sort_values(
                            "Score",
                            ascending=False
                        )

                        fig = px.bar(
                            score_df.head(10),
                            x="Score",
                            y="Disease",
                            orientation="h",
                            title="Top 10 Model Prediction Scores"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        st.warning(
                            "Educational tool only. Model confidence is "
                            "not diagnostic certainty. Field conditions "
                            "may produce different results. Consult a "
                            "qualified agricultural expert before "
                            "taking treatment decisions."
                        )

        except Exception as error:
            st.error(f"Unable to process this image: {error}")

# --------------------------------------------------
# DISEASE ANALYTICS
# --------------------------------------------------

elif page == "Disease Analytics":

    st.title("📈 Disease Analytics")

    st.write("Explore the PlantVillage dataset distribution.")

    disease_df = pd.DataFrame({
        "Plant": [
            "Pepper", "Pepper", "Potato", "Potato", "Potato",
            "Tomato", "Tomato", "Tomato", "Tomato", "Tomato",
            "Tomato", "Tomato", "Tomato", "Tomato", "Tomato"
        ],
        "Disease": list(class_counts.keys()) if "class_counts" in globals()
        else [
            "Pepper Bacterial Spot", "Pepper Healthy",
            "Potato Early Blight", "Potato Late Blight",
            "Potato Healthy", "Tomato Bacterial Spot",
            "Tomato Early Blight", "Tomato Late Blight",
            "Tomato Leaf Mold", "Tomato Septoria Leaf Spot",
            "Tomato Spider Mites", "Tomato Target Spot",
            "Tomato Yellow Leaf Curl Virus",
            "Tomato Mosaic Virus", "Tomato Healthy"
        ],
        "Images": [
            997, 1478, 1000, 1000, 152,
            2127, 1000, 1909, 952, 1771,
            1676, 1404, 3208, 373, 1591
        ]
    })

    fig = px.bar(
        disease_df,
        x="Disease",
        y="Images",
        color="Plant",
        title="Images by Disease Category"
    )

    fig.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

    plant_distribution = disease_df.groupby(
        "Plant"
    )["Images"].sum().reset_index()

    fig = px.pie(
        plant_distribution,
        names="Plant",
        values="Images",
        title="Plant-wise Image Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        disease_df,
        use_container_width=True,
        hide_index=True
    )

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("🧠 Model Performance")

    st.write("Evaluation results from our completed experiments.")

    metrics = pd.DataFrame({
        "Model": [
            "Baseline CNN",
            "ResNet50",
            "Fine-tuned ResNet50"
        ],
        "Test Accuracy (%)": [
            82.32, 93.80, 96.17
        ]
    })

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    fig = px.line(
        metrics,
        x="Model",
        y="Test Accuracy (%)",
        markers=True,
        title="Model Performance Improvement"
    )

    fig.update_layout(yaxis_range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Final Model Details")

    st.write("""
    - Architecture: ResNet50
    - Transfer Learning: ImageNet pretrained weights
    - Fine-tuning: Last 30 layers
    - Input Image Size: 224 × 224
    - Output Classes: 15
    - Optimizer: Adam
    - Learning Rate during fine-tuning: 0.00001
    """)

    st.info(
        "The fine-tuned ResNet50 achieved 96.17% accuracy "
        "on the held-out test dataset."
    )

    st.markdown("### Classification Report")

    st.write("""
    The detailed classification report was calculated during
    model evaluation in Google Colab. We will add the complete
    precision, recall and F1-score report after importing the
    saved evaluation results.
    """)

# --------------------------------------------------
# DISEASE INFORMATION
# --------------------------------------------------

elif page == "Disease Information":

    st.title("🌿 Disease Information")

    selected = st.selectbox(
        "Select a disease or healthy category",
        list(disease_info.keys()),
        format_func=display_name
    )

    info = disease_info[selected]

    st.subheader(display_name(selected))

    st.markdown("### Symptoms")
    st.write(info["symptoms"])

    st.markdown("### General Recommendations")
    st.write(info["recommendation"])

    st.markdown("### Prevention")
    st.write(info["prevention"])

    st.caption(
        "Information is educational and does not replace "
        "professional agricultural diagnosis."
    )

# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

elif page == "Prediction History":

    st.title("📋 Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            history_df,
            x="Disease",
            y="Confidence",
            color="Disease",
            title="Prediction Confidence History"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if st.button("Clear Prediction History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info(
            "No predictions yet. Upload a leaf image in Disease Detection."
        )

# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.title("📚 About PlantCare AI")

    st.markdown("### Project Objective")

    st.write("""
    The main objective is to develop a deep learning-powered
    application that identifies plant leaf diseases from
    uploaded images.
    """)

    st.markdown("### Technologies Used")

    technologies = [
        "Python",
        "TensorFlow and Keras",
        "ResNet50",
        "Streamlit",
        "NumPy",
        "Pandas",
        "Plotly",
        "PlantVillage Dataset"
    ]

    for technology in technologies:
        st.write(f"✅ {technology}")

    st.markdown("### Project Workflow")

    st.write("""
    1. Dataset collection
    2. Image preprocessing
    3. Data augmentation
    4. Baseline CNN training
    5. ResNet50 transfer learning
    6. Model fine-tuning
    7. Model evaluation
    8. Streamlit application development
    """)

    st.markdown("### Limitations")

    st.write("""
    - Trained using PlantVillage images.
    - Real-world lighting and backgrounds may affect predictions.
    - Model predictions require expert verification.
    - The application is not a replacement for agricultural advice.
    """)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.markdown("---")
st.sidebar.caption("🌱 PlantCare AI | Deep Learning Project")
st.sidebar.caption("Developed using ResNet50")
