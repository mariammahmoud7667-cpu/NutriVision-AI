"""
NutriVision AI
Food Recognition and Nutrition Estimation
"""

import streamlit as st
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageOps
from html import escape
import pandas as pd
import plotly.express as px
import hashlib
import sys
import time

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"
ASSETS_DIR = PROJECT_DIR / "assets"
IMAGES_DIR = ASSETS_DIR / "images"
FIGURES_DIR = PROJECT_DIR / "results" / "figures"

sys.path.insert(0, str(SRC_DIR))

st.set_page_config(
    page_title="NutriVision AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

from predict import load_models, CLASS_NAMES
from nutrition_pipeline import (
    analyze_food,
    calculate_nutrition
)

# ==========================================
# LOAD CUSTOM CSS
# ==========================================

css_path = ASSETS_DIR / "style.css"

with open(css_path, encoding="utf-8") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

# ==========================================
# CACHE AI MODELS
# ==========================================

@st.cache_resource
def get_ai_models():
    return load_models()


@st.cache_data
def load_food_image(path, size=(600, 400)):

    with Image.open(path) as img:
        return ImageOps.fit(
            ImageOps.exif_transpose(img).convert("RGB"),
            size
        )


def display_food_image(food_class):

    path = IMAGES_DIR / f"{food_class}.jpg"

    if path.exists():
        st.image(
            load_food_image(str(path)),
            use_container_width=True
        )


def display_name(food_class):
    return food_class.replace("_", " ").title()


def display_figure(filename):

    path = FIGURES_DIR / filename

    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.info("Figure not available.")


def start_analysis():
    st.session_state["navigation"] = "Analyze Food"


def reset_confirmation():
    st.session_state.pop("confirmed_selection", None)


def style_chart(fig, height=320):

    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#183D2B"),
        margin=dict(l=20, r=20, t=20, b=20)
    )

    return fig


# ==========================================
# SESSION STATE
# ==========================================

if "meal_history" not in st.session_state:
    st.session_state["meal_history"] = []

if "navigation" not in st.session_state:
    st.session_state["navigation"] = "Home"


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        """
        <div style="display:flex;align-items:center;
                    gap:10px;margin-bottom:25px;">
            <div style="background:#236B48;
                        color:white;
                        border-radius:12px;
                        width:44px;height:44px;
                        display:flex;
                        align-items:center;
                        justify-content:center;
                        font-size:26px;font-weight:bold;">
                N
            </div>
            <div>
                <div style="font-size:20px;
                            font-weight:800;">
                    NutriVision
                </div>
                <div style="font-size:12px;
                            color:#65786B;">
                    Food & Nutrition AI
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Analyze Food",
            "History",
            "Food Classes",
            "Model Performance",
            "About"
        ],
        key="navigation",
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("SYSTEM PERFORMANCE")

    st.metric("Test Accuracy", "91.53%")
    st.metric("Food Categories", "10")
    st.metric("Ensemble Models", "3")

    st.divider()

    st.caption(
        "NutriVision AI\n\n"
        "Academic AI Project"
    )


# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    hero_left, hero_right = st.columns(
        [1, 1.1], gap="large"
    )

    with hero_left:

        st.html(
            """
            <div style="padding:20px 0;">

                <h1 style="font-size:48px !important;
                           line-height:1.15;">
                    Know your food.
                    <span style="color:#39865F;">
                        Understand your plate.
                    </span>
                </h1>

                <p style="color:#65786B;
                          font-size:17px;
                          line-height:1.7;">
                    Identify your meals with artificial
                    intelligence and explore estimated
                    calories, protein, carbohydrates
                    and fat.
                </p>

            </div>
            """
        )

        st.button(
            "Start Food Analysis",
            type="primary",
            on_click=start_analysis,
            use_container_width=True
        )

    with hero_right:

        hero_path = IMAGES_DIR / "hero.jpg"

        if hero_path.exists():

            st.image(
                load_food_image(
                    str(hero_path),
                    (1000, 620)
                ),
                use_container_width=True
            )

    st.subheader("System Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test Accuracy", "91.53%")
    c2.metric("Food Categories", "10")
    c3.metric("AI Models", "3")
    c4.metric("Dataset Images", "7,628")

    st.subheader("How It Works")

    steps = [
        (
            "Upload",
            "Upload a clear image of your meal."
        ),
        (
            "Recognize",
            "AI identifies the food category."
        ),
        (
            "Confirm",
            "Verify the food and enter its weight."
        ),
        (
            "Explore",
            "View estimated nutritional values."
        )
    ]

    for column, (title, description) in zip(
        st.columns(4), steps
    ):

        with column:

            with st.container(border=True):

                st.markdown(f"**{title}**")
                st.caption(description)

    st.subheader("Supported Food Categories")

    for start in range(0, len(CLASS_NAMES), 5):

        columns = st.columns(5)

        for column, food_class in zip(
            columns,
            CLASS_NAMES[start:start + 5]
        ):

            with column:

                with st.container(border=True):

                    display_food_image(food_class)

                    st.markdown(
                        f"**{display_name(food_class)}**"
                    )

    st.caption(
        "NutriVision AI recognizes 10 supported "
        "food categories. Nutrition values are estimates."
    )


# ==========================================
# ANALYZE FOOD PAGE
# ==========================================

elif page == "Analyze Food":

    st.header("Analyze Your Meal")

    st.caption(
        "Upload an image, verify the food category "
        "and enter the portion weight."
    )

    left_col, right_col = st.columns(
        [1, 1], gap="large"
    )

    image = None
    image_id = None

    # IMAGE UPLOAD

    with left_col:

        with st.container(border=True):

            st.subheader("Food Image")

            uploaded_file = st.file_uploader(
                "Upload your meal",
                type=["jpg", "jpeg", "png"],
                key="food_upload"
            )

            if uploaded_file is not None:

                image_id = hashlib.sha256(
                    uploaded_file.getvalue()
                ).hexdigest()

                try:

                    image = ImageOps.exif_transpose(
                        Image.open(uploaded_file)
                    ).convert("RGB")

                    preview = image.copy()
                    preview.thumbnail((650, 400))

                    st.image(
                        preview,
                        use_container_width=True
                    )

                except (OSError, ValueError):

                    image = None
                    st.error("Unable to open image.")

            # RESET OLD ANALYSIS FOR A NEW IMAGE

            if (
                st.session_state.get("current_image")
                != image_id
            ):

                st.session_state["current_image"] = image_id

                for key in [
                    "food_analysis",
                    "analyzed_image_id",
                    "confirmed_food",
                    "confirmed_selection"
                ]:

                    st.session_state.pop(key, None)

            if st.button(
                "Analyze Food",
                type="primary",
                use_container_width=True,
                disabled=image is None
            ):

                reset_confirmation()

                try:

                    with st.spinner(
                        "AI models are analyzing your food..."
                    ):


                        start_loading = time.perf_counter()

                        models = get_ai_models()

                        loading_time = time.perf_counter() - start_loading

                        start_prediction = time.perf_counter()

                        analysis = analyze_food(image, models)

                        prediction_time = time.perf_counter() - start_prediction

                        print(f"Model Loading Time: {loading_time:.2f} seconds")
                        print(f"Prediction Time: {prediction_time:.2f} seconds")
                        print(f"Total Time: {loading_time + prediction_time:.2f} seconds")

                        

                    st.session_state["food_analysis"] = analysis

                    st.session_state["analyzed_image_id"] = image_id

                    st.session_state["confirmed_food"] = (
                        analysis["predicted_class"]
                    )

                except Exception as error:

                    st.error(f"Analysis failed: {error}")

            st.caption(
                "The first analysis may take longer "
                "while AI models are loading."
            )

    # CHECK ANALYSIS STATUS

    analysis_ready = (
        image is not None
        and "food_analysis" in st.session_state
        and st.session_state.get("analyzed_image_id")
        == image_id
    )

    # AI RECOGNITION

    with right_col:

        with st.container(border=True):

            st.subheader("AI Recognition")

            if analysis_ready:

                analysis = st.session_state["food_analysis"]

                predicted_name = display_name(
                    analysis["predicted_class"]
                )

                st.html(
                    f"""
                    <div style="
                        background:#E5EFE4;
                        padding:20px;
                        border-radius:14px;
                        margin-bottom:10px;">

                        <div style="color:#65786B;">
                            Predicted Food
                        </div>

                        <div style="
                            font-size:28px;
                            font-weight:750;
                            color:#236B48;">
                            {escape(predicted_name)}
                        </div>

                        <div style="color:#236B48;">
                            Confidence:
                            {analysis['confidence']:.2%}
                        </div>

                    </div>
                    """
                )

                st.markdown("**Top Predictions**")

                for item in analysis["top_predictions"]:

                    st.write(
                        f"{item['food_name']} — "
                        f"{item['confidence']:.2%}"
                    )

                    st.progress(
                        float(item["confidence"])
                    )

                if analysis["confidence"] < 0.60:

                    st.warning(
                        "Low confidence. Please verify "
                        "the predicted food category."
                    )

                st.caption(
                    "Predictions are limited to the "
                    "10 supported food categories."
                )

                st.divider()

                st.subheader("Confirm Your Meal")

                if "confirmed_food" not in st.session_state:

                    st.session_state["confirmed_food"] = (
                        analysis["predicted_class"]
                    )

                confirmed_class = st.selectbox(
                    "Food Category",
                    options=CLASS_NAMES,
                    format_func=display_name,
                    key="confirmed_food",
                    on_change=reset_confirmation
                )

                if st.button(
                    "Confirm Food Category",
                    use_container_width=True
                ):

                    st.session_state[
                        "confirmed_selection"
                    ] = (image_id, confirmed_class)

                is_confirmed = (
                    st.session_state.get(
                        "confirmed_selection"
                    )
                    == (image_id, confirmed_class)
                )

                if is_confirmed:

                    st.success(
                        f"Confirmed: "
                        f"{display_name(confirmed_class)}"
                    )

                weight = st.slider(
                    "Portion Weight (grams)",
                    min_value=10,
                    max_value=1000,
                    value=150,
                    step=5
                )

            else:

                st.info(
                    "Upload a food image and click "
                    "Analyze Food to view your results."
                )

    # ======================================
    # NUTRITION RESULTS
    # ======================================

    if analysis_ready:

        st.subheader("Estimated Nutrition")

        nutrition = calculate_nutrition(
            confirmed_class,
            weight
        )

        calories = nutrition["calories_kcal"]
        protein = nutrition["protein_g"]
        carbs = nutrition["carbohydrates_g"]
        fat = nutrition["fat_g"]
        food_name = nutrition["food_name"]

        # CALORIES CARD

        c1, c2 = st.columns([1, 1.5])

        with c1:

            st.html(
                f"""
                <div style="
                    background:#236B48;
                    padding:20px;
                    border-radius:16px;
                    color:white;">

                    <div style="font-size:14px;">
                        Estimated Energy
                    </div>

                    <div style="
                        font-size:38px;
                        font-weight:800;">
                        {calories:.1f}
                        <span style="font-size:20px;">
                            kcal
                        </span>
                    </div>

                    <div>
                        {escape(food_name)} · {weight} g
                    </div>

                </div>
                """
            )

        with c2:

            m1, m2, m3 = st.columns(3)

            m1.metric("Protein", f"{protein:.1f} g")
            m2.metric("Carbs", f"{carbs:.1f} g")
            m3.metric("Fat", f"{fat:.1f} g")

        chart_col, details_col = st.columns(
            [1, 1], gap="large"
        )

        # MACRONUTRIENT CHART

        with chart_col:

            st.markdown("**Macronutrient Breakdown**")

            macro_df = pd.DataFrame({
                "Nutrient": [
                    "Protein",
                    "Carbohydrates",
                    "Fat"
                ],
                "Energy": [
                    protein * 4,
                    carbs * 4,
                    fat * 9
                ]
            })

            fig = px.pie(
                macro_df,
                names="Nutrient",
                values="Energy",
                hole=0.72,
                color_discrete_sequence=[
                    "#39865F",
                    "#C99535",
                    "#688BB7"
                ]
            )

            fig.update_traces(
                textinfo="percent"
            )

            fig.update_layout(
                legend=dict(
                    orientation="h",
                    x=0.5,
                    xanchor="center",
                    y=-0.1
                ),
                annotations=[
                    dict(
                        text="Macro<br>Energy",
                        x=0.5,
                        y=0.5,
                        showarrow=False,
                        font=dict(
                            size=15,
                            color="#236B48"
                        )
                    )
                ]
            )

            st.plotly_chart(
                style_chart(fig, 300),
                use_container_width=True,
                config={"displayModeBar": False}
            )

        # MEAL DETAILS

        with details_col:

            st.subheader("Meal Summary")

            st.write(f"**Food:** {food_name}")
            st.write(f"**Portion:** {weight} grams")

            st.write(
                "**Reference Food:** "
                + nutrition["reference_food"]
            )

            source_url = str(
                nutrition.get("source_url", "")
            )

            if source_url.startswith(
                ("https://", "http://")
            ):

                st.markdown(
                    f"[Nutrition Reference]({source_url})"
                )

            st.caption(
                "Nutrition values are estimates and "
                "depend on ingredients, preparation "
                "and user-provided weight."
            )

            if not is_confirmed:

                st.info(
                    "Confirm the food category "
                    "before saving."
                )

            # SAVE TO HISTORY

            if st.button(
                "Save to Meal History",
                type="primary",
                use_container_width=True,
                disabled=not is_confirmed
            ):

                meal_record = {
                    "Date": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "Food": food_name,
                    "Weight (g)": weight,
                    "Calories (kcal)": round(calories, 2),
                    "Protein (g)": round(protein, 2),
                    "Carbs (g)": round(carbs, 2),
                    "Fat (g)": round(fat, 2)
                }

                st.session_state[
                    "meal_history"
                ].append(meal_record)

                st.success("Meal saved successfully!")


# ==========================================
# HISTORY PAGE
# ==========================================

elif page == "History":

    st.header("Meal History")

    st.caption(
        "Review and export your saved meal analyses."
    )

    history = st.session_state["meal_history"]

    if not history:

        st.info("No meals have been saved yet.")

        st.button(
            "Analyze a Meal",
            type="primary",
            on_click=start_analysis
        )

    else:

        history_df = pd.DataFrame(history)

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric(
            "Saved Meals",
            len(history_df)
        )

        c2.metric(
            "Total Calories",
            f"{history_df['Calories (kcal)'].sum():,.1f}"
        )

        c3.metric(
            "Protein",
            f"{history_df['Protein (g)'].sum():.1f} g"
        )

        c4.metric(
            "Carbs",
            f"{history_df['Carbs (g)'].sum():.1f} g"
        )

        c5.metric(
            "Fat",
            f"{history_df['Fat (g)'].sum():.1f} g"
        )

        st.subheader("Saved Meals")

        st.dataframe(
            history_df.iloc[::-1],
            hide_index=True,
            use_container_width=True
        )

        st.subheader("Energy by Saved Meal")

        chart_df = history_df.copy()

        chart_df["Meal"] = [
            f"{i + 1}. {name}"
            for i, name in enumerate(chart_df["Food"])
        ]

        fig = px.bar(
            chart_df,
            x="Meal",
            y="Calories (kcal)",
            color_discrete_sequence=["#236B48"]
        )

        fig.update_yaxes(rangemode="tozero")

        st.plotly_chart(
            style_chart(fig, 300),
            use_container_width=True
        )

        a, b = st.columns(2)

        with a:

            st.download_button(
                "Export History as CSV",
                data=history_df.to_csv(index=False),
                file_name="nutrivision_meal_history.csv",
                mime="text/csv",
                use_container_width=True
            )

        with b:

            with st.popover(
                "Clear History",
                use_container_width=True
            ):

                st.write("Delete all saved meals?")

                if st.button("Confirm Deletion"):

                    st.session_state["meal_history"] = []

                    st.rerun()

        st.caption(
            "History is stored during the current "
            "session. Export it to keep a copy."
        )


# ==========================================
# FOOD LIBRARY
# ==========================================

elif page == "Food Classes":

    st.header("Food Library")

    st.caption(
        "Explore the 10 supported food categories "
        "and their reference nutritional values per 100 g."
    )

    nutrition_path = (
        PROJECT_DIR / "data" / "nutrition"
        / "food_nutrition.csv"
    )

    food_df = pd.read_csv(nutrition_path)

    search = st.text_input(
        "Search Food",
        placeholder="Search for pizza, sushi, steak..."
    )

    filtered_df = food_df[
        food_df["display_name"].str.contains(
            search,
            case=False,
            regex=False,
            na=False
        )
    ]

    foods = filtered_df.to_dict("records")

    if not foods:

        st.info("No matching food categories found.")

    for start in range(0, len(foods), 3):

        columns = st.columns(3)

        for column, food in zip(
            columns,
            foods[start:start + 3]
        ):

            with column:

                with st.container(border=True):

                    display_food_image(
                        food["food_class"]
                    )

                    st.subheader(
                        food["display_name"]
                    )

                    st.html(
                        f"""
                        <div style="
                            color:#236B48;
                            font-size:25px;
                            font-weight:750;">

                            {food['calories_per_100g']:.0f}
                            kcal

                            <span style="
                                color:#65786B;
                                font-size:12px;">
                                / 100 g
                            </span>

                        </div>
                        """
                    )

                    p, c, f = st.columns(3)

                    p.caption("Protein")
                    p.markdown(
                        f"**{food['protein_per_100g']:.1f} g**"
                    )

                    c.caption("Carbs")
                    c.markdown(
                        f"**{food['carbs_per_100g']:.1f} g**"
                    )

                    f.caption("Fat")
                    f.markdown(
                        f"**{food['fat_per_100g']:.1f} g**"
                    )

                    st.caption(
                        f"Reference: {food['reference_food']}"
                    )

    st.caption(
        "Actual nutritional values may vary "
        "depending on preparation and ingredients."
    )


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("Model Performance")

    st.caption(
        "Final evaluation using 1,145 held-out test images."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test Accuracy", "91.53%")
    c2.metric("Macro F1", "90.76%")
    c3.metric("Macro ROC AUC", "0.9936")
    c4.metric("Correct Predictions", "1,048")

    st.subheader("Model Accuracy Comparison")

    performance_df = pd.DataFrame({
        "Model": [
            "Baseline CNN",
            "ResNet50",
            "EfficientNetB0",
            "EfficientNetB3",
            "Weighted Ensemble"
        ],
        "Test Accuracy (%)": [
            53.54,
            86.11,
            88.73,
            91.09,
            91.53
        ]
    })

    fig = px.bar(
        performance_df,
        x="Test Accuracy (%)",
        y="Model",
        orientation="h",
        text="Test Accuracy (%)",
        color="Model",
        color_discrete_sequence=[
            "#B9CDBB",
            "#99B5A0",
            "#78A187",
            "#4B8761",
            "#236B48"
        ]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_xaxes(range=[0, 105])

    fig.update_layout(
        showlegend=False,
        yaxis_title=None
    )

    st.plotly_chart(
        style_chart(fig, 330),
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.dataframe(
        performance_df,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Weighted Ensemble Architecture")

    st.caption(
        "Three pretrained models combined using "
        "Weighted Soft Voting."
    )

    m1, m2, m3 = st.columns(3)

    m1.metric("EfficientNetB0", "30%")
    m2.metric("EfficientNetB3", "40%")
    m3.metric("ResNet50", "30%")

    st.subheader("Detailed Evaluation")

    tabs = st.tabs([
        "Confusion Matrix",
        "Training Curves",
        "ROC-AUC",
        "Efficiency"
    ])

    with tabs[0]:

        display_figure(
            "final_ensemble_confusion_matrix.png"
        )

    with tabs[1]:

        curves = {
            "Baseline CNN":
                "cnn_training_curves.png",

            "EfficientNetB0":
                "efficientnet_combined_curves.png",

            "EfficientNetB3":
                "efficientnetb3_combined_curves.png",

            "ResNet50":
                "resnet50_combined_curves.png"
        }

        selected_model = st.selectbox(
            "Select Model",
            list(curves.keys())
        )

        display_figure(
            curves[selected_model]
        )

    with tabs[2]:

        display_figure(
            "roc_auc_analysis.png"
        )

    with tabs[3]:

        display_figure(
            "accuracy_efficiency_tradeoff.png"
        )

    st.caption(
        "Ensemble weights were selected using "
        "validation data. Inference speed may vary "
        "depending on hardware."
    )


# ==========================================
# ABOUT PAGE
# ==========================================

elif page == "About":

    st.header("About NutriVision AI")

    st.write(
        "NutriVision AI is a food recognition and "
        "nutrition estimation system powered by "
        "deep learning and ensemble learning."
    )

    st.subheader("Project Objectives")

    st.markdown("""
    - Automatically recognize supported food categories.
    - Compare different deep learning architectures.
    - Improve classification through ensemble learning.
    - Estimate calories and macronutrients.
    - Provide an interactive nutrition analysis application.
    """)

    st.subheader("Dataset Information")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Images", "7,628")
    c2.metric("Training", "5,339")
    c3.metric("Validation", "1,144")
    c4.metric("Testing", "1,145")

    st.caption(
        "Food-101 subset containing 10 food "
        "categories with stratified splitting "
        "and duplicate removal."
    )

    st.subheader("Deep Learning Architecture")

    st.markdown("""
    - Custom Baseline CNN
    - EfficientNetB0
    - EfficientNetB3
    - ResNet50
    - Weighted Soft Voting Ensemble
    """)

    st.subheader("Technologies Used")

    a, b, c = st.columns(3)

    with a:

        with st.container(border=True):

            st.markdown("**Artificial Intelligence**")

            st.markdown("""
            - TensorFlow
            - Keras
            - Transfer Learning
            - Ensemble Learning
            """)

    with b:

        with st.container(border=True):

            st.markdown("**Data Science**")

            st.markdown("""
            - Python
            - NumPy
            - Pandas
            - Scikit-learn
            """)

    with c:

        with st.container(border=True):

            st.markdown("**Development**")

            st.markdown("""
            - Streamlit
            - VS Code
            - Google Colab
            - Plotly
            - CSS
            """)

    st.subheader("System Limitations")

    st.markdown("""
    - Supports only 10 trained food categories.
    - Recognizes one main food category per image.
    - Requires manual portion weight input.
    - Nutritional values are reference estimates.
    - Prediction confidence does not guarantee correctness.
    - Meal history is stored during the current session.
    """)

    st.subheader("Future Improvements")

    st.markdown("""
    - Expand supported food categories.
    - Automatic portion size estimation.
    - Multiple food detection.
    - Permanent meal history storage.
    - Mobile application development.
    - Inference speed optimization.
    """)

    st.divider()

    st.markdown("""
    ### NutriVision AI

    Food Recognition and Nutrition Estimation

    College of Computing and Information Technology

    Arab Academy for Science, Technology and Maritime Transport
    """)