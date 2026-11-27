
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path



# ==========================================
# STEP 1: PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ProductIQ",
    page_icon="🛍️",
    layout="wide"
)


# ==========================================
# STEP 2: PROJECT PATH
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_PATH = (
    PROJECT_ROOT
    / "models"
    / "productiq_artifacts.joblib"
)


# ==========================================
# STEP 3: LOAD SAVED ML COMPONENTS
# ==========================================

@st.cache_resource
def load_artifacts():
    return joblib.load(ARTIFACT_PATH)


if not ARTIFACT_PATH.exists():
    st.error("Model artifact file not found!")
    st.stop()

artifacts = load_artifacts()


# ==========================================
# STEP 4: SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🛍️ ProductIQ")

st.sidebar.write(
    "ML-Based Product Classification, "
    "Similarity & Review Intelligence"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Product Category Prediction",
        "Review Sentiment Analysis",
        "Product Search & Similarity",
        "Product Clustering"
    ]
)


# ==========================================
# STEP 5: HOME PAGE
# ==========================================

if page == "Home":

    st.title("🛍️ ProductIQ")

    st.subheader(
        "Intelligent Product Classification "
        "& Review Analysis"
    )

    st.write(
        """
        ProductIQ is a machine-learning-based
        product intelligence system built using
        Amazon product metadata and customer reviews.

        It combines supervised learning,
        natural language processing,
        dimensionality reduction and clustering
        to analyze products and customer feedback.
        """
    )

    st.divider()

    catalog = artifacts["product_catalog"]

    total_products = len(catalog)

    total_categories = (
        catalog["dataset_category"].nunique()
    )

    total_clusters = (
        catalog["product_cluster"].nunique()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Products",
        f"{total_products:,}"
    )

    col2.metric(
        "Product Categories",
        total_categories
    )

    col3.metric(
        "Product Clusters",
        total_clusters
    )

    st.divider()

    st.subheader("Machine Learning Models")

    st.write(
        """
        **Product Classification**
        - Decision Tree
        - Logistic Regression

        **Review Sentiment Analysis**
        - Multinomial Naive Bayes
        - Logistic Regression

        **Unsupervised Learning**
        - Principal Component Analysis (PCA)
        - K-Means Clustering

        **Product Recommendations**
        - TF-IDF Vectorization
        - Cosine Similarity
        """
    )

    st.success(
        "All trained models and preprocessing "
        "components loaded successfully!"
    )


# ==========================================
# STEP 6: OTHER DASHBOARD SECTIONS
# ==========================================


elif page == "Product Category Prediction":

    st.title("🏷️ Product Category Prediction")

    st.write(
        "Enter product information to predict "
        "which category the product belongs to."
    )

    st.divider()

    # Input fields

    product_title = st.text_input(
        "Product Title",
        placeholder="Enter the product name..."
    )

    product_description = st.text_area(
        "Product Description",
        placeholder="Describe the product..."
    )

    product_features = st.text_area(
        "Product Features",
        placeholder="Enter important product features..."
    )

    product_details = st.text_area(
        "Additional Details (Optional)",
        placeholder="Enter any additional information..."
    )

    # Prediction button

    if st.button("Predict Product Category"):

        # Combine all product information

        product_text = " ".join([
            product_title,
            product_description,
            product_features,
            product_details
        ]).strip()

        if not product_text:

            st.warning(
                "Please enter some product information first."
            )

        else:

            # Convert text into numerical features

            product_vectorizer = artifacts["product_vectorizer"]

            input_vector = product_vectorizer.transform(
                [product_text]
            )

            # Load trained models

            decision_tree = artifacts["product_decision_tree"]

            logistic_regression = artifacts[
                "product_logistic_regression"
            ]

            # Make predictions

            dt_prediction = decision_tree.predict(
                input_vector
            )[0]

            lr_prediction = logistic_regression.predict(
                input_vector
            )[0]

            # Get Logistic Regression probabilities

            probabilities = logistic_regression.predict_proba(
                input_vector
            )[0]

            categories = logistic_regression.classes_

            probability_df = pd.DataFrame({
                "Category": categories,
                "Probability (%)": probabilities * 100
            })

            probability_df = probability_df.sort_values(
                by="Probability (%)",
                ascending=False
            )

            # Display predictions

            st.divider()

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Decision Tree Prediction",
                dt_prediction
            )

            col2.metric(
                "Logistic Regression Prediction",
                lr_prediction
            )

            st.subheader(
                "Category Probability Distribution"
            )

            st.bar_chart(
                probability_df.set_index("Category")[
                    "Probability (%)"
                ]
            )

            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Probabilities are model estimates, "
                "not guaranteed measures of correctness."
            )




elif page == "Review Sentiment Analysis":

    st.title("💬 Review Sentiment Analysis")

    st.write(
        "Analyze customer reviews using "
        "Machine Learning and Natural Language Processing."
    )

    st.divider()

    # Step 1: User review input

    review_text = st.text_area(
        "Enter Customer Review",
        placeholder="Write your product review here...",
        height=150
    )

    # Step 2: Analyze button

    if st.button("Analyze Sentiment"):

        if not review_text.strip():

            st.warning(
                "Please enter a customer review first."
            )

        else:

            # Step 3: Convert review into numerical features

            review_vectorizer = artifacts["review_vectorizer"]

            review_vector = review_vectorizer.transform(
                [review_text]
            )

            # Step 4: Load trained models

            naive_bayes = artifacts["sentiment_naive_bayes"]

            logistic_regression = artifacts[
                "sentiment_logistic_regression"
            ]

            # Step 5: Make predictions

            nb_prediction = naive_bayes.predict(
                review_vector
            )[0]

            lr_prediction = logistic_regression.predict(
                review_vector
            )[0]

            # Step 6: Get Logistic Regression probabilities

            probabilities = logistic_regression.predict_proba(
                review_vector
            )[0]

            sentiments = logistic_regression.classes_

            probability_df = pd.DataFrame({
                "Sentiment": sentiments,
                "Probability (%)": probabilities * 100
            })

            probability_df = probability_df.sort_values(
                by="Probability (%)",
                ascending=False
            )

            # Step 7: Display results

            st.divider()

            st.subheader("Sentiment Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Naive Bayes Prediction",
                nb_prediction
            )

            col2.metric(
                "Logistic Regression Prediction",
                lr_prediction
            )

            # Step 8: Display probability chart

            st.subheader(
                "Sentiment Probability Distribution"
            )

            st.bar_chart(
                probability_df.set_index("Sentiment")[
                    "Probability (%)"
                ]
            )

            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Sentiment labels were derived from customer "
                "ratings. Model predictions are estimates and "
                "may not capture every nuance of a review."
            )



elif page == "Product Search & Similarity":

    st.title("Product Search & Similarity")
    st.info("This section will be implemented next.")


elif page == "Product Clustering":

    st.title("Product Clustering")
    st.info("This section will be implemented next.")
