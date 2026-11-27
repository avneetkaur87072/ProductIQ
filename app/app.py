
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path
import sys
from sklearn.metrics.pairwise import cosine_similarity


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

SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from productiq.text_preprocessing import build_product_classification_text

ARTIFACT_PATH = (
    PROJECT_ROOT
    / "models"
    / "productiq_artifacts.joblib"
)


# ==========================================
# STEP 3: LOAD SAVED ML COMPONENTS
# ==========================================

@st.cache_resource
def load_artifacts(artifact_mtime_ns: int, artifact_size: int):
    return joblib.load(ARTIFACT_PATH)


if not ARTIFACT_PATH.exists():
    st.error("Model artifact file not found!")
    st.info(
        "Please ensure productiq_artifacts.joblib "
        "exists inside the models folder."
    )
    st.stop()


try:
    artifact_stats = ARTIFACT_PATH.stat()
    artifacts = load_artifacts(
        artifact_stats.st_mtime_ns,
        artifact_stats.st_size
    )

    if not isinstance(artifacts, dict):
        raise TypeError(
            "Loaded artifacts must be a dictionary."
        )

except Exception as e:
    st.error("Unable to load the saved ML components.")
    st.warning(
        "The artifact file may be corrupted or incompatible."
    )
    st.exception(e)
    st.stop()


# ==========================================
# STEP 3.1: VALIDATE LOADED ARTIFACTS
# ==========================================

REQUIRED_ARTIFACTS = [
    "product_decision_tree",
    "product_logistic_regression",
    "product_vectorizer",
    "sentiment_naive_bayes",
    "sentiment_logistic_regression",
    "review_vectorizer",
    "similarity_vectorizer",
    "product_tfidf_matrix",
    "imputer",
    "scaler",
    "pca",
    "kmeans",
    "feature_columns",
    "pca_columns",
    "product_catalog"
]

missing_artifacts = [
    key for key in REQUIRED_ARTIFACTS
    if key not in artifacts
]

if missing_artifacts:
    st.error("Some required ML components are missing!")
    st.write("Missing components:", missing_artifacts)
    st.info(
        "Please regenerate the ProductIQ model artifacts."
    )
    st.stop()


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

    # Project introduction

    st.title("🛍️ ProductIQ")

    st.subheader(
        "Intelligent Product Classification & Review Analysis"
    )

    st.write(
        "An ML-powered product intelligence system "
        "built using Amazon product metadata and customer reviews."
    )

    st.caption(
        "Combining Machine Learning, Natural Language Processing "
        "and Unsupervised Learning."
    )

    st.divider()

    # Dashboard metrics

    catalog = artifacts["product_catalog"]

    total_products = len(catalog)

    total_categories = catalog["dataset_category"].nunique()

    total_clusters = catalog["product_cluster"].nunique()

    st.subheader("📊 Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.metric(
                label="Total Products",
                value=f"{total_products:,}"
            )
            st.caption("Products available in the dataset")

    with col2:
        with st.container(border=True):
            st.metric(
                label="Product Categories",
                value=total_categories
            )
            st.caption("Distinct product categories")

    with col3:
        with st.container(border=True):
            st.metric(
                label="Product Clusters",
                value=total_clusters
            )
            st.caption("Groups discovered using K-Means")

    st.divider()

    # Machine Learning models

    st.subheader("🧠 Machine Learning Capabilities")

    st.write(
        "ProductIQ integrates multiple ML techniques "
        "to provide different types of product intelligence."
    )

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### 🏷️ Product Classification")

            st.write(
                "Predicts the product category using "
                "product titles, descriptions and features."
            )

            st.markdown(
                "- Decision Tree\n"
                "- Logistic Regression"
            )

        with st.container(border=True):

            st.markdown("### 💬 Review Sentiment Analysis")

            st.write(
                "Identifies whether customer feedback "
                "expresses positive or negative sentiment."
            )

            st.markdown(
                "- Multinomial Naive Bayes\n"
                "- Logistic Regression"
            )

    with col2:

        with st.container(border=True):

            st.markdown("### 📊 Product Clustering")

            st.write(
                "Discovers groups of similar products "
                "using numerical product characteristics."
            )

            st.markdown(
                "- Principal Component Analysis (PCA)\n"
                "- K-Means Clustering"
            )

        with st.container(border=True):

            st.markdown("### 🔍 Product Recommendations")

            st.write(
                "Finds products with similar textual "
                "descriptions and information."
            )

            st.markdown(
                "- TF-IDF Vectorization\n"
                "- Cosine Similarity"
            )

    st.divider()

    # System status

    st.subheader("⚙️ System Status")

    st.success(
        "All trained models and preprocessing components "
        "loaded successfully!"
    )

    st.caption(
        "ProductIQ uses machine learning models trained "
        "on Amazon product metadata and customer reviews."
    )



# ==========================================
# STEP 6: PRODUCT CATEGORY PREDICTION
# ==========================================

elif page == "Product Category Prediction":

    st.title("🏷️ Product Category Prediction")

    st.write(
        "Predict the category of a product using its title, "
        "description, features and additional details."
    )

    st.divider()

    # Product information form

    st.subheader("📝 Enter Product Information")

    with st.container(border=True):

        product_title = st.text_input(
            "Product Title",
            placeholder="Example: Wireless Bluetooth Headphones"
        )

        product_description = st.text_area(
            "Product Description",
            placeholder="Describe the product...",
            height=120
        )

        col1, col2 = st.columns(2)

        with col1:
            product_features = st.text_area(
                "Product Features",
                placeholder="Example: Noise cancellation, wireless...",
                height=100
            )

        with col2:
            st.info(
                "Only the title, description and features are used "
                "for category prediction, matching the training data."
            )

        predict_button = st.button(
            "🔍 Predict Product Category",
            type="primary",
            use_container_width=True
        )

    # Prediction logic

    if predict_button:

        product_text = build_product_classification_text(
            product_title,
            product_description,
            product_features
        )

        if not product_text:

            st.warning(
                "Please enter some product information first."
            )

        else:

            product_vectorizer = artifacts["product_vectorizer"]

            input_vector = product_vectorizer.transform(
                [product_text]
            )

            if input_vector.nnz == 0:

                st.warning(
                    "Unable to recognize meaningful product information. "
                    "Please enter more descriptive product details."
                )
                st.stop()

            decision_tree = artifacts["product_decision_tree"]

            logistic_regression = artifacts[
                "product_logistic_regression"
            ]

            # Predictions from both models

            dt_prediction = decision_tree.predict(
                input_vector
            )[0]

            lr_prediction = logistic_regression.predict(
                input_vector
            )[0]

            # Logistic Regression probabilities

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

            # Display results

            st.divider()

            st.subheader("📊 Prediction Results")

            col1, col2 = st.columns(2)

            with col1:

                with st.container(border=True):

                    st.markdown("**Decision Tree**")

                    st.metric(
                        "Predicted Category",
                        dt_prediction
                    )

            with col2:

                with st.container(border=True):

                    st.markdown("**Logistic Regression**")

                    st.metric(
                        "Predicted Category",
                        lr_prediction
                    )

            st.divider()

            st.subheader("📈 Category Probability Distribution")

            st.write(
                "The following probabilities are generated "
                "by the Logistic Regression model."
            )

            st.bar_chart(
                probability_df.set_index("Category")[
                    "Probability (%)"
                ]
            )

            st.subheader("Probability Details")

            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Probabilities are model estimates, "
                "not guaranteed measures of correctness."
            )




# ==========================================
# STEP 7: REVIEW SENTIMENT ANALYSIS
# ==========================================

elif page == "Review Sentiment Analysis":

    st.title("💬 Review Sentiment Analysis")

    st.write(
        "Analyze customer reviews using Machine Learning "
        "and Natural Language Processing."
    )

    st.divider()

    # Review input

    st.subheader("📝 Enter Customer Review")

    with st.container(border=True):

        review_text = st.text_area(
            "Customer Review",
            placeholder="Example: The product quality is excellent. "
                        "I am very satisfied with my purchase...",
            height=180
        )

        analyze_button = st.button(
            "🔍 Analyze Sentiment",
            type="primary",
            use_container_width=True
        )

    # Sentiment analysis

    if analyze_button:

        if not review_text.strip():

            st.warning(
                "Please enter a customer review first."
            )

        else:

            review_vectorizer = artifacts["review_vectorizer"]

            review_vector = review_vectorizer.transform(
                [review_text]
            )

            if review_vector.nnz == 0:

                st.warning(
                    "Unable to recognize meaningful review text. "
                    "Please enter a more descriptive review."
                )
                st.stop()

            # Load trained models

            naive_bayes = artifacts["sentiment_naive_bayes"]

            logistic_regression = artifacts[
                "sentiment_logistic_regression"
            ]

            # Generate predictions

            nb_prediction = naive_bayes.predict(
                review_vector
            )[0]

            lr_prediction = logistic_regression.predict(
                review_vector
            )[0]

            # Logistic Regression probabilities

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

            # Display results

            st.divider()

            st.subheader("📊 Sentiment Prediction Results")

            col1, col2 = st.columns(2)

            with col1:

                with st.container(border=True):

                    st.markdown("**Multinomial Naive Bayes**")

                    st.metric(
                        "Predicted Sentiment",
                        nb_prediction
                    )

            with col2:

                with st.container(border=True):

                    st.markdown("**Logistic Regression**")

                    st.metric(
                        "Predicted Sentiment",
                        lr_prediction
                    )

            st.divider()

            # Probability distribution

            st.subheader("📈 Sentiment Probability Distribution")

            st.write(
                "The following probability estimates are "
                "generated by Logistic Regression."
            )

            st.bar_chart(
                probability_df.set_index("Sentiment")[
                    "Probability (%)"
                ]
            )

            st.subheader("Probability Details")

            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Sentiment labels were derived from customer ratings. "
                "Model predictions are estimates and may not capture "
                "every nuance of a review."
            )




# ==========================================
# STEP 8: PRODUCT SEARCH & SIMILARITY
# ==========================================

elif page == "Product Search & Similarity":

    st.title("🔍 Product Search & Similarity")

    st.write(
        "Search for a product and discover similar products "
        "using TF-IDF vectorization and Cosine Similarity."
    )

    st.divider()

    # Load saved product information

    catalog = artifacts["product_catalog"].reset_index(drop=True)

    tfidf_matrix = artifacts["product_tfidf_matrix"]

    # Validate catalog and TF-IDF alignment

    if catalog.empty:

        st.warning("The product catalog is empty.")
        st.stop()

    if catalog.shape[0] != tfidf_matrix.shape[0]:

        st.error(
            "Product catalog and TF-IDF matrix are not aligned."
        )

        st.info(
            "Please regenerate the similarity artifacts "
            "using the same product ordering."
        )
        st.stop()

    # Product search

    st.subheader("🛒 Find a Product")

    with st.container(border=True):

        search_keyword = st.text_input(
            "Enter Product Name or Keyword",
            placeholder="Example: makeup sponge"
        )

        st.caption(
            "Search is case-insensitive and supports partial product names."
        )

    if not search_keyword.strip():

        st.info(
            "Enter a product name or keyword to start searching."
        )

    else:

        # Find matching products

        matching_products = catalog[
            catalog["title"].astype(str).str.contains(
                search_keyword.strip(),
                case=False,
                na=False,
                regex=False
            )
        ]

        total_matches = len(matching_products)

        matching_products = matching_products.head(50)

        if matching_products.empty:

            st.warning(
                "No matching products found. "
                "Try another search keyword."
            )

        else:

            st.success(
                f"Found {total_matches} matching products."
            )

            if total_matches > 50:

                st.info(
                    "Showing the first 50 matching products. "
                    "Refine your search to see more specific results."
                )

            # Display search results

            st.subheader("📋 Search Results")

            st.dataframe(
                matching_products[
                    [
                        "title",
                        "dataset_category",
                        "average_rating",
                        "price"
                    ]
                ].head(10),
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            # Select a product

            st.subheader("🎯 Select a Product for Recommendations")

            selected_index = st.selectbox(
                "Choose a product",
                options=matching_products.index.tolist(),
                format_func=lambda idx: str(
                    catalog.iloc[idx]["title"]
                )[:120]
            )

            selected_product = catalog.iloc[selected_index]

            with st.container(border=True):

                st.markdown("**Selected Product**")

                st.write(selected_product["title"])

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Category",
                    str(selected_product["dataset_category"])
                )

                col2.metric(
                    "Average Rating",
                    (
                        f"{selected_product['average_rating']:.2f}"
                        if pd.notna(selected_product["average_rating"])
                        else "N/A"
                    )
                )

                col3.metric(
                    "Price",
                    (
                        f"{selected_product['price']:.2f}"
                        if pd.notna(selected_product["price"])
                        else "N/A"
                    )
                )

            find_button = st.button(
                "✨ Find Similar Products",
                type="primary",
                use_container_width=True
            )

            if find_button:

                # Calculate similarity scores

                query_vector = tfidf_matrix[selected_index]

                similarity_scores = cosine_similarity(
                    query_vector,
                    tfidf_matrix
                ).flatten()

                # Exclude selected product itself

                similarity_scores[selected_index] = -1

                # Get top 5 similar products

                similar_indices = (
                    similarity_scores.argsort()[::-1][:5]
                )

                recommendations = catalog.iloc[
                    similar_indices
                ][
                    [
                        "title",
                        "dataset_category",
                        "average_rating",
                        "price",
                        "parent_asin"
                    ]
                ].copy()

                # Add similarity scores

                recommendations.insert(
                    0,
                    "Similarity Score (%)",
                    (
                        similarity_scores[similar_indices] * 100
                    ).round(2)
                )

                # Display recommendations

                st.divider()

                st.subheader("⭐ Recommended Similar Products")

                st.dataframe(
                    recommendations,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Similarity scores indicate textual similarity "
                    "between product descriptions. They are not "
                    "prediction probabilities."
                )



# ==========================================
# STEP 9: PRODUCT CLUSTERING
# ==========================================

elif page == "Product Clustering":

    st.title("📊 Product Clustering Analysis")

    st.write(
        "Explore product groups discovered using "
        "PCA and K-Means clustering."
    )

    st.caption(
        "K-Means groups products by numerical metadata, not category labels. "
        "A cluster can contain multiple categories and may reflect ratings, "
        "price, metadata completeness and text lengths."
    )

    st.divider()

    # Load clustered dataset

    cluster_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "products_clustered.csv"
    )

    if not cluster_path.exists():

        st.error("Clustered dataset file not found.")

        st.info(
            "Please ensure products_clustered.csv exists "
            "inside data/processed."
        )
        st.stop()

    try:

        cluster_data = pd.read_csv(cluster_path)

    except pd.errors.EmptyDataError:

        st.error("The clustered dataset file is empty.")
        st.stop()

    except Exception as e:

        st.error("Unable to read the clustered dataset.")
        st.exception(e)
        st.stop()

    # Validate required columns

    REQUIRED_CLUSTER_COLUMNS = [
        "product_cluster",
        "title",
        "average_rating",
        "price",
        "dataset_category",
        "parent_asin"
    ]

    missing_columns = [
        col for col in REQUIRED_CLUSTER_COLUMNS
        if col not in cluster_data.columns
    ]

    if missing_columns:

        st.error("Required clustering columns are missing.")
        st.write("Missing columns:", missing_columns)
        st.stop()

    if cluster_data.empty:

        st.warning(
            "The clustered dataset contains no products."
        )
        st.stop()

    if cluster_data["product_cluster"].isna().any():

        st.error(
            "Some products have missing cluster assignments."
        )
        st.stop()

    if cluster_data["product_cluster"].nunique() == 0:

        st.warning(
            "No valid product clusters are available."
        )
        st.stop()

    # Validate numeric columns

    cluster_data["average_rating"] = pd.to_numeric(
        cluster_data["average_rating"],
        errors="coerce"
    )

    cluster_data["price"] = pd.to_numeric(
        cluster_data["price"],
        errors="coerce"
    )

    # Calculate cluster distribution

    cluster_counts = (
        cluster_data["product_cluster"]
        .value_counts()
        .sort_index()
    )

    total_products = len(cluster_data)

    total_clusters = cluster_data[
        "product_cluster"
    ].nunique()

    # Clustering overview

    st.subheader("📈 Clustering Overview")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.metric(
                "Total Products",
                f"{total_products:,}"
            )

            st.caption("Products included in clustering")

    with col2:

        with st.container(border=True):

            st.metric(
                "Total Clusters",
                total_clusters
            )

            st.caption("Groups discovered by K-Means")

    st.divider()

    # Overall category distribution and cluster composition

    st.subheader("🏷️ Overall Product Category Distribution")

    overall_category_counts = (
        cluster_data["dataset_category"]
        .fillna("Unknown")
        .value_counts()
        .sort_index()
    )

    overall_category_summary = pd.DataFrame({
        "Product Count": overall_category_counts,
        "Percentage of Dataset (%)": (
            overall_category_counts / total_products * 100
        ).round(2)
    })

    category_col1, category_col2 = st.columns(2)

    with category_col1:
        st.bar_chart(
            overall_category_summary["Product Count"],
            x_label="Product Category",
            y_label="Number of Products"
        )

    with category_col2:
        st.dataframe(
            overall_category_summary,
            use_container_width=True
        )

    st.subheader("📊 Category Composition by Cluster")

    cluster_category_counts = pd.crosstab(
        cluster_data["product_cluster"],
        cluster_data["dataset_category"].fillna("Unknown")
    ).sort_index()

    cluster_category_percentages = (
        cluster_category_counts
        .div(cluster_category_counts.sum(axis=1), axis=0)
        .mul(100)
        .round(2)
    )

    cluster_category_summary = pd.concat(
        {
            "Product Count": cluster_category_counts,
            "Within-Cluster Percentage (%)": cluster_category_percentages
        },
        axis=1
    )

    st.caption(
        "The percentage for each cluster is calculated within that cluster; "
        "compare it with the overall dataset percentages above."
    )
    st.dataframe(
        cluster_category_summary,
        use_container_width=True
    )

    st.divider()

    # Cluster distribution

    st.subheader("📊 Product Distribution Across Clusters")

    st.bar_chart(
        cluster_counts,
        x_label="Cluster",
        y_label="Number of Products"
    )

    st.divider()

    # Cluster summary

    cluster_summary = (
        cluster_data.groupby("product_cluster")
        .agg(
            product_count=("title", "count"),
            median_rating=("average_rating", "median"),
            median_price=("price", "median")
        )
        .reset_index()
    )

    cluster_summary["percentage"] = (
        cluster_summary["product_count"]
        / total_products * 100
    ).round(2)

    st.subheader("📋 Cluster Summary")

    st.write(
        "Compare the number of products, median ratings "
        "and median prices across different clusters."
    )

    st.dataframe(
        cluster_summary,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Individual cluster exploration

    st.subheader("🔎 Explore Individual Clusters")

    available_clusters = sorted(
        cluster_data["product_cluster"].unique()
    )

    selected_cluster = st.selectbox(
        "Select a Cluster",
        options=available_clusters,
        format_func=lambda x: f"Cluster {x}"
    )

    selected_products = cluster_data[
        cluster_data["product_cluster"] == selected_cluster
    ]

    if selected_products.empty:

        st.warning(
            "No products are available in this cluster."
        )
        st.stop()

    # Selected cluster metrics

    median_rating = selected_products[
        "average_rating"
    ].median()

    median_price = selected_products[
        "price"
    ].median()

    st.markdown(
        f"### Cluster {selected_cluster} Overview"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True):

            st.metric(
                "Products in Cluster",
                f"{len(selected_products):,}"
            )

    with col2:

        with st.container(border=True):

            st.metric(
                "Median Rating",
                (
                    f"{median_rating:.2f}"
                    if pd.notna(median_rating) else "N/A"
                )
            )

    with col3:

        with st.container(border=True):

            st.metric(
                "Median Price",
                (
                    f"{median_price:.2f}"
                    if pd.notna(median_price) else "N/A"
                )
            )

    st.divider()

    # Category distribution

    st.subheader("🏷️ Product Categories in Selected Cluster")

    category_counts = (
        selected_products["dataset_category"]
        .fillna("Unknown")
        .value_counts()
    )

    if not category_counts.empty:

        st.bar_chart(
            category_counts,
            x_label="Product Category",
            y_label="Number of Products"
        )

    else:

        st.info(
            "No category information is available "
            "for this cluster."
        )

    st.divider()

    # Product details

    st.subheader("🛍️ Products in Selected Cluster")

    st.caption(
        "Showing a fixed random sample of up to 20 products from this cluster. "
        "The category chart above summarizes the entire cluster."
    )

    st.dataframe(
        selected_products.sample(
            n=min(20, len(selected_products)),
            random_state=42
        )[
            [
                "title",
                "dataset_category",
                "average_rating",
                "price",
                "parent_asin"
            ]
        ].head(20),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Clusters are discovered using numerical product "
        "features after PCA dimensionality reduction. "
        "They represent exploratory product segments, "
        "not predefined product categories."
    )

