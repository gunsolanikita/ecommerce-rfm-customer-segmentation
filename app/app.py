import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import sys


# ============================================================
# 1. PROJECT PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.prediction import predict_customer_segment


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="E-Commerce Customer Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 700;
    }

    .subtitle {
        font-size: 17px;
        color: #808080;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. FILE PATHS
# ============================================================

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "customer_segments.csv"
)

EVALUATION_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "model_evaluation.csv"
)


# ============================================================
# 5. LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH)

    required_columns = [
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary",
        "Cluster",
        "Persona"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    return data


@st.cache_data
def load_evaluation_data():

    data = pd.read_csv(EVALUATION_PATH)

    required_columns = [
        "K",
        "Inertia",
        "SilhouetteScore"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing evaluation columns: {missing_columns}"
        )

    return data


try:

    df = load_data()
    evaluation_df = load_evaluation_data()

except FileNotFoundError as error:

    st.error(
        f"Required project file was not found: {error}"
    )

    st.stop()

except Exception as error:

    st.error(
        f"Unable to load project data: {error}"
    )

    st.stop()


# ============================================================
# 6. PERSONA INFORMATION
# ============================================================

persona_info = {

    "Champions": {

        "emoji": "💎",

        "description":
            "Highly engaged customers who purchase recently, "
            "purchase frequently and generate high monetary value.",

        "characteristics": [
            "Very recent purchases",
            "Highest purchase frequency",
            "Highest customer spending",
            "Strong customer engagement"
        ],

        "strategy": [
            "Offer VIP loyalty rewards",
            "Provide exclusive product access",
            "Give early access to sales",
            "Provide premium membership benefits",
            "Send personalized product recommendations"
        ]
    },

    "Regular Customers": {

        "emoji": "❤️",

        "description":
            "Established repeat customers with consistent "
            "purchasing behaviour and significant spending.",

        "characteristics": [
            "Repeat purchasers",
            "Moderate recency",
            "Moderate purchase frequency",
            "Significant customer spending"
        ],

        "strategy": [
            "Provide loyalty points",
            "Use cross-selling campaigns",
            "Send personalized promotions",
            "Recommend product bundles",
            "Encourage higher purchase frequency"
        ]
    },

    "New / Promising": {

        "emoji": "🌱",

        "description":
            "Recently active customers with relatively limited "
            "purchase history and potential for future growth.",

        "characteristics": [
            "Recent purchases",
            "Low current purchase frequency",
            "Relatively low current spending",
            "Potential for future growth"
        ],

        "strategy": [
            "Provide welcome offers",
            "Offer second-purchase discounts",
            "Recommend popular products",
            "Send onboarding emails",
            "Introduce loyalty programs"
        ]
    },

    "Inactive / Lost": {

        "emoji": "💤",

        "description":
            "Customers who have not purchased recently and "
            "currently demonstrate relatively low engagement.",

        "characteristics": [
            "Long time since last purchase",
            "Low purchase frequency",
            "Low customer spending",
            "Low current engagement"
        ],

        "strategy": [
            "Run win-back campaigns",
            "Provide comeback discounts",
            "Send limited-time offers",
            "Send re-engagement emails",
            "Collect customer feedback"
        ]
    }
}


# ============================================================
# 7. SIDEBAR
# ============================================================

st.sidebar.title(
    "🛒 Customer Intelligence"
)

st.sidebar.caption(
    "E-Commerce RFM Segmentation System"
)

st.sidebar.divider()

page = st.sidebar.radio(

    "NAVIGATION",

    [
        "🏠 Overview",
        "📊 RFM Analysis",
        "🤖 Customer Segmentation",
        "📈 Model Insights",
        "👥 Customer Personas",
        "🔎 Customer Analyzer",
        "🎯 Predict Customer",
        "💡 Marketing Strategy"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Technology Stack**

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - K-Means
    - Plotly
    - Streamlit
    """
)

st.sidebar.divider()

st.sidebar.caption(
    "RFM Customer Segmentation Project"
)


# ============================================================
# 8. COMMON METRICS
# ============================================================

total_customers = df["CustomerID"].nunique()

avg_recency = df["Recency"].mean()

avg_frequency = df["Frequency"].mean()

avg_monetary = df["Monetary"].mean()

total_revenue = df["Monetary"].sum()

total_segments = df["Cluster"].nunique()


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "🏠 Overview":

    st.title(
        "🛒 E-Commerce Customer Intelligence"
    )

    st.markdown(
        """
        <p class="subtitle">
        RFM Customer Segmentation & Persona Discovery
        using Machine Learning
        </p>
        """,
        unsafe_allow_html=True
    )

    st.write(
        """
        This application analyzes historical e-commerce
        purchasing behaviour and discovers meaningful customer
        segments using **RFM Analysis** and **K-Means Clustering**.
        """
    )

    st.divider()

    st.subheader(
        "📊 Business Overview"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "👥 Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "📅 Avg. Recency",
        f"{avg_recency:.1f} days"
    )

    col3.metric(
        "🛍️ Avg. Frequency",
        f"{avg_frequency:.1f} orders"
    )

    col4.metric(
        "💰 Avg. Customer Spend",
        f"£{avg_monetary:,.2f}"
    )

    st.divider()

    col1, col2 = st.columns(2)

    col1.metric(
        "💰 Total Customer Spending",
        f"£{total_revenue:,.2f}"
    )

    col2.metric(
        "🎯 Customer Segments",
        total_segments
    )

    st.divider()

    st.subheader(
        "👥 Customer Segment Distribution"
    )

    segment_counts = (
        df["Persona"]
        .value_counts()
        .reset_index()
    )

    segment_counts.columns = [
        "Persona",
        "Customers"
    ]

    segment_counts["Percentage"] = (
        segment_counts["Customers"]
        / total_customers
        * 100
    ).round(2)

    fig = px.bar(
        segment_counts,
        x="Persona",
        y="Customers",
        color="Persona",
        text="Customers",
        title="Customers by Persona"
    )

    fig.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader(
            "Segment Share"
        )

        fig_pie = px.pie(
            segment_counts,
            names="Persona",
            values="Customers",
            hole=0.45
        )

        st.plotly_chart(
            fig_pie,
            use_container_width=True
        )

    with col2:

        st.subheader(
            "Segment Summary"
        )

        st.dataframe(
            segment_counts,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# PAGE 2: RFM ANALYSIS
# ============================================================

elif page == "📊 RFM Analysis":

    st.title(
        "📊 RFM Analysis"
    )

    st.write(
        """
        RFM analysis summarizes customer purchasing behaviour
        using three important dimensions.
        """
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader(
            "📅 Recency"
        )

        st.write(
            "How recently did the customer make a purchase?"
        )

        st.info(
            "Lower Recency = More recent customer"
        )

    with col2:

        st.subheader(
            "🛍️ Frequency"
        )

        st.write(
            "How frequently does the customer purchase?"
        )

        st.info(
            "Higher Frequency = More repeat orders"
        )

    with col3:

        st.subheader(
            "💰 Monetary"
        )

        st.write(
            "How much has the customer spent?"
        )

        st.info(
            "Higher Monetary = Greater spending"
        )

    st.divider()

    feature = st.selectbox(
        "Select RFM Feature",
        [
            "Recency",
            "Frequency",
            "Monetary"
        ]
    )

    fig = px.histogram(
        df,
        x=feature,
        nbins=40,
        marginal="box",
        title=f"Distribution of {feature}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader(
        "Outlier Analysis"
    )

    box_fig = px.box(
        df,
        y=feature,
        points="outliers",
        title=f"{feature} Box Plot"
    )

    st.plotly_chart(
        box_fig,
        use_container_width=True
    )

    st.subheader(
        "RFM Statistical Summary"
    )

    stats = df[
        [
            "Recency",
            "Frequency",
            "Monetary"
        ]
    ].describe()

    st.dataframe(
        stats,
        use_container_width=True
    )


# ============================================================
# PAGE 3: CUSTOMER SEGMENTATION
# ============================================================

elif page == "🤖 Customer Segmentation":

    st.title(
        "🤖 Customer Segmentation"
    )

    st.write(
        """
        Customers were grouped using **K-Means Clustering**
        based on their Recency, Frequency and Monetary
        purchasing behaviour.
        """
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Algorithm",
        "K-Means"
    )

    col2.metric(
        "Clusters",
        total_segments
    )

    col3.metric(
        "Learning Type",
        "Unsupervised"
    )

    st.divider()

    st.subheader(
        "Frequency vs Monetary"
    )

    fig = px.scatter(
        df,
        x="Frequency",
        y="Monetary",
        color="Persona",
        hover_data=[
            "CustomerID",
            "Recency",
            "Cluster"
        ],
        log_x=True,
        log_y=True,
        title="K-Means Customer Segments"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader(
        "Recency vs Frequency"
    )

    fig2 = px.scatter(
        df,
        x="Recency",
        y="Frequency",
        color="Persona",
        hover_data=[
            "CustomerID",
            "Monetary"
        ],
        title="Customer Purchasing Behaviour"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.subheader(
        "Cluster Summary"
    )

    cluster_summary = (
        df.groupby(
            [
                "Cluster",
                "Persona"
            ]
        )
        .agg(
            Customers=(
                "CustomerID",
                "count"
            ),
            Avg_Recency=(
                "Recency",
                "mean"
            ),
            Avg_Frequency=(
                "Frequency",
                "mean"
            ),
            Avg_Monetary=(
                "Monetary",
                "mean"
            )
        )
        .round(2)
        .reset_index()
    )

    st.dataframe(
        cluster_summary,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# PAGE 4: MODEL INSIGHTS
# ============================================================

elif page == "📈 Model Insights":

    st.title(
        "📈 Machine Learning Model Insights"
    )

    st.write(
        """
        This section explains how the customer segmentation
        model was developed and evaluated.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # ML PIPELINE
    # --------------------------------------------------------

    st.subheader(
        "🔄 Machine Learning Pipeline"
    )

    st.markdown(
        """
        ### 1. Transaction Data
        Historical e-commerce purchase records.

        ↓

        ### 2. Data Cleaning
        - Missing Customer IDs removed
        - Duplicate rows removed
        - Cancelled transactions excluded
        - Invalid quantities removed
        - Invalid prices removed

        ↓

        ### 3. RFM Feature Engineering
        Customer behaviour represented using:

        - **Recency**
        - **Frequency**
        - **Monetary**

        ↓

        ### 4. Log Transformation
        `log(1 + x)` was applied to reduce skewness
        and the influence of extreme values.

        ↓

        ### 5. StandardScaler
        RFM features were standardized before clustering.

        ↓

        ### 6. K-Means Clustering
        Customers were grouped based on similarities in
        purchasing behaviour.

        ↓

        ### 7. Persona Discovery
        Numerical clusters were interpreted and converted
        into meaningful business personas.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # WHY UNSUPERVISED LEARNING
    # --------------------------------------------------------

    st.subheader(
        "Why Unsupervised Learning?"
    )

    st.write(
        """
        The original dataset does not contain predefined
        customer segment labels.

        Therefore, customer segmentation is an
        **unsupervised learning problem**.

        K-Means discovers customer groups directly from
        purchasing behaviour.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # WHY K-MEANS
    # --------------------------------------------------------

    st.subheader(
        "Why K-Means?"
    )

    st.write(
        """
        K-Means groups numerical observations based on
        similarity.

        Each customer is assigned to the nearest cluster
        centroid, and the algorithm attempts to minimize
        within-cluster variation.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # WHY LOG TRANSFORMATION
    # --------------------------------------------------------

    st.subheader(
        "Why Log Transformation?"
    )

    st.write(
        """
        Frequency and Monetary values can be highly
        right-skewed because a small number of customers
        purchase much more frequently or spend much more
        than typical customers.

        A `log(1 + x)` transformation reduces this skewness
        and limits the influence of extreme values.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # WHY STANDARD SCALER
    # --------------------------------------------------------

    st.subheader(
        "Why Feature Scaling?"
    )

    st.write(
        """
        K-Means is a distance-based algorithm.

        Monetary values can be much larger numerically than
        Recency and Frequency.

        **StandardScaler** places the transformed RFM
        features on comparable scales so that one feature
        does not dominate simply because of its numerical
        magnitude.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # SELECTING K
    # --------------------------------------------------------

    st.subheader(
        "🎯 Selecting the Number of Clusters"
    )

    st.write(
        """
        Different values of K were evaluated using two
        complementary techniques:

        **Elbow Method**

        Measures how the within-cluster inertia decreases
        as additional clusters are introduced.

        **Silhouette Score**

        Measures how well customers fit within their
        assigned cluster relative to neighbouring clusters.

        The final choice also considers whether the resulting
        customer groups are meaningful and actionable.
        """
    )

    # --------------------------------------------------------
    # MODEL EVALUATION GRAPHS
    # --------------------------------------------------------

    st.subheader(
        "📉 Model Evaluation"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            "### Elbow Method"
        )

        elbow_fig = px.line(
            evaluation_df,
            x="K",
            y="Inertia",
            markers=True,
            title="Elbow Method"
        )

        elbow_fig.update_xaxes(
            dtick=1,
            title="Number of Clusters (K)"
        )

        elbow_fig.update_yaxes(
            title="Inertia"
        )

        st.plotly_chart(
            elbow_fig,
            use_container_width=True
        )

    with col2:

        st.markdown(
            "### Silhouette Score"
        )

        silhouette_fig = px.line(
            evaluation_df,
            x="K",
            y="SilhouetteScore",
            markers=True,
            title="Silhouette Score by K"
        )

        silhouette_fig.update_xaxes(
            dtick=1,
            title="Number of Clusters (K)"
        )

        silhouette_fig.update_yaxes(
            title="Silhouette Score"
        )

        st.plotly_chart(
            silhouette_fig,
            use_container_width=True
        )

    # --------------------------------------------------------
    # MODEL EVALUATION TABLE
    # --------------------------------------------------------

    st.subheader(
        "Model Evaluation Results"
    )

    display_evaluation = evaluation_df.copy()

    display_evaluation["Inertia"] = (
        display_evaluation["Inertia"]
        .round(2)
    )

    display_evaluation["SilhouetteScore"] = (
        display_evaluation["SilhouetteScore"]
        .round(4)
    )

    st.dataframe(
        display_evaluation,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # FINAL K
    # --------------------------------------------------------

    selected_k = 4

    selected_result = evaluation_df[
        evaluation_df["K"] == selected_k
    ]

    if not selected_result.empty:

        selected_inertia = (
            selected_result[
                "Inertia"
            ].iloc[0]
        )

        selected_silhouette = (
            selected_result[
                "SilhouetteScore"
            ].iloc[0]
        )

        st.subheader(
            "🎯 Final Model Selection"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Selected K",
            selected_k
        )

        col2.metric(
            "Silhouette Score",
            f"{selected_silhouette:.4f}"
        )

        col3.metric(
            "Inertia",
            f"{selected_inertia:.2f}"
        )

        st.success(
            """
            **Final Model: K = 4**

            Four clusters were selected after considering
            the Elbow Method, Silhouette Score and the
            business interpretability of the resulting
            customer groups.
            """
        )

    st.divider()

    # --------------------------------------------------------
    # FINAL CLUSTER SUMMARY
    # --------------------------------------------------------

    st.subheader(
        "Final Customer Segments"
    )

    cluster_summary = (
        df.groupby(
            [
                "Cluster",
                "Persona"
            ]
        )
        .agg(
            Customers=(
                "CustomerID",
                "count"
            ),
            Avg_Recency=(
                "Recency",
                "mean"
            ),
            Avg_Frequency=(
                "Frequency",
                "mean"
            ),
            Avg_Monetary=(
                "Monetary",
                "mean"
            )
        )
        .round(2)
        .reset_index()
    )

    st.dataframe(
        cluster_summary,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# PAGE 5: CUSTOMER PERSONAS
# ============================================================

elif page == "👥 Customer Personas":

    st.title(
        "👥 Customer Persona Discovery"
    )

    st.write(
        """
        The numerical K-Means clusters were analyzed using
        their RFM characteristics and converted into
        understandable customer personas.
        """
    )

    st.divider()

    for persona, info in persona_info.items():

        persona_df = df[
            df["Persona"] == persona
        ]

        if persona_df.empty:
            continue

        with st.container(
            border=True
        ):

            st.subheader(
                f"{info['emoji']} {persona}"
            )

            st.write(
                info["description"]
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Customers",
                f"{len(persona_df):,}"
            )

            col2.metric(
                "Avg. Recency",
                f"{persona_df['Recency'].mean():.1f} days"
            )

            col3.metric(
                "Avg. Frequency",
                f"{persona_df['Frequency'].mean():.2f}"
            )

            col4.metric(
                "Avg. Spending",
                f"£{persona_df['Monetary'].mean():,.2f}"
            )

            st.markdown(
                "**Characteristics**"
            )

            for characteristic in info["characteristics"]:

                st.write(
                    f"✓ {characteristic}"
                )

            st.markdown(
                "**Recommended Strategy**"
            )

            for action in info["strategy"]:

                st.write(
                    f"→ {action}"
                )


# ============================================================
# PAGE 6: CUSTOMER ANALYZER
# ============================================================

elif page == "🔎 Customer Analyzer":

    st.title(
        "🔎 Individual Customer Analyzer"
    )

    st.write(
        """
        Select an existing customer to analyze their RFM
        purchasing behaviour and customer persona.
        """
    )

    st.divider()

    customer_ids = sorted(
        df["CustomerID"]
        .dropna()
        .unique()
    )

    customer_id = st.selectbox(
        "Select Customer ID",
        customer_ids,
        format_func=lambda x: str(
            int(x)
        )
    )

    customer = df[
        df["CustomerID"] == customer_id
    ].iloc[0]

    persona = customer[
        "Persona"
    ]

    info = persona_info.get(
        persona
    )

    st.divider()

    st.subheader(
        f"Customer #{int(customer_id)}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "📅 Recency",
        f"{customer['Recency']:.0f} days"
    )

    col2.metric(
        "🛍️ Frequency",
        f"{customer['Frequency']:.0f} orders"
    )

    col3.metric(
        "💰 Monetary",
        f"£{customer['Monetary']:,.2f}"
    )

    st.divider()

    st.subheader(
        "Customer Persona"
    )

    if info:

        st.success(
            f"{info['emoji']} {persona}"
        )

        st.write(
            info["description"]
        )

    st.write(
        f"**Assigned Cluster:** "
        f"{int(customer['Cluster'])}"
    )

    st.divider()

    if info:

        st.subheader(
            "Customer Behaviour"
        )

        for characteristic in info["characteristics"]:

            st.write(
                f"✓ {characteristic}"
            )

        st.subheader(
            "💡 Recommended Marketing Actions"
        )

        for action in info["strategy"]:

            st.write(
                f"→ {action}"
            )


# ============================================================
# PAGE 7: NEW CUSTOMER PREDICTION
# ============================================================

elif page == "🎯 Predict Customer":

    st.title(
        "🎯 New Customer Segment Predictor"
    )

    st.write(
        """
        Enter the RFM purchasing behaviour of a customer.

        The saved preprocessing pipeline and trained
        **K-Means model** will assign the customer to one
        of the learned customer segments.
        """
    )

    st.divider()

    st.subheader(
        "Enter Customer RFM Values"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        recency = st.number_input(
            "📅 Recency (Days)",
            min_value=0,
            max_value=1000,
            value=30,
            step=1,
            help=(
                "Number of days since the "
                "customer's most recent purchase."
            )
        )

    with col2:

        frequency = st.number_input(
            "🛍️ Frequency (Orders)",
            min_value=1,
            max_value=1000,
            value=5,
            step=1,
            help=(
                "Number of unique orders "
                "placed by the customer."
            )
        )

    with col3:

        monetary = st.number_input(
            "💰 Monetary Value (£)",
            min_value=0.0,
            value=1000.0,
            step=100.0,
            help=(
                "Total historical spending "
                "of the customer."
            )
        )

    st.divider()

    if st.button(
        "🔍 Predict Customer Segment",
        type="primary",
        use_container_width=True
    ):

        try:

            cluster, persona = (
                predict_customer_segment(
                    recency,
                    frequency,
                    monetary
                )
            )

            info = persona_info.get(
                persona
            )

            st.success(
                "Customer segment predicted successfully!"
            )

            st.subheader(
                "Prediction Result"
            )

            if info:

                st.header(
                    f"{info['emoji']} {persona}"
                )

            else:

                st.header(
                    f"👤 {persona}"
                )

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Cluster",
                cluster
            )

            col2.metric(
                "Customer Persona",
                persona
            )

            st.divider()

            st.subheader(
                "Customer RFM Profile"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Recency",
                f"{recency} days"
            )

            col2.metric(
                "Frequency",
                f"{frequency} orders"
            )

            col3.metric(
                "Monetary",
                f"£{monetary:,.2f}"
            )

            if info:

                st.divider()

                st.subheader(
                    "Customer Interpretation"
                )

                st.write(
                    info["description"]
                )

                st.markdown(
                    "**Typical Segment Characteristics**"
                )

                for characteristic in info["characteristics"]:

                    st.write(
                        f"✓ {characteristic}"
                    )

                st.subheader(
                    "💡 Recommended Marketing Actions"
                )

                for action in info["strategy"]:

                    st.write(
                        f"→ {action}"
                    )

        except Exception as error:

            st.error(
                f"Unable to make prediction: {error}"
            )


# ============================================================
# PAGE 8: MARKETING STRATEGY
# ============================================================

elif page == "💡 Marketing Strategy":

    st.title(
        "💡 Customer Marketing Strategy"
    )

    st.write(
        """
        Customer segmentation allows businesses to move
        from one-size-fits-all marketing toward targeted
        customer engagement strategies.
        """
    )

    st.divider()

    selected_persona = st.selectbox(
        "Select Customer Persona",
        list(
            persona_info.keys()
        )
    )

    info = persona_info[
        selected_persona
    ]

    persona_df = df[
        df["Persona"] == selected_persona
    ]

    st.header(
        f"{info['emoji']} {selected_persona}"
    )

    st.write(
        info["description"]
    )

    st.divider()

    st.subheader(
        "📊 Segment Overview"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "👥 Customers",
        f"{len(persona_df):,}"
    )

    if not persona_df.empty:

        col2.metric(
            "📅 Avg. Recency",
            f"{persona_df['Recency'].mean():.1f} days"
        )

        col3.metric(
            "🛍️ Avg. Frequency",
            f"{persona_df['Frequency'].mean():.2f}"
        )

        col4.metric(
            "💰 Avg. Spending",
            f"£{persona_df['Monetary'].mean():,.2f}"
        )

    st.divider()

    st.subheader(
        "👤 Customer Characteristics"
    )

    for characteristic in info[
        "characteristics"
    ]:

        st.write(
            f"✓ {characteristic}"
        )

    st.divider()

    st.subheader(
        "🎯 Recommended Marketing Actions"
    )

    for action in info["strategy"]:

        st.write(
            f"→ {action}"
        )

    st.divider()

    st.subheader(
        "🏆 Business Objective"
    )

    if selected_persona == "Champions":

        st.success(
            """
            **Objective: Retain and Reward**

            Protect these high-value customers through
            personalized experiences, loyalty benefits and
            exclusive offers.
            """
        )

    elif selected_persona == "Regular Customers":

        st.info(
            """
            **Objective: Increase Customer Value**

            Encourage these repeat customers to purchase
            more frequently and increase their spending,
            helping them progress toward the Champion segment.
            """
        )

    elif selected_persona == "New / Promising":

        st.info(
            """
            **Objective: Build Customer Loyalty**

            Encourage additional purchases and develop
            stronger relationships through onboarding,
            relevant recommendations and loyalty incentives.
            """
        )

    elif selected_persona == "Inactive / Lost":

        st.warning(
            """
            **Objective: Customer Reactivation**

            Attempt to bring these customers back using
            win-back campaigns, personalized offers and
            limited-time incentives.
            """
        )

    st.divider()

    if not persona_df.empty:

        segment_revenue = (
            persona_df["Monetary"].sum()
        )

        revenue_percentage = (
            segment_revenue
            / total_revenue
            * 100
        )

        st.subheader(
            "💰 Segment Spending Contribution"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Segment Spending",
            f"£{segment_revenue:,.2f}"
        )

        col2.metric(
            "Share of Customer Spending",
            f"{revenue_percentage:.1f}%"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "E-Commerce Customer Intelligence | "
    "RFM Analysis + K-Means Clustering | "
    "Built with Python, Scikit-learn & Streamlit"
)