import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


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
# 3. LOAD CUSTOM CSS
# ============================================================

CSS_PATH = Path(__file__).resolve().parent / "styles.css"

if CSS_PATH.exists():
    with open(CSS_PATH, "r", encoding="utf-8") as css_file:
        st.markdown(
            f"<style>{css_file.read()}</style>",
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
# 6. HELPER FUNCTIONS
# ============================================================

def hero(eyebrow, title, subtitle):

    st.markdown(
        '<div class="dashboard-hero">'
        f'<div class="dashboard-eyebrow">{eyebrow}</div>'
        f'<div class="dashboard-title">{title}</div>'
        f'<div class="dashboard-subtitle">{subtitle}</div>'
        '</div>',
        unsafe_allow_html=True
    )


def section_label(text):

    st.markdown(
        f'<div class="section-label">{text}</div>',
        unsafe_allow_html=True
    )


def persona_badge(text, css_class):

    st.markdown(
        f'<div class="persona-badge {css_class}">{text}</div>',
        unsafe_allow_html=True
    )


def style_chart(fig):

    fig.update_layout(

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        font=dict(
            color="#E2E8F0",
            size=14
        ),

        title=dict(
            font=dict(
                color="#FFFFFF",
                size=20
            )
        ),

        legend=dict(
            font=dict(
                color="#E2E8F0",
                size=13
            )
        ),

        legend_title_text="",

        margin=dict(
            l=75,
            r=40,
            t=70,
            b=75
        )
    )

    # X AXIS
    fig.update_xaxes(

        title_font=dict(
            color="#E2E8F0",
            size=15
        ),

        tickfont=dict(
            color="#CBD5E1",
            size=13
        ),

        showgrid=True,
        gridcolor="rgba(203,213,225,0.35)",
        gridwidth=1,

        zeroline=True,
        zerolinecolor="#64748B",
        zerolinewidth=2,

        showline=True,
        linecolor="#64748B",
        linewidth=2,

        ticks="outside",
        tickcolor="#94A3B8",
        tickwidth=2,
        ticklen=6
    )

    # Y AXIS
    fig.update_yaxes(

        title_font=dict(
            color="#E2E8F0",
            size=15
        ),

        tickfont=dict(
            color="#CBD5E1",
            size=13
        ),

        showgrid=True,
        gridcolor="rgba(203,213,225,0.35)",
        gridwidth=1,

        zeroline=True,
        zerolinecolor="#64748B",
        zerolinewidth=2,

        showline=True,
        linecolor="#64748B",
        linewidth=2,

        ticks="outside",
        tickcolor="#94A3B8",
        tickwidth=2,
        ticklen=6
    )

    return fig


# ============================================================
# 7. PERSONA INFORMATION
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
# 8. SIDEBAR
# ============================================================

st.sidebar.markdown(
    '<div style="font-size:1.35rem;font-weight:800;color:#f8fafc;">'
    '◈ Customer Intelligence'
    '</div>'
    '<div style="color:#94a3b8;font-size:0.82rem;'
    'margin-top:4px;margin-bottom:12px;">'
    'E-Commerce Analytics Platform'
    '</div>',
    unsafe_allow_html=True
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
    "### 🤖 ML Model"
)

st.sidebar.success(
    "● MODEL READY"
)

st.sidebar.caption(
    "K-Means Clustering"
)

st.sidebar.caption(
    "4 Customer Segments"
)

st.sidebar.caption(
    "Recency • Frequency • Monetary"
)

st.sidebar.divider()


with st.sidebar.expander(
    "⚙️ Technology Stack"
):

    st.markdown(
        """
**Machine Learning**
- Scikit-learn
- K-Means
- StandardScaler

**Data**
- Python
- Pandas
- NumPy

**Visualization**
- Plotly

**Application**
- Streamlit
        """
    )


st.sidebar.divider()

st.sidebar.caption(
    "RFM Customer Segmentation & Persona Discovery"
)


# ============================================================
# 9. COMMON METRICS
# ============================================================

total_customers = df[
    "CustomerID"
].nunique()

avg_recency = df[
    "Recency"
].mean()

avg_frequency = df[
    "Frequency"
].mean()

avg_monetary = df[
    "Monetary"
].mean()

total_revenue = df[
    "Monetary"
].sum()

total_segments = df[
    "Cluster"
].nunique()


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "🏠 Overview":

    hero(
        "CUSTOMER INTELLIGENCE PLATFORM",

        "Understand your customers.<br>"
        "Grow with better decisions.",

        "Transform e-commerce purchasing behaviour into "
        "meaningful customer segments using RFM analysis "
        "and machine learning."
    )


    section_label(
        "EXECUTIVE OVERVIEW"
    )

    st.subheader(
        "Business Performance"
    )


    champion_count = len(
        df[
            df["Persona"] == "Champions"
        ]
    )

    champion_percentage = (
        champion_count
        / total_customers
        * 100
    )


    col1, col2, col3, col4 = st.columns(4)


    col1.metric(
        "👥 Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "💰 Customer Spending",
        f"£{total_revenue:,.0f}"
    )

    col3.metric(
        "💎 Champions",
        f"{champion_count:,}",
        f"{champion_percentage:.1f}% of customers"
    )

    col4.metric(
        "🎯 Customer Segments",
        total_segments
    )


    st.write("")


    col1, col2, col3 = st.columns(3)


    col1.metric(
        "📅 Average Recency",
        f"{avg_recency:.1f} days"
    )

    col2.metric(
        "🛍️ Average Frequency",
        f"{avg_frequency:.1f} orders"
    )

    col3.metric(
        "💷 Average Customer Value",
        f"£{avg_monetary:,.2f}"
    )


    st.divider()


    # --------------------------------------------------------
    # CUSTOMER PORTFOLIO
    # --------------------------------------------------------

    section_label(
        "CUSTOMER PORTFOLIO"
    )

    st.subheader(
        "How is our customer base distributed?"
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
    ).round(1)


    chart_col1, chart_col2 = st.columns(
        [1.6, 1]
    )


    with chart_col1:

        fig = px.bar(
            segment_counts,
            x="Persona",
            y="Customers",
            color="Persona",
            text="Customers",
            title="Customer Distribution by Segment"
        )

        fig.update_traces(
            textposition="outside"
        )

        fig = style_chart(
            fig
        )

        fig.update_layout(
            showlegend=False
        )

        fig.update_xaxes(
            title=""
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


    with chart_col2:

        fig_pie = px.pie(
            segment_counts,
            names="Persona",
            values="Customers",
            hole=0.60,
            title="Customer Mix"
        )

        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",

            font=dict(
                color="#E2E8F0",
                size=13
            ),

            title=dict(
                font=dict(
                    color="#FFFFFF",
                    size=20
                )
            ),

            legend=dict(
                font=dict(
                    color="#E2E8F0"
                )
            ),

            legend_title_text=""
        )

        fig_pie.update_traces(
            textposition="inside",
            textinfo="percent"
        )

        st.plotly_chart(
            fig_pie,
            width="stretch"
        )


    st.divider()


    # --------------------------------------------------------
    # SEGMENT SNAPSHOT
    # --------------------------------------------------------

    section_label(
        "SEGMENT SNAPSHOT"
    )

    st.subheader(
        "Meet your customer segments"
    )


    champions = df[
        df["Persona"] == "Champions"
    ]

    regular = df[
        df["Persona"] == "Regular Customers"
    ]

    promising = df[
        df["Persona"] == "New / Promising"
    ]

    inactive = df[
        df["Persona"] == "Inactive / Lost"
    ]


    col1, col2 = st.columns(2)


    with col1:

        persona_badge(
            "💎 CHAMPIONS",
            "badge-champion"
        )

        st.subheader(
            f"{len(champions):,} high-value customers"
        )

        st.metric(
            "Average Spending",
            f"£{champions['Monetary'].mean():,.0f}"
        )

        st.caption(
            f"Average Frequency: "
            f"{champions['Frequency'].mean():.1f} orders"
        )


    with col2:

        persona_badge(
            "❤️ REGULAR CUSTOMERS",
            "badge-regular"
        )

        st.subheader(
            f"{len(regular):,} repeat customers"
        )

        st.metric(
            "Average Spending",
            f"£{regular['Monetary'].mean():,.0f}"
        )

        st.caption(
            f"Average Frequency: "
            f"{regular['Frequency'].mean():.1f} orders"
        )


    st.write("")


    col1, col2 = st.columns(2)


    with col1:

        persona_badge(
            "🌱 NEW / PROMISING",
            "badge-promising"
        )

        st.subheader(
            f"{len(promising):,} growth opportunities"
        )

        st.metric(
            "Average Spending",
            f"£{promising['Monetary'].mean():,.0f}"
        )

        st.caption(
            f"Average Recency: "
            f"{promising['Recency'].mean():.0f} days"
        )


    with col2:

        persona_badge(
            "💤 INACTIVE / LOST",
            "badge-inactive"
        )

        st.subheader(
            f"{len(inactive):,} reactivation opportunities"
        )

        st.metric(
            "Average Spending",
            f"£{inactive['Monetary'].mean():,.0f}"
        )

        st.caption(
            f"Average Recency: "
            f"{inactive['Recency'].mean():.0f} days"
        )


    st.divider()


    inactive_percentage = (
        len(inactive)
        / total_customers
        * 100
    )


    section_label(
        "KEY BUSINESS INSIGHT"
    )

    st.subheader(
        "Customer retention is a major opportunity"
    )

    st.info(
        f"""
**{inactive_percentage:.1f}% of customers belong to the
Inactive / Lost segment.**

Targeted re-engagement campaigns could help recover part
of this customer base, while Champions should receive
retention-focused experiences.
        """
    )


# ============================================================
# PAGE 2: RFM ANALYSIS
# ============================================================

elif page == "📊 RFM Analysis":

    hero(
        "BEHAVIORAL ANALYTICS",

        "Understand customer behaviour.",

        "Explore Recency, Frequency and Monetary value "
        "to understand customer purchasing behaviour "
        "before segmentation."
    )


    section_label(
        "RFM FRAMEWORK"
    )

    st.subheader(
        "Three dimensions of customer value"
    )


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


    section_label(
        "FEATURE EXPLORER"
    )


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

    fig = style_chart(
        fig
    )

    st.plotly_chart(
        fig,
        width="stretch"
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

    box_fig = style_chart(
        box_fig
    )

    st.plotly_chart(
        box_fig,
        width="stretch"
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
        width="stretch"
    )


# ============================================================
# PAGE 3: CUSTOMER SEGMENTATION
# ============================================================

elif page == "🤖 Customer Segmentation":

    hero(
        "MACHINE LEARNING SEGMENTATION",

        "Discover behavioral customer groups.",

        "K-Means clustering identifies customers with "
        "similar Recency, Frequency and Monetary behaviour "
        "and transforms thousands of customers into "
        "meaningful segments."
    )


    section_label(
        "MODEL OVERVIEW"
    )

    st.subheader(
        "Customer segmentation model"
    )


    col1, col2, col3 = st.columns(3)


    col1.metric(
        "🤖 Algorithm",
        "K-Means"
    )

    col2.metric(
        "🎯 Clusters",
        total_segments
    )

    col3.metric(
        "🧠 Learning Type",
        "Unsupervised"
    )


    st.divider()


    section_label(
        "CLUSTER VISUALIZATION"
    )


    # --------------------------------------------------------
    # FREQUENCY VS MONETARY
    # --------------------------------------------------------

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


    # Make scatter points easier to see
    fig.update_traces(
        marker=dict(
            size=8,
            opacity=0.80,
            line=dict(
                width=0.8,
                color="white"
            )
        )
    )


    fig = style_chart(
        fig
    )


    # Cleaner logarithmic Frequency labels
    fig.update_xaxes(
        tickvals=[
            1,
            2,
            5,
            10,
            20,
            50,
            100,
            200
        ],

        ticktext=[
            "1",
            "2",
            "5",
            "10",
            "20",
            "50",
            "100",
            "200"
        ]
    )


    # Cleaner Monetary labels
    fig.update_yaxes(
        tickvals=[
            100,
            500,
            1000,
            5000,
            10000,
            50000
        ],

        ticktext=[
            "£100",
            "£500",
            "£1K",
            "£5K",
            "£10K",
            "£50K"
        ]
    )


    st.plotly_chart(
        fig,
        width="stretch"
    )


    # --------------------------------------------------------
    # RECENCY VS FREQUENCY
    # --------------------------------------------------------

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


    fig2.update_traces(
        marker=dict(
            size=8,
            opacity=0.80,
            line=dict(
                width=0.8,
                color="white"
            )
        )
    )


    fig2 = style_chart(
        fig2
    )


    st.plotly_chart(
        fig2,
        width="stretch"
    )


    # --------------------------------------------------------
    # CLUSTER SUMMARY
    # --------------------------------------------------------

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
        width="stretch",
        hide_index=True
    )


# ============================================================
# PAGE 4: MODEL INSIGHTS
# ============================================================

elif page == "📈 Model Insights":

    hero(
        "MODEL TRANSPARENCY",

        "How does the model work?",

        "Explore the machine learning pipeline, preprocessing "
        "decisions, cluster evaluation and reasoning behind "
        "the final customer segmentation model."
    )


    section_label(
        "MODEL SUMMARY"
    )


    st.subheader(
        "Segmentation at a glance"
    )


    col1, col2, col3, col4 = st.columns(4)


    col1.metric(
        "🤖 Algorithm",
        "K-Means"
    )

    col2.metric(
        "🎯 Final K",
        "4"
    )

    col3.metric(
        "📊 Features",
        "3 RFM"
    )

    col4.metric(
        "🧠 Learning",
        "Unsupervised"
    )


    st.divider()


    # --------------------------------------------------------
    # PIPELINE
    # --------------------------------------------------------

    section_label(
        "MACHINE LEARNING PIPELINE"
    )

    st.subheader(
        "From transactions to personas"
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

- **Recency**
- **Frequency**
- **Monetary**

↓

### 4. Log Transformation

`log(1 + x)` reduces skewness and limits the
influence of extreme values.

↓

### 5. StandardScaler

Features are placed on comparable scales.

↓

### 6. K-Means Clustering

Customers are grouped by behavioral similarity.

↓

### 7. Persona Discovery

Clusters are interpreted as actionable
customer personas.
        """
    )


    st.divider()


    # --------------------------------------------------------
    # MODEL EVALUATION
    # --------------------------------------------------------

    section_label(
        "MODEL EVALUATION"
    )

    st.subheader(
        "How was K selected?"
    )

    st.caption(
        "Multiple values of K were evaluated using "
        "both inertia and Silhouette Score."
    )


    col1, col2 = st.columns(2)


    # --------------------------------------------------------
    # ELBOW METHOD
    # --------------------------------------------------------

    with col1:

        elbow_fig = px.line(
            evaluation_df,
            x="K",
            y="Inertia",
            markers=True,
            title="Elbow Method"
        )


        # THICKER / BRIGHTER DATA LINE
        elbow_fig.update_traces(

            line=dict(
                width=4
            ),

            marker=dict(
                size=10,
                line=dict(
                    width=2,
                    color="white"
                )
            )
        )


        elbow_fig = style_chart(
            elbow_fig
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
            width="stretch"
        )


    # --------------------------------------------------------
    # SILHOUETTE SCORE
    # --------------------------------------------------------

    with col2:

        silhouette_fig = px.line(
            evaluation_df,
            x="K",
            y="SilhouetteScore",
            markers=True,
            title="Silhouette Score"
        )


        # THICKER / BRIGHTER DATA LINE
        silhouette_fig.update_traces(

            line=dict(
                width=4
            ),

            marker=dict(
                size=10,
                line=dict(
                    width=2,
                    color="white"
                )
            )
        )


        silhouette_fig = style_chart(
            silhouette_fig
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
            width="stretch"
        )


    # --------------------------------------------------------
    # EVALUATION TABLE
    # --------------------------------------------------------

    display_evaluation = (
        evaluation_df.copy()
    )


    display_evaluation[
        "Inertia"
    ] = display_evaluation[
        "Inertia"
    ].round(2)


    display_evaluation[
        "SilhouetteScore"
    ] = display_evaluation[
        "SilhouetteScore"
    ].round(4)


    st.dataframe(
        display_evaluation,
        width="stretch",
        hide_index=True
    )


    # --------------------------------------------------------
    # FINAL MODEL
    # --------------------------------------------------------

    selected_result = evaluation_df[
        evaluation_df["K"] == 4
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
            "Final Model Selection"
        )


        col1, col2, col3 = st.columns(3)


        col1.metric(
            "Selected K",
            "4"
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

The final segmentation balances statistical cluster
quality with meaningful business interpretation.
            """
        )


# ============================================================
# PAGE 5: CUSTOMER PERSONAS
# ============================================================

elif page == "👥 Customer Personas":

    hero(
        "PERSONA DISCOVERY",

        "From clusters to customers.",

        "Translate numerical K-Means clusters into meaningful "
        "customer personas that businesses can understand "
        "and act on."
    )


    section_label(
        "CUSTOMER PORTFOLIO"
    )


    st.subheader(
        "Four behavioral personas"
    )


    champions = df[
        df["Persona"] == "Champions"
    ]

    regular = df[
        df["Persona"] == "Regular Customers"
    ]

    promising = df[
        df["Persona"] == "New / Promising"
    ]

    inactive = df[
        df["Persona"] == "Inactive / Lost"
    ]


    col1, col2, col3, col4 = st.columns(4)


    col1.metric(
        "💎 Champions",
        f"{len(champions):,}",
        f"{len(champions) / total_customers * 100:.1f}%"
    )

    col2.metric(
        "❤️ Regular",
        f"{len(regular):,}",
        f"{len(regular) / total_customers * 100:.1f}%"
    )

    col3.metric(
        "🌱 Promising",
        f"{len(promising):,}",
        f"{len(promising) / total_customers * 100:.1f}%"
    )

    col4.metric(
        "💤 Inactive",
        f"{len(inactive):,}",
        f"{len(inactive) / total_customers * 100:.1f}%"
    )


    st.divider()


    persona_sections = [

        (
            "Champions",
            "💎 CHAMPIONS",
            "badge-champion",
            "Your highest-value customers"
        ),

        (
            "Regular Customers",
            "❤️ REGULAR CUSTOMERS",
            "badge-regular",
            "The foundation of repeat business"
        ),

        (
            "New / Promising",
            "🌱 NEW / PROMISING",
            "badge-promising",
            "Customers with growth potential"
        ),

        (
            "Inactive / Lost",
            "💤 INACTIVE / LOST",
            "badge-inactive",
            "Your biggest reactivation opportunity"
        )
    ]


    for (
        persona_name,
        badge_text,
        badge_class,
        headline
    ) in persona_sections:


        persona_df = df[
            df["Persona"] == persona_name
        ]


        info = persona_info[
            persona_name
        ]


        persona_badge(
            badge_text,
            badge_class
        )


        st.subheader(
            headline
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
            f"{persona_df['Frequency'].mean():.1f}"
        )

        col4.metric(
            "Avg. Spending",
            f"£{persona_df['Monetary'].mean():,.0f}"
        )


        st.markdown(
            "**Recommended Strategy**"
        )


        for action in info[
            "strategy"
        ]:

            st.write(
                f"→ {action}"
            )


        st.divider()


# ============================================================
# PAGE 6: CUSTOMER ANALYZER
# ============================================================

elif page == "🔎 Customer Analyzer":

    hero(
        "CUSTOMER 360",

        "Understand every customer.",

        "Explore an existing customer's purchasing behaviour, "
        "RFM profile, discovered persona and recommended "
        "marketing strategy."
    )


    section_label(
        "CUSTOMER LOOKUP"
    )


    st.subheader(
        "Select a customer"
    )


    customer_ids = sorted(
        df["CustomerID"]
        .dropna()
        .unique()
    )


    customer_id = st.selectbox(
        "Customer ID",
        customer_ids,
        format_func=lambda x: (
            f"Customer #{int(x)}"
        )
    )


    customer = df[
        df["CustomerID"] == customer_id
    ].iloc[0]


    persona = customer[
        "Persona"
    ]

    cluster = int(
        customer[
            "Cluster"
        ]
    )


    info = persona_info.get(
        persona
    )


    if persona == "Champions":

        persona_badge(
            "💎 HIGH VALUE",
            "badge-champion"
        )


    elif persona == "Regular Customers":

        persona_badge(
            "❤️ ESTABLISHED CUSTOMER",
            "badge-regular"
        )


    elif persona == "New / Promising":

        persona_badge(
            "🌱 GROWTH POTENTIAL",
            "badge-promising"
        )


    else:

        persona_badge(
            "💤 REACTIVATION",
            "badge-inactive"
        )


    st.subheader(
        f"Customer #{int(customer_id)}"
    )


    st.write(
        f"**{info['emoji'] if info else '👤'} "
        f"{persona} • Cluster {cluster}**"
    )


    section_label(
        "RFM PROFILE"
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
        "💰 Customer Value",
        f"£{customer['Monetary']:,.2f}"
    )


    if info:

        st.divider()


        col1, col2 = st.columns(2)


        with col1:

            section_label(
                "CUSTOMER INSIGHT"
            )

            st.subheader(
                "What does this profile mean?"
            )

            st.write(
                info["description"]
            )

            for characteristic in info[
                "characteristics"
            ]:

                st.write(
                    f"✓ {characteristic}"
                )


        with col2:

            section_label(
                "NEXT BEST ACTION"
            )

            st.subheader(
                "Recommended strategy"
            )

            for action in info[
                "strategy"
            ]:

                st.write(
                    f"→ {action}"
                )
# ============================================================
# PAGE 7: PREDICT CUSTOMER
# ============================================================

elif page == "🎯 Predict Customer":

    hero(
        "LIVE MACHINE LEARNING",
        "Predict a customer's segment.",
        "Enter customer purchasing behaviour below. "
        "The trained K-Means model will process the RFM "
        "values and assign the customer to a learned segment."
    )


    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "🤖 Model",
        "K-Means"
    )

    col2.metric(
        "🎯 Segments",
        "4"
    )

    col3.metric(
        "⚡ Status",
        "Ready"
    )


    st.divider()


    # --------------------------------------------------------
    # CUSTOMER INPUT
    # --------------------------------------------------------

    section_label(
        "CUSTOMER INPUT"
    )

    st.subheader(
        "Enter RFM behaviour"
    )

    st.caption(
        "Enter a valid purchasing profile. "
        "The customer must have at least one completed "
        "order and positive spending."
    )


    # --------------------------------------------------------
    # INPUT FIELDS
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)


    # RECENCY
    with col1:

        recency = st.number_input(
            "📅 Recency (Days)",
            min_value=0,
            max_value=1000,
            value=30,
            step=1,
            help=(
                "Number of days since the customer's "
                "most recent purchase."
            ),
            key="predict_recency"
        )


    # FREQUENCY
    with col2:

        frequency = st.number_input(
            "🛍️ Frequency (Orders)",
            min_value=0,
            max_value=1000,
            value=5,
            step=1,
            help=(
                "Number of completed unique orders. "
                "At least 1 order is required for prediction."
            ),
            key="predict_frequency"
        )


    # MONETARY
    with col3:

        monetary = st.number_input(
            "💰 Monetary Value (£)",
            min_value=0.0,
            max_value=1000000.0,
            value=1000.0,
            step=100.0,
            help=(
                "Total customer spending. "
                "The value must be greater than £0."
            ),
            key="predict_monetary"
        )


    st.write("")


    # --------------------------------------------------------
    # ANALYZE BUTTON
    # --------------------------------------------------------

    analyze = st.button(
        "✦ Analyze Customer",
        type="primary",
        width="stretch"
    )


    # --------------------------------------------------------
    # VALIDATION + PREDICTION
    # --------------------------------------------------------

    if analyze:

        # ----------------------------------------------------
        # INVALID: BOTH FREQUENCY AND MONETARY ARE ZERO
        # ----------------------------------------------------

        if frequency == 0 and monetary == 0:

            st.error(
                "⚠️ Invalid customer profile. "
                "Frequency must be at least 1 order and "
                "Monetary value must be greater than £0."
            )


        # ----------------------------------------------------
        # INVALID FREQUENCY
        # ----------------------------------------------------

        elif frequency < 1:

            st.error(
                "⚠️ Invalid Frequency. "
                "The customer must have at least "
                "1 completed order."
            )


        # ----------------------------------------------------
        # INVALID MONETARY VALUE
        # ----------------------------------------------------

        elif monetary <= 0:

            st.error(
                "⚠️ Invalid Monetary Value. "
                "Customer spending must be greater than £0."
            )


        # ----------------------------------------------------
        # INVALID RECENCY
        # ----------------------------------------------------

        elif recency < 0:

            st.error(
                "⚠️ Invalid Recency. "
                "Recency cannot be negative."
            )


        # ----------------------------------------------------
        # VALID INPUT → RUN ML MODEL
        # ----------------------------------------------------

        else:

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


                # ------------------------------------------------
                # PREDICTION RESULT
                # ------------------------------------------------

                st.divider()

                section_label(
                    "PREDICTION RESULT"
                )


                # ------------------------------------------------
                # PERSONA BADGE
                # ------------------------------------------------

                if persona == "Champions":

                    persona_badge(
                        "RETENTION PRIORITY",
                        "badge-champion"
                    )


                elif persona == "Regular Customers":

                    persona_badge(
                        "GROWTH OPPORTUNITY",
                        "badge-regular"
                    )


                elif persona == "New / Promising":

                    persona_badge(
                        "NURTURE CUSTOMER",
                        "badge-promising"
                    )


                else:

                    persona_badge(
                        "REACTIVATION OPPORTUNITY",
                        "badge-inactive"
                    )


                # ------------------------------------------------
                # PERSONA NAME
                # ------------------------------------------------

                st.header(
                    f"{info['emoji'] if info else '👤'} "
                    f"{persona}"
                )


                st.caption(
                    f"Predicted Cluster {cluster}"
                )


                # ------------------------------------------------
                # RFM PROFILE USED FOR PREDICTION
                # ------------------------------------------------

                col1, col2, col3 = st.columns(3)


                col1.metric(
                    "📅 Recency",
                    f"{recency} days"
                )


                col2.metric(
                    "🛍️ Frequency",
                    f"{frequency} orders"
                )


                col3.metric(
                    "💰 Monetary",
                    f"£{monetary:,.2f}"
                )


                # ------------------------------------------------
                # PERSONA INFORMATION
                # ------------------------------------------------

                if info:

                    st.divider()


                    insight_col, action_col = st.columns(2)


                    # --------------------------------------------
                    # CUSTOMER INSIGHT
                    # --------------------------------------------

                    with insight_col:

                        section_label(
                            "CUSTOMER INSIGHT"
                        )

                        st.subheader(
                            "What does this mean?"
                        )


                        st.write(
                            info["description"]
                        )


                        st.markdown(
                            "**Typical segment characteristics**"
                        )


                        for characteristic in info[
                            "characteristics"
                        ]:

                            st.write(
                                f"✓ {characteristic}"
                            )


                    # --------------------------------------------
                    # MARKETING STRATEGY
                    # --------------------------------------------

                    with action_col:

                        section_label(
                            "NEXT BEST ACTION"
                        )

                        st.subheader(
                            "Recommended strategy"
                        )


                        for action in info[
                            "strategy"
                        ]:

                            st.write(
                                f"→ {action}"
                            )


                    # ------------------------------------------------
                    # TECHNICAL EXPLANATION
                    # ------------------------------------------------

                    st.divider()


                    with st.expander(
                        "🧠 How was this prediction generated?"
                    ):

                        st.markdown(
                            f"""
### Customer Input

- **Recency:** {recency} days
- **Frequency:** {frequency} orders
- **Monetary:** £{monetary:,.2f}

---

### Machine Learning Pipeline

**1. RFM Input**

Recency, Frequency and Monetary values are collected.

↓

**2. Log Transformation**

`log(1 + x)` is applied to reduce skewness and the
influence of extreme values.

↓

**3. StandardScaler**

The saved StandardScaler transforms the new customer's
features using the same scaling learned during training.

↓

**4. K-Means Model**

The transformed customer profile is passed to the
saved K-Means model.

↓

**5. Nearest Centroid**

K-Means compares the customer with the four learned
cluster centroids.

↓

**6. Cluster Assignment**

The customer is assigned to:

**Cluster {cluster}**

↓

**7. Customer Persona**

The cluster is interpreted as:

### {info['emoji'] if info else '👤'} {persona}

The prediction therefore uses exactly the same
preprocessing pipeline that was used when the
K-Means model was trained.
                            """
                        )


            # ----------------------------------------------------
            # PREDICTION ERROR
            # ----------------------------------------------------

            except Exception as error:

                st.error(
                    f"Unable to analyze customer: {error}"
                )
# ============================================================
# PAGE 8: MARKETING STRATEGY
# ============================================================

elif page == "💡 Marketing Strategy":

    hero(
        "ACTIONABLE INTELLIGENCE",

        "Turn customer insights into action.",

        "Transform customer segments into targeted marketing "
        "strategies designed to improve retention, repeat "
        "purchasing and customer value."
    )


    section_label(
        "CAMPAIGN PLANNER"
    )


    st.subheader(
        "Choose a customer segment"
    )


    selected_persona = st.selectbox(
        "Customer Persona",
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


    if selected_persona == "Champions":

        persona_badge(
            "💎 RETAIN & REWARD",
            "badge-champion"
        )


    elif selected_persona == "Regular Customers":

        persona_badge(
            "❤️ GROW CUSTOMER VALUE",
            "badge-regular"
        )


    elif selected_persona == "New / Promising":

        persona_badge(
            "🌱 BUILD LOYALTY",
            "badge-promising"
        )


    else:

        persona_badge(
            "💤 REACTIVATE",
            "badge-inactive"
        )


    st.header(
        f"{info['emoji']} "
        f"{selected_persona}"
    )


    st.write(
        info["description"]
    )


    section_label(
        "SEGMENT PROFILE"
    )


    col1, col2, col3, col4 = st.columns(4)


    segment_customers = len(
        persona_df
    )


    segment_percentage = (
        segment_customers
        / total_customers
        * 100
    )


    col1.metric(
        "👥 Customers",
        f"{segment_customers:,}",
        f"{segment_percentage:.1f}% of base"
    )

    col2.metric(
        "📅 Avg. Recency",
        f"{persona_df['Recency'].mean():.1f} days"
    )

    col3.metric(
        "🛍️ Avg. Frequency",
        f"{persona_df['Frequency'].mean():.1f}"
    )

    col4.metric(
        "💰 Avg. Spending",
        f"£{persona_df['Monetary'].mean():,.0f}"
    )


    st.divider()


    col1, col2 = st.columns(
        [1.1, 1]
    )


    with col1:

        section_label(
            "CAMPAIGN RECOMMENDATIONS"
        )

        st.subheader(
            "Recommended actions"
        )

        for number, action in enumerate(
            info["strategy"],
            start=1
        ):

            st.write(
                f"**{number}.** {action}"
            )


    with col2:

        section_label(
            "BUSINESS OBJECTIVE"
        )


        if selected_persona == "Champions":

            st.success(
                """
### Retain & Reward

Protect high-value customer relationships through
recognition, exclusivity, personalization and loyalty.
                """
            )


        elif selected_persona == "Regular Customers":

            st.info(
                """
### Grow Customer Value

Increase purchase frequency and encourage relevant
cross-selling to move customers toward Champion status.
                """
            )


        elif selected_persona == "New / Promising":

            st.info(
                """
### Build Loyalty

Encourage the next purchase through onboarding,
recommendations and carefully targeted incentives.
                """
            )


        else:

            st.warning(
                """
### Reactivate

Use targeted win-back communication and relevant
incentives to re-engage inactive customers.
                """
            )


    st.divider()


    section_label(
        "BUSINESS IMPACT"
    )


    st.subheader(
        "Segment spending contribution"
    )


    segment_revenue = persona_df[
        "Monetary"
    ].sum()


    revenue_percentage = (
        segment_revenue
        / total_revenue
        * 100
    )


    col1, col2, col3 = st.columns(3)


    col1.metric(
        "💰 Segment Spending",
        f"£{segment_revenue:,.0f}"
    )

    col2.metric(
        "📊 Share of Spending",
        f"{revenue_percentage:.1f}%"
    )

    col3.metric(
        "👥 Customer Share",
        f"{segment_percentage:.1f}%"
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