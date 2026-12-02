# 🛒 E-Commerce Customer Segmentation & Persona Discovery

An end-to-end Machine Learning project that analyzes e-commerce customer purchasing behaviour using **RFM Analysis** and **K-Means Clustering** to discover meaningful customer segments and generate actionable marketing strategies.

The project includes an interactive **Streamlit dashboard**, customer-level analysis, persona discovery, model evaluation, and live customer segment prediction.

---

## 🎯 Business Problem

E-commerce businesses serve customers with very different purchasing behaviours.

Some customers:

- Purchase frequently
- Spend large amounts
- Have purchased recently

while others:

- Purchase only occasionally
- Spend relatively little
- Have been inactive for long periods

Using the same marketing strategy for every customer can therefore be inefficient.

This project identifies groups of customers with similar purchasing behaviour so that businesses can develop more targeted marketing strategies.

---

## 💡 Solution

The project uses **RFM Analysis** to represent customer behaviour using three features:

### 📅 Recency

Number of days since the customer's most recent purchase.

Lower Recency indicates a more recently active customer.

### 🛍️ Frequency

Number of unique orders placed by the customer.

Higher Frequency indicates greater repeat purchasing behaviour.

### 💰 Monetary

Total amount spent by the customer.

Higher Monetary values indicate greater customer spending.

These features are processed and supplied to a **K-Means clustering model** to discover customer segments.

---

## 🔄 Machine Learning Pipeline

```text
Raw E-Commerce Transactions
            ↓
       Data Cleaning
            ↓
     Feature Engineering
            ↓
       RFM Analysis
            ↓
    Log Transformation
            ↓
      StandardScaler
            ↓
       Elbow Method
            ↓
     Silhouette Analysis
            ↓
    K-Means Clustering
            ↓
    Customer Segments
            ↓
     Persona Discovery
            ↓
 Marketing Recommendations
            ↓
    Streamlit Dashboard