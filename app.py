import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
import io
import os

warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVC
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score, silhouette_score
)
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from mlxtend.frequent_patterns import apriori, association_rules
    HAS_MLXTEND = True
except ImportError:
    HAS_MLXTEND = False

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Ishanaa Analytics",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
.block-container { padding-top: 2rem; }
.insight-box {
    background: linear-gradient(135deg, #f4ece6, #fdf5ef);
    border-left: 3px solid #c25e3a;
    padding: 16px 20px;
    border-radius: 0 10px 10px 0;
    margin: 16px 0;
}
.insight-box strong { color: #c25e3a; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; }
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e8e2dc;
    border-radius: 12px;
    padding: 16px;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATA LOADING
# ============================================================
@st.cache_data
def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    raw = pd.read_csv(os.path.join(base, 'data', 'ishanaa_survey_raw.csv'))
    enc = pd.read_csv(os.path.join(base, 'data', 'ishanaa_survey_encoded.csv'))
    ddict = pd.read_csv(os.path.join(base, 'data', 'ishanaa_data_dictionary.csv'))
    return raw, enc, ddict

df_raw, df_enc, df_dict = load_data()

# ============================================================
# HELPERS
# ============================================================
def insight_box(title, text):
    st.markdown(f'<div class="insight-box"><strong>{title}</strong><br>{text}</div>', unsafe_allow_html=True)

def expand_multi_col(series, sep='; '):
    all_items = []
    for val in series.dropna():
        items = [v.strip() for v in str(val).split(sep) if v.strip()]
        all_items.extend(items)
    if not all_items:
        return pd.Series(dtype=int)
    return pd.Series(all_items).value_counts()

def get_feature_cols():
    exclude = {'respondent_id', 'persona', 'purchase_intent_ordinal',
               'purchase_intent_binary', 'spend_per_kurti_ordinal',
               'spend_per_kurti_midpoint_AED', 'cluster'}
    cols = [c for c in df_enc.columns if c not in exclude]
    return cols

@st.cache_data
def get_feature_matrix():
    cols = get_feature_cols()
    X = df_enc[cols].copy()
    for col in X.columns:
        if X[col].dtype == 'object':
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
        X[col] = pd.to_numeric(X[col], errors='coerce')
    imp = SimpleImputer(strategy='median')
    X_imp = pd.DataFrame(imp.fit_transform(X), columns=cols, index=X.index)
    return X_imp, cols

@st.cache_data
def get_clf_data():
    X_imp, cols = get_feature_matrix()
    y = df_enc['purchase_intent_binary'].copy()
    mask = y.notna()
    X_out = X_imp.loc[mask].reset_index(drop=True)
    y_out = y[mask].astype(int).reset_index(drop=True)
    return X_out, y_out, cols

@st.cache_data
def get_reg_data():
    X_imp, cols = get_feature_matrix()
    y = df_enc['spend_per_kurti_midpoint_AED'].copy()
    mask = y.notna()
    X_out = X_imp.loc[mask].reset_index(drop=True)
    y_out = y[mask].reset_index(drop=True)
    return X_out, y_out, cols

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 👗 **Ishanaa Analytics**")
    st.markdown("*Data-Driven Decision Making*")
    st.markdown("---")
    page = st.radio("Navigate", [
        "📊 Descriptive Analysis",
        "🔍 Diagnostic Analysis",
        "🔮 Predictive Analysis",
        "💡 Prescriptive Analysis",
        "🆕 New Customer Predictor",
        "ℹ️ Data Dictionary"
    ], index=0)
    st.markdown("---")
    st.caption(f"Dataset: {len(df_raw):,} respondents")
    st.caption(f"Encoded features: {df_enc.shape[1]} columns")
    st.caption("UAE Market · March 2026")

# ================================================================
#  PAGE 1: DESCRIPTIVE
# ================================================================
if page == "📊 Descriptive Analysis":
    st.title("📊 Descriptive Analytics")
    st.markdown("*What does our potential UAE market look like?*")

    # KPIs
    total = len(df_raw)
    valid_intent = df_enc['purchase_intent_binary'].dropna()
    interested_pct = (valid_intent.mean() * 100) if len(valid_intent) > 0 else 0
    avg_spend = df_enc['spend_per_kurti_midpoint_AED'].mean()
    pack_series = expand_multi_col(df_raw['Q19_Pack_Interest'])
    top_pack = pack_series.index[0] if len(pack_series) > 0 else "N/A"
    top_pack_display = (top_pack[:28] + "...") if len(str(top_pack)) > 28 else top_pack

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Respondents", f"{total:,}")
    c2.metric("Interested (%)", f"{interested_pct:.1f}%")
    c3.metric("Avg Spend / Kurti", f"{avg_spend:.0f} AED")
    c4.metric("Top Pack Interest", top_pack_display)

    st.markdown("---")

    # Demographics
    st.subheader("1.1 — Demographic Profile")
    dc1, dc2 = st.columns(2)

    with dc1:
        age_order = ["Under 18", "18-22", "23-27", "28-34", "35 and above"]
        age_counts = df_raw['Q1_Age'].value_counts().reindex(age_order).dropna()
        fig = px.bar(x=age_counts.index, y=age_counts.values,
                     color_discrete_sequence=['#c25e3a'],
                     labels={'x': 'Age Group', 'y': 'Count'}, title="Age Distribution")
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with dc2:
        occ_counts = df_raw['Q2_Occupation'].value_counts()
        fig = px.pie(values=occ_counts.values, names=occ_counts.index,
                     title="Occupation Breakdown",
                     color_discrete_sequence=px.colors.qualitative.Set2, hole=0.4)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    dc3, dc4 = st.columns(2)
    with dc3:
        inc_order = ["No personal income", "Under 3,000 AED", "3,000-7,000 AED",
                     "7,001-12,000 AED", "12,001-20,000 AED", "Above 20,000 AED"]
        inc_counts = df_raw['Q4_Income'].value_counts().reindex(inc_order).dropna()
        fig = px.bar(x=inc_counts.index, y=inc_counts.values,
                     color_discrete_sequence=['#3a6b8c'],
                     labels={'x': 'Income Band', 'y': 'Count'}, title="Income Distribution (AED)")
        fig.update_layout(height=350, showlegend=False, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    with dc4:
        eth_counts = df_raw['Q3_Ethnicity'].value_counts()
        fig = px.pie(values=eth_counts.values, names=eth_counts.index,
                     title="Ethnic Background",
                     color_discrete_sequence=px.colors.qualitative.Pastel, hole=0.4)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Shopping Behavior
    st.subheader("1.2 — Shopping Behavior")
    sb1, sb2 = st.columns(2)

    with sb1:
        spend_order = ["Under 30 AED", "30-60 AED", "61-100 AED",
                       "101-150 AED", "151-250 AED", "Above 250 AED"]
        spend_counts = df_raw['Q9_Spend_Per_Kurti'].value_counts().reindex(spend_order).dropna()
        fig = px.bar(x=spend_counts.index, y=spend_counts.values,
                     color_discrete_sequence=['#3a7d5c'],
                     labels={'x': 'Spend Band', 'y': 'Count'}, title="Spend Per Kurti (AED)")
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with sb2:
        brand_counts = expand_multi_col(df_raw['Q7_Current_Brands']).head(10)
        if len(brand_counts) > 0:
            fig = px.barh(x=brand_counts.values, y=brand_counts.index,
                          color_discrete_sequence=['#7a5195'],
                          labels={'x': 'Selections', 'y': ''}, title="Current Brand Landscape")
            fig.update_layout(height=350, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Product Preferences
    st.subheader("1.3 — Product Preference Popularity")
    pp1, pp2, pp3 = st.columns(3)

    with pp1:
        sc = expand_multi_col(df_raw['Q11_Style_Preference'])
        if len(sc) > 0:
            fig = px.barh(x=sc.values, y=sc.index, color_discrete_sequence=['#c25e3a'],
                          labels={'x': 'Selections', 'y': ''}, title="Styles")
            fig.update_layout(height=400, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

    with pp2:
        fc = expand_multi_col(df_raw['Q12_Fabric_Preference'])
        if len(fc) > 0:
            fig = px.barh(x=fc.values, y=fc.index, color_discrete_sequence=['#3a6b8c'],
                          labels={'x': 'Selections', 'y': ''}, title="Fabrics")
            fig.update_layout(height=400, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

    with pp3:
        cc = expand_multi_col(df_raw['Q13_Color_Preference'])
        if len(cc) > 0:
            fig = px.barh(x=cc.values, y=cc.index, color_discrete_sequence=['#3a7d5c'],
                          labels={'x': 'Selections', 'y': ''}, title="Colors")
            fig.update_layout(height=400, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Purchase Intent & Pain Points
    st.subheader("1.4 — Purchase Intent & Pain Points")
    pi1, pi2 = st.columns(2)

    with pi1:
        io = ["Definitely would buy", "Probably would buy", "Might or might not",
              "Probably would not", "Definitely would not"]
        ic = df_raw['Q25_Purchase_Intent'].value_counts().reindex(io).dropna()
        colors_map = {'Definitely would buy': '#3a7d5c', 'Probably would buy': '#5aa87a',
                      'Might or might not': '#b8943e', 'Probably would not': '#e07050',
                      'Definitely would not': '#c0392b'}
        fig = px.bar(x=ic.values, y=ic.index, orientation='h',
                     color=ic.index, color_discrete_map=colors_map,
                     labels={'x': 'Count', 'y': ''}, title="Purchase Intent (Q25)")
        fig.update_layout(height=350, showlegend=False, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    with pi2:
        pc = expand_multi_col(df_raw['Q23_Pain_Points']).head(9)
        if len(pc) > 0:
            fig = px.barh(x=pc.values, y=pc.index, color_discrete_sequence=['#c0392b'],
                          labels={'x': 'Selections', 'y': ''}, title="Top Pain Points")
            fig.update_layout(height=350, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

    # Pack Interest
    st.subheader("1.5 — Pack Interest")
    if len(pack_series) > 0:
        fig = px.bar(x=pack_series.index, y=pack_series.values,
                     color_discrete_sequence=['#7a5195'],
                     labels={'x': 'Pack', 'y': 'Selections'}, title="Ishanaa Pack Interest")
        fig.update_layout(height=380, xaxis_tickangle=-15)
        st.plotly_chart(fig, use_container_width=True)

    insight_box("So What?",
                f"The top pack is <b>{top_pack}</b>. {interested_pct:.0f}% of respondents show purchase interest, validating market opportunity in the UAE.")


# ================================================================
#  PAGE 2: DIAGNOSTIC
# ================================================================
elif page == "🔍 Diagnostic Analysis":
    st.title("🔍 Diagnostic Analytics")
    st.markdown("*Why do certain customers want to buy — and others don't?*")

    tab1, tab2, tab3 = st.tabs(["🧩 Clustering", "🔗 Association Rules", "📈 Correlations"])

    with tab1:
        st.subheader("2.1 — Customer Persona Discovery (K-Means)")

        X_clust, feat_cols = get_feature_matrix()
        scaler_cl = StandardScaler()
        X_scaled = scaler_cl.fit_transform(X_clust)

        # Elbow + Silhouette
        st.markdown("**Optimal K Selection**")
        el1, el2 = st.columns(2)
        K_range = range(2, 9)
        inertias = []
        sil_scores = []

        for k in K_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
            labs = km.fit_predict(X_scaled)
            inertias.append(km.inertia_)
            sil_scores.append(silhouette_score(X_scaled, labs, sample_size=min(800, len(X_scaled))))

        with el1:
            fig = px.line(x=list(K_range), y=inertias, markers=True,
                          labels={'x': 'K', 'y': 'Inertia'}, title="Elbow Method")
            fig.update_traces(line_color='#c25e3a')
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

        with el2:
            fig = px.line(x=list(K_range), y=sil_scores, markers=True,
                          labels={'x': 'K', 'y': 'Silhouette Score'}, title="Silhouette Scores")
            fig.update_traces(line_color='#3a7d5c')
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

        optimal_k = list(K_range)[int(np.argmax(sil_scores))]
        k_choice = st.slider("Select number of clusters", 2, 8, optimal_k)

        km_final = KMeans(n_clusters=k_choice, random_state=42, n_init=10, max_iter=300)
        cluster_labels = km_final.fit_predict(X_scaled)

        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_scaled)

        fig = px.scatter(x=X_pca[:, 0], y=X_pca[:, 1],
                         color=[str(c) for c in cluster_labels],
                         labels={'x': 'PC1', 'y': 'PC2', 'color': 'Cluster'},
                         title=f"K-Means (k={k_choice}) — PCA Projection",
                         color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

        sil_final = silhouette_score(X_scaled, cluster_labels, sample_size=min(800, len(X_scaled)))
        st.info(f"**Silhouette Score: {sil_final:.3f}** — Values > 0.25 indicate meaningful cluster separation.")

        # Cluster Profiles
        st.markdown("**Cluster Profiles**")
        df_enc_temp = df_enc.copy()
        df_enc_temp['cluster'] = cluster_labels

        profile_cols = ['age_ordinal', 'income_midpoint_AED', 'wardrobe_count',
                        'shopping_freq_ordinal', 'spend_per_kurti_midpoint_AED',
                        'bundle_budget_midpoint_AED', 'return_anxiety_ordinal']
        safe_cols = [c for c in profile_cols if c in df_enc_temp.columns]

        if safe_cols:
            cluster_profile = df_enc_temp.groupby('cluster')[safe_cols].mean().round(1)
            cluster_profile['size'] = df_enc_temp.groupby('cluster').size()
            if 'purchase_intent_binary' in df_enc_temp.columns:
                cluster_profile['interest_rate_%'] = (
                    df_enc_temp.groupby('cluster')['purchase_intent_binary'].mean() * 100
                ).round(1)
            st.dataframe(cluster_profile.style.background_gradient(cmap='YlOrRd'),
                         use_container_width=True)

            # Radar chart
            if len(safe_cols) >= 3:
                radar_norm = MinMaxScaler().fit_transform(cluster_profile[safe_cols])
                radar_df = pd.DataFrame(radar_norm, columns=safe_cols, index=cluster_profile.index)

                fig = go.Figure()
                colors = px.colors.qualitative.Set2
                for i, cl in enumerate(radar_df.index):
                    vals = radar_df.loc[cl].tolist() + [radar_df.loc[cl].tolist()[0]]
                    cats = safe_cols + [safe_cols[0]]
                    fig.add_trace(go.Scatterpolar(
                        r=vals, theta=cats, name=f'Cluster {cl}',
                        line_color=colors[i % len(colors)]
                    ))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    title="Cluster Comparison Radar", height=450
                )
                st.plotly_chart(fig, use_container_width=True)

        # DBSCAN
        st.markdown("---")
        st.subheader("2.2 — DBSCAN Validation")
        db = DBSCAN(eps=3.5, min_samples=8)
        db_labels = db.fit_predict(X_scaled)
        n_db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
        n_noise = int((db_labels == -1).sum())

        fig = px.scatter(x=X_pca[:, 0], y=X_pca[:, 1],
                         color=[str(c) for c in db_labels],
                         labels={'x': 'PC1', 'y': 'PC2', 'color': 'Cluster'},
                         title=f"DBSCAN: {n_db_clusters} clusters, {n_noise} noise points",
                         color_discrete_sequence=px.colors.qualitative.Set1)
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        insight_box("DBSCAN Insight",
                    f"DBSCAN found {n_noise} noise/outlier respondents — likely the lazy and contradictory rows from our synthetic noise injection. {n_db_clusters} natural clusters found.")

        # Dendrogram
        st.subheader("2.3 — Hierarchical Clustering Dendrogram")
        np.random.seed(42)
        sample_n = min(200, len(X_scaled))
        sample_idx = np.random.choice(len(X_scaled), size=sample_n, replace=False)
        X_sample = X_scaled[sample_idx]
        Z = linkage(X_sample, method='ward')
        fig_d, ax_d = plt.subplots(figsize=(12, 4))
        dendrogram(Z, truncate_mode='lastp', p=30, leaf_rotation=90, leaf_font_size=8,
                   ax=ax_d, color_threshold=50)
        ax_d.set_title("Hierarchical Clustering Dendrogram (Ward's Method)")
        ax_d.set_ylabel("Distance")
        plt.tight_layout()
        st.pyplot(fig_d)
        plt.close(fig_d)

    # ---- ASSOCIATION RULES TAB ----
    with tab2:
        st.subheader("2.4 — Association Rule Mining")
        st.markdown("*Discovering hidden product preference patterns*")

        if not HAS_MLXTEND:
            st.error("mlxtend library not available. Please install it: `pip install mlxtend`")
        else:
            arm_type = st.selectbox("Select Basket Type", [
                "Style × Fabric × Color (Product Design)",
                "Sleeve × Neckline × Length (Product Details)",
                "Occasion × Pack × Discount (Bundle Strategy)",
                "Pain × Channel × Brand (Competitive Intel)"
            ])

            if arm_type.startswith("Style"):
                prefixes = ('style_', 'fabric_', 'color_')
            elif arm_type.startswith("Sleeve"):
                prefixes = ('sleeve_', 'neck_', 'length_')
            elif arm_type.startswith("Occasion"):
                prefixes = ('occasion_', 'pack_', 'discount_')
            else:
                prefixes = ('pain_', 'channel_', 'brand_')

            cols = [c for c in df_enc.columns if c.startswith(prefixes)]

            if cols:
                basket = df_enc[cols].fillna(0)
                # Ensure boolean
                basket = basket.astype(bool)
                # Remove columns with too few True values
                col_sums = basket.sum()
                valid_cols = col_sums[col_sums > 20].index.tolist()
                basket = basket[valid_cols]

                min_sup = st.slider("Minimum Support", 0.05, 0.40, 0.12, 0.01)

                if len(valid_cols) < 2:
                    st.warning("Not enough valid columns for this basket type.")
                else:
                    try:
                        freq = apriori(basket, min_support=min_sup, use_colnames=True)

                        if len(freq) > 1:
                            try:
                                rules = association_rules(freq, metric="lift", min_threshold=1.1)
                            except TypeError:
                                rules = association_rules(freq, metric="lift",
                                                          min_threshold=1.1,
                                                          num_itemsets=len(freq))

                            if len(rules) > 0:
                                rules['antecedents_str'] = rules['antecedents'].apply(
                                    lambda x: ', '.join(sorted(x)))
                                rules['consequents_str'] = rules['consequents'].apply(
                                    lambda x: ', '.join(sorted(x)))
                                rules_top = rules.sort_values('lift', ascending=False).head(25)

                                st.markdown(f"**Found {len(rules)} rules** (top 25 by lift)")

                                display_df = rules_top[['antecedents_str', 'consequents_str',
                                                         'support', 'confidence', 'lift']].copy()
                                display_df.columns = ['If Customer Prefers →', 'They Also Prefer →',
                                                       'Support', 'Confidence', 'Lift']

                                st.dataframe(
                                    display_df.style.format({
                                        'Support': '{:.3f}', 'Confidence': '{:.3f}', 'Lift': '{:.2f}'
                                    }).background_gradient(subset=['Lift'], cmap='YlOrRd'),
                                    use_container_width=True, height=500
                                )

                                if len(rules_top) >= 3:
                                    fig = px.scatter(
                                        rules_top, x='support', y='confidence',
                                        size='lift', color='lift',
                                        hover_data=['antecedents_str', 'consequents_str'],
                                        title="Rules: Support vs Confidence (size = Lift)",
                                        color_continuous_scale='YlOrRd'
                                    )
                                    fig.update_layout(height=400)
                                    st.plotly_chart(fig, use_container_width=True)

                                insight_box("Business Action",
                                            "Rules with high lift (>2.0) show product attributes that are strongly associated. Use these to decide what to bundle in each Ishanaa pack.")
                            else:
                                st.warning("No rules found at this threshold. Lower min support.")
                        else:
                            st.warning("Not enough frequent itemsets. Lower min support.")
                    except Exception as e:
                        st.error(f"ARM error: {str(e)}. Try adjusting the support threshold.")
            else:
                st.warning("No matching columns found for this basket type.")

    # ---- CORRELATION TAB ----
    with tab3:
        st.subheader("2.5 — Correlation & Feature Importance")
        num_cols = ['age_ordinal', 'income_midpoint_AED', 'wardrobe_count',
                    'shopping_freq_ordinal', 'spend_per_kurti_midpoint_AED',
                    'bundle_budget_midpoint_AED', 'return_anxiety_ordinal',
                    'purchase_intent_ordinal']
        available_num = [c for c in num_cols if c in df_enc.columns]

        if available_num:
            corr_m = df_enc[available_num].corr()
            fig = px.imshow(corr_m, text_auto='.2f', color_continuous_scale='RdBu_r',
                            aspect='auto', title="Correlation Heatmap")
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Feature Importance (Random Forest → Purchase Intent)**")
        X_clf, y_clf, _ = get_clf_data()
        rf_quick = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        rf_quick.fit(X_clf, y_clf)
        importances = pd.Series(rf_quick.feature_importances_, index=X_clf.columns
                                ).sort_values(ascending=False).head(20)

        fig = px.barh(x=importances.values, y=importances.index,
                      color_discrete_sequence=['#c25e3a'],
                      labels={'x': 'Importance', 'y': ''},
                      title="Top 20 Features Predicting Purchase Intent")
        fig.update_layout(height=500, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)
        insight_box("Key Takeaway",
                    f"Top predictor: <b>{importances.index[0]}</b>. Use this as your #1 lead qualification criterion.")


# ================================================================
#  PAGE 3: PREDICTIVE
# ================================================================
elif page == "🔮 Predictive Analysis":
    st.title("🔮 Predictive Analytics")
    st.markdown("*Predicting who will buy and how much they'll spend*")

    tab1, tab2 = st.tabs(["🎯 Classification", "💰 Regression"])

    with tab1:
        st.subheader("3.1 — Purchase Interest Classifier")

        X, y, fcols = get_clf_data()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42),
            'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=42),
        }
        if HAS_XGB:
            models['XGBoost'] = XGBClassifier(
                n_estimators=200, max_depth=6, random_state=42,
                eval_metric='logloss', verbosity=0
            )

        results = {}
        roc_data = {}

        with st.spinner("Training classifiers..."):
            for name, model in models.items():
                try:
                    model.fit(X_train_s, y_train)
                    y_pred = model.predict(X_test_s)
                    y_prob = model.predict_proba(X_test_s)[:, 1]
                    results[name] = {
                        'Accuracy': accuracy_score(y_test, y_pred),
                        'Precision': precision_score(y_test, y_pred, zero_division=0),
                        'Recall': recall_score(y_test, y_pred, zero_division=0),
                        'F1 Score': f1_score(y_test, y_pred, zero_division=0),
                        'ROC-AUC': roc_auc_score(y_test, y_prob)
                    }
                    fpr, tpr, _ = roc_curve(y_test, y_prob)
                    roc_data[name] = (fpr, tpr)
                except Exception as e:
                    st.warning(f"{name} failed: {e}")

        if results:
            res_df = pd.DataFrame(results).T
            st.markdown("**Model Comparison**")
            st.dataframe(res_df.style.format('{:.4f}').background_gradient(cmap='Greens', axis=0),
                         use_container_width=True)

            best_name = res_df['F1 Score'].idxmax()
            best_f1 = res_df.loc[best_name, 'F1 Score']
            st.success(f"**Best Model: {best_name}** (F1 = {best_f1:.4f})")

            mc1, mc2 = st.columns(2)
            with mc1:
                fig = go.Figure()
                clrs = ['#c25e3a', '#3a7d5c', '#7a5195', '#3a6b8c']
                for i, (nm, (fpr, tpr)) in enumerate(roc_data.items()):
                    auc_val = results[nm]['ROC-AUC']
                    fig.add_trace(go.Scatter(
                        x=fpr, y=tpr, name=f'{nm} (AUC={auc_val:.3f})',
                        line=dict(color=clrs[i % len(clrs)])))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1],
                              line=dict(dash='dash', color='grey'), showlegend=False))
                fig.update_layout(title="ROC Curves", xaxis_title="FPR",
                                  yaxis_title="TPR", height=400)
                st.plotly_chart(fig, use_container_width=True)

            with mc2:
                best_model = models[best_name]
                y_pred_b = best_model.predict(X_test_s)
                cm = confusion_matrix(y_test, y_pred_b)
                fig = px.imshow(cm, text_auto=True, color_continuous_scale='Oranges',
                                x=['Pred: Not Interest', 'Pred: Interested'],
                                y=['Actual: Not Interest', 'Actual: Interested'],
                                title=f"Confusion Matrix — {best_name}")
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

            # Feature importance
            st.markdown("**Feature Importance — What Drives Purchase Intent?**")
            if hasattr(best_model, 'feature_importances_'):
                fi = pd.Series(best_model.feature_importances_, index=X.columns
                               ).sort_values(ascending=False).head(15)
            elif hasattr(best_model, 'coef_'):
                fi = pd.Series(np.abs(best_model.coef_[0]), index=X.columns
                               ).sort_values(ascending=False).head(15)
            else:
                rf_tmp = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
                rf_tmp.fit(X_train_s, y_train)
                fi = pd.Series(rf_tmp.feature_importances_, index=X.columns
                               ).sort_values(ascending=False).head(15)

            fig = px.barh(x=fi.values, y=fi.index, color_discrete_sequence=['#c25e3a'],
                          labels={'x': 'Importance', 'y': ''},
                          title=f"Top 15 Features — {best_name}")
            fig.update_layout(height=450, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

            insight_box("Classification Insight",
                        f"{best_name} achieves {best_f1:.1%} F1. Top predictors: <b>{fi.index[0]}</b>, <b>{fi.index[1]}</b>, <b>{fi.index[2]}</b>.")

    with tab2:
        st.subheader("3.2 — Spending Power Predictor")

        X_r, y_r, _ = get_reg_data()
        Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X_r, y_r, test_size=0.2, random_state=42)

        scaler_r = StandardScaler()
        Xr_tr_s = scaler_r.fit_transform(Xr_tr)
        Xr_te_s = scaler_r.transform(Xr_te)

        reg_models = {
            'Linear Regression': LinearRegression(),
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=1.0),
            'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, max_depth=5, random_state=42)
        }

        reg_results = {}
        with st.spinner("Training regressors..."):
            for name, model in reg_models.items():
                try:
                    model.fit(Xr_tr_s, yr_tr)
                    yr_pred = model.predict(Xr_te_s)
                    reg_results[name] = {
                        'MAE (AED)': mean_absolute_error(yr_te, yr_pred),
                        'RMSE (AED)': np.sqrt(mean_squared_error(yr_te, yr_pred)),
                        'R² Score': r2_score(yr_te, yr_pred)
                    }
                except Exception as e:
                    st.warning(f"{name} failed: {e}")

        if reg_results:
            reg_df = pd.DataFrame(reg_results).T
            st.dataframe(reg_df.style.format({
                'MAE (AED)': '{:.1f}', 'RMSE (AED)': '{:.1f}', 'R² Score': '{:.4f}'
            }).background_gradient(subset=['R² Score'], cmap='Greens'), use_container_width=True)

            best_rn = reg_df['R² Score'].idxmax()
            best_r2 = reg_df.loc[best_rn, 'R² Score']
            st.success(f"**Best Model: {best_rn}** (R² = {best_r2:.4f})")

            best_reg = reg_models[best_rn]
            yr_pred_b = best_reg.predict(Xr_te_s)

            rg1, rg2 = st.columns(2)
            with rg1:
                fig = px.scatter(x=yr_te, y=yr_pred_b,
                                 labels={'x': 'Actual (AED)', 'y': 'Predicted (AED)'},
                                 title=f"Actual vs Predicted — {best_rn}", opacity=0.5,
                                 color_discrete_sequence=['#3a6b8c'])
                fig.add_trace(go.Scatter(x=[0, 350], y=[0, 350], mode='lines',
                              line=dict(dash='dash', color='red'), name='Perfect'))
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

            with rg2:
                residuals = yr_te.values - yr_pred_b
                fig = px.histogram(x=residuals, nbins=40,
                                   color_discrete_sequence=['#7a5195'],
                                   labels={'x': 'Residual (AED)', 'y': 'Count'},
                                   title="Residual Distribution")
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

            mae_val = reg_df.loc[best_rn, 'MAE (AED)']
            insight_box("Regression Insight",
                        f"{best_rn} predicts spending within ±{mae_val:.0f} AED on average. Use this to personalize pack recommendations by predicted spend tier.")


# ================================================================
#  PAGE 4: PRESCRIPTIVE
# ================================================================
elif page == "💡 Prescriptive Analysis":
    st.title("💡 Prescriptive Analytics")
    st.markdown("*Exactly what to do — which customers, which products, which discounts*")

    # Build clusters
    X_clust, _ = get_feature_matrix()
    scaler_p = StandardScaler()
    X_sc = scaler_p.fit_transform(X_clust)
    km_p = KMeans(n_clusters=5, random_state=42, n_init=10)
    c_labels = km_p.fit_predict(X_sc)
    df_enc_p = df_enc.copy()
    df_enc_p['cluster'] = c_labels

    st.subheader("4.1 — Target Segment Priority Scorecard")

    scorecard = []
    for cl in sorted(df_enc_p['cluster'].unique()):
        mask = df_enc_p['cluster'] == cl
        raw_mask = mask[:len(df_raw)]
        size = int(mask.sum())
        intent = df_enc_p.loc[mask, 'purchase_intent_binary'].mean()
        spend = df_enc_p.loc[mask, 'spend_per_kurti_midpoint_AED'].mean()
        intent = intent if pd.notna(intent) else 0
        spend = spend if pd.notna(spend) else 0
        priority = size * intent * spend / 1000

        packs = df_raw.loc[raw_mask, 'Q19_Pack_Interest'].dropna() if raw_mask.sum() > 0 else pd.Series(dtype=str)
        tp = expand_multi_col(packs)
        top_pack = tp.index[0] if len(tp) > 0 else "N/A"

        pains = df_raw.loc[raw_mask, 'Q23_Pain_Points'].dropna() if raw_mask.sum() > 0 else pd.Series(dtype=str)
        tpn = expand_multi_col(pains)
        top_pain = tpn.index[0] if len(tpn) > 0 else "N/A"

        discs = df_raw.loc[raw_mask, 'Q21_Discount_Preference'].dropna() if raw_mask.sum() > 0 else pd.Series(dtype=str)
        td = expand_multi_col(discs)
        top_disc = td.index[0] if len(td) > 0 else "N/A"

        scorecard.append({
            'Cluster': cl, 'Size': size, 'Interest %': round(intent * 100, 1),
            'Avg Spend AED': round(spend), 'Priority Score': round(priority, 1),
            'Top Pack': str(top_pack)[:45], 'Top Pain': str(top_pain)[:45],
            'Best Discount': str(top_disc)[:45]
        })

    sc_df = pd.DataFrame(scorecard).sort_values('Priority Score', ascending=False)
    st.dataframe(
        sc_df.style.background_gradient(subset=['Priority Score'], cmap='YlOrRd')
             .background_gradient(subset=['Interest %'], cmap='Greens'),
        use_container_width=True
    )

    top_cl = sc_df.iloc[0]
    insight_box("Launch Recommendation",
                f"<b>Cluster {int(top_cl['Cluster'])}</b> — highest priority ({top_cl['Priority Score']}). "
                f"{int(top_cl['Size'])} people, {top_cl['Interest %']}% interest, avg spend {int(top_cl['Avg Spend AED'])} AED. "
                f"Lead with <b>{top_cl['Top Pack']}</b>. Address: <b>{top_cl['Top Pain']}</b>. Offer: <b>{top_cl['Best Discount']}</b>.")

    # Discount matrix
    st.markdown("---")
    st.subheader("4.2 — Discount Preference by Cluster")
    disc_data = []
    for cl in sorted(df_enc_p['cluster'].unique()):
        raw_mask = df_enc_p['cluster'] == cl
        raw_mask = raw_mask[:len(df_raw)]
        discs = df_raw.loc[raw_mask, 'Q21_Discount_Preference'].dropna()
        dc = expand_multi_col(discs)
        for dt, cnt in dc.head(5).items():
            disc_data.append({'Cluster': f'Cluster {cl}', 'Discount Type': str(dt), 'Count': cnt})

    if disc_data:
        disc_df = pd.DataFrame(disc_data)
        fig = px.bar(disc_df, x='Cluster', y='Count', color='Discount Type', barmode='group',
                     title="Discount Preference by Cluster",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

    # Launch Playbook
    st.markdown("---")
    st.subheader("4.3 — Auto-Generated Launch Playbook")
    second_cl = sc_df.iloc[1] if len(sc_df) > 1 else top_cl

    st.markdown(f"""
**🚀 ISHANAA UAE LAUNCH PLAYBOOK**

**Primary Target:** Cluster {int(top_cl['Cluster'])} ({int(top_cl['Size'])} people, {top_cl['Interest %']}% interest)
- **Lead Product:** {top_cl['Top Pack']}
- **Price Point:** ~{int(top_cl['Avg Spend AED'])} AED per kurti
- **Lead Offer:** {top_cl['Best Discount']}
- **Address Pain:** {top_cl['Top Pain']}

**Secondary Target:** Cluster {int(second_cl['Cluster'])} ({int(second_cl['Size'])} people, {second_cl['Interest %']}% interest)
- **Lead Product:** {second_cl['Top Pack']}
- **Lead Offer:** {second_cl['Best Discount']}

**Budget Split:** 50% primary → 30% secondary → 20% test others
    """)


# ================================================================
#  PAGE 5: NEW CUSTOMER PREDICTOR
# ================================================================
elif page == "🆕 New Customer Predictor":
    st.title("🆕 New Customer Predictor")
    st.markdown("*Upload new data or fill a quick form to predict purchase interest & spending*")

    @st.cache_resource
    def train_production_models():
        X_c, y_c, _ = get_clf_data()
        X_r, y_r, _ = get_reg_data()
        X_all, all_cols = get_feature_matrix()

        sc_c = StandardScaler()
        Xcs = sc_c.fit_transform(X_c)
        clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
        clf.fit(Xcs, y_c)

        sc_r = StandardScaler()
        Xrs = sc_r.fit_transform(X_r)
        reg = GradientBoostingRegressor(n_estimators=200, max_depth=5, random_state=42)
        reg.fit(Xrs, y_r)

        sc_k = StandardScaler()
        Xks = sc_k.fit_transform(X_all)
        km = KMeans(n_clusters=5, random_state=42, n_init=10)
        km.fit(Xks)

        medians = X_all.median()

        return clf, reg, km, sc_c, sc_r, sc_k, list(X_c.columns), list(X_r.columns), all_cols, medians

    clf, reg, km, sc_c, sc_r, sc_k, clf_cols, reg_cols, all_cols, medians = train_production_models()

    pred_mode = st.radio("Mode", ["📝 Single Customer (Quick Form)", "📤 Bulk CSV Upload"], horizontal=True)

    if pred_mode == "📝 Single Customer (Quick Form)":
        st.markdown("**Key details about the potential customer:**")

        f1, f2, f3 = st.columns(3)
        with f1:
            inp_age = st.selectbox("Age Group", ["Under 18", "18-22", "23-27", "28-34", "35 and above"])
            inp_occ = st.selectbox("Occupation", ["Student (School/Undergraduate)", "Student (Postgraduate)",
                                                   "Working Professional", "Self-Employed/Freelancer", "Homemaker", "Other"])
            inp_eth = st.selectbox("Ethnicity", ["South Asian", "Arab/Middle Eastern", "Southeast Asian",
                                                  "African", "Western/European", "Other"])
        with f2:
            inp_income = st.selectbox("Monthly Income", ["No personal income", "Under 3,000 AED",
                                                          "3,000-7,000 AED", "7,001-12,000 AED",
                                                          "12,001-20,000 AED", "Above 20,000 AED"])
            inp_wardrobe = st.selectbox("Kurtis Owned", ["None", "1-5", "6-12", "13-20", "More than 20"])
            inp_freq = st.selectbox("Shopping Frequency", ["Weekly", "2-3 times a month", "Once a month",
                                                            "Once in 2-3 months", "Only during festivals/occasions", "Rarely/Never"])
        with f3:
            inp_fashion = st.selectbox("Fashion Identity", [
                "Trend follower — loves experimenting",
                "Set style — knows what works",
                "Comfort & practicality first",
                "Occasion-only dresser",
                "Fusion lover — mixing Indian & Western"
            ])
            inp_anxiety = st.selectbox("Return Anxiety", [
                "Frequently worried", "Sometimes worried",
                "Rarely worried", "Never worried"
            ])

        if st.button("🔮 Predict", type="primary", use_container_width=True):
            age_map = {"Under 18": 1, "18-22": 2, "23-27": 3, "28-34": 4, "35 and above": 5}
            income_mid = {"No personal income": 0, "Under 3,000 AED": 1500, "3,000-7,000 AED": 5000,
                          "7,001-12,000 AED": 9500, "12,001-20,000 AED": 16000, "Above 20,000 AED": 25000}
            income_ord = {"No personal income": 0, "Under 3,000 AED": 1, "3,000-7,000 AED": 2,
                          "7,001-12,000 AED": 3, "12,001-20,000 AED": 4, "Above 20,000 AED": 5}
            ward_map = {"None": 0, "1-5": 3, "6-12": 9, "13-20": 16, "More than 20": 25}
            freq_map = {"Weekly": 6, "2-3 times a month": 5, "Once a month": 4,
                        "Once in 2-3 months": 3, "Only during festivals/occasions": 2, "Rarely/Never": 1}
            anx_map = {"Frequently worried": 4, "Sometimes worried": 3,
                       "Rarely worried": 2, "Never worried": 1}
            fash_map = {"Trend follower — loves experimenting": 1,
                        "Set style — knows what works": 2,
                        "Comfort & practicality first": 3,
                        "Occasion-only dresser": 4,
                        "Fusion lover — mixing Indian & Western": 5}

            # Build row from medians, then override known fields
            new_row = pd.DataFrame([medians], columns=all_cols)

            safe_set = lambda col, val: new_row.__setitem__(col, val) if col in new_row.columns else None
            safe_set('age_ordinal', age_map.get(inp_age, 3))
            safe_set('income_ordinal', income_ord.get(inp_income, 2))
            safe_set('income_midpoint_AED', income_mid.get(inp_income, 5000))
            safe_set('wardrobe_count', ward_map.get(inp_wardrobe, 9))
            safe_set('shopping_freq_ordinal', freq_map.get(inp_freq, 4))
            safe_set('return_anxiety_ordinal', anx_map.get(inp_anxiety, 2))

            # One-hot occupation
            for col in new_row.columns:
                if col.startswith('occ_'):
                    new_row[col] = 0
            occ_key = inp_occ.split('(')[0].strip().replace(' ', '_').replace('/', '_').lower().rstrip('_')
            for col in new_row.columns:
                if col.startswith('occ_') and occ_key in col:
                    new_row[col] = 1
                    break

            # One-hot ethnicity
            for col in new_row.columns:
                if col.startswith('eth_'):
                    new_row[col] = 0
            eth_key = inp_eth.split('(')[0].strip().replace(' ', '_').replace('/', '_').lower().rstrip('_')
            for col in new_row.columns:
                if col.startswith('eth_') and eth_key in col:
                    new_row[col] = 1
                    break

            # Fashion identity
            fi = fash_map.get(inp_fashion, 3)
            for i in range(1, 6):
                safe_set(f'fashion_id_{i}', 1 if i == fi else 0)

            try:
                X_clf_new = new_row[clf_cols].fillna(0)
                X_clf_s = sc_c.transform(X_clf_new)
                prob = clf.predict_proba(X_clf_s)[0][1]
                label = "✅ Interested" if prob >= 0.5 else "❌ Not Interested"
            except Exception:
                prob = 0.5
                label = "⚠️ Uncertain"

            try:
                X_reg_new = new_row[reg_cols].fillna(0)
                X_reg_s = sc_r.transform(X_reg_new)
                spend_p = float(reg.predict(X_reg_s)[0])
            except Exception:
                spend_p = 80.0

            try:
                X_km_new = new_row[all_cols].fillna(0)
                X_km_s = sc_k.transform(X_km_new)
                clust_p = int(km.predict(X_km_s)[0])
            except Exception:
                clust_p = 0

            st.markdown("---")
            st.markdown("### 🎯 Prediction Results")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Interest", label)
            r2.metric("Probability", f"{prob:.1%}")
            r3.metric("Predicted Spend", f"{max(15, spend_p):.0f} AED")
            r4.metric("Cluster", f"Cluster {clust_p}")

            if prob >= 0.7:
                st.success("🎯 **HIGH VALUE LEAD** — Strong purchase intent. Show premium packs and limited drops.")
            elif prob >= 0.5:
                st.info("👍 **WARM LEAD** — Start with Campus Essentials + first-order discount.")
            elif prob >= 0.3:
                st.warning("🤔 **LUKEWARM** — Retarget with social proof and free delivery.")
            else:
                st.error("❌ **LOW PRIORITY** — Unlikely to convert. Save ad spend for festivals.")

    else:
        st.markdown("**Upload a CSV with new customer data (matching encoded format)**")
        st.caption("Missing columns will be filled with median values from training data.")

        uploaded = st.file_uploader("Upload CSV", type=['csv'])

        if uploaded is not None:
            try:
                new_df = pd.read_csv(uploaded)
                st.success(f"Uploaded: {len(new_df)} rows × {new_df.shape[1]} columns")
                st.dataframe(new_df.head(), use_container_width=True)

                if st.button("🔮 Run Predictions", type="primary", use_container_width=True):
                    with st.spinner("Processing..."):
                        # Align columns
                        for col in all_cols:
                            if col not in new_df.columns:
                                new_df[col] = medians.get(col, 0)

                        new_X = new_df[all_cols].fillna(0)
                        for col in new_X.columns:
                            new_X[col] = pd.to_numeric(new_X[col], errors='coerce').fillna(0)

                        try:
                            probs = clf.predict_proba(sc_c.transform(new_X[clf_cols]))[:, 1]
                            preds = (probs >= 0.5).astype(int)
                        except Exception:
                            probs = np.full(len(new_X), 0.5)
                            preds = np.zeros(len(new_X), dtype=int)

                        try:
                            spend_preds = reg.predict(sc_r.transform(new_X[reg_cols]))
                        except Exception:
                            spend_preds = np.full(len(new_X), 80)

                        try:
                            cluster_preds = km.predict(sc_k.transform(new_X[all_cols]))
                        except Exception:
                            cluster_preds = np.zeros(len(new_X), dtype=int)

                        result = new_df.copy()
                        result['predicted_interest'] = preds
                        result['interest_probability'] = np.round(probs, 3)
                        result['predicted_spend_AED'] = np.round(spend_preds, 0)
                        result['assigned_cluster'] = cluster_preds

                        m1, m2, m3 = st.columns(3)
                        m1.metric("Interested", f"{preds.sum()} / {len(preds)}")
                        m2.metric("Avg Predicted Spend", f"{spend_preds.mean():.0f} AED")
                        m3.metric("Interest Rate", f"{preds.mean() * 100:.1f}%")

                        st.dataframe(result.head(20), use_container_width=True)

                        csv_out = result.to_csv(index=False)
                        st.download_button("⬇️ Download Predictions CSV", csv_out,
                                           "ishanaa_predictions.csv", "text/csv",
                                           use_container_width=True)

                        insight_box("Next Step",
                                    "Filter for <code>predicted_interest=1</code> AND <code>interest_probability>0.7</code> to find high-priority leads.")
            except Exception as e:
                st.error(f"Error: {str(e)}")


# ================================================================
#  PAGE 6: DATA DICTIONARY
# ================================================================
elif page == "ℹ️ Data Dictionary":
    st.title("ℹ️ Data Dictionary & Methodology")

    st.subheader("Survey Structure")
    st.markdown("""
    - **25 questions** across 5 sections
    - **Target market:** UAE-based women
    - **4 ML algorithms:** Classification, Clustering, Association Rules, Regression
    """)

    st.subheader("Data Dictionary")
    st.dataframe(df_dict, use_container_width=True, height=500)

    s1, s2, s3 = st.columns(3)
    s1.metric("Raw Rows", f"{len(df_raw):,}")
    s2.metric("Encoded Columns", f"{df_enc.shape[1]}")
    s3.metric("Dictionary Entries", f"{len(df_dict)}")

    st.subheader("Synthetic Data Notes")
    st.markdown("""
    - **6 personas:** Campus (25%), Professional (20%), Festive (18%), Trend (15%), Minimalist (10%), Non-Customer (12%)
    - **Noise:** ~15% persona bleed, 100 contradictions, 60 spending outliers, 40 lazy rows, 1-8% missing values
    - **UAE calibration:** AED pricing, local channels, South Asian expat demographics
    """)

    if '_persona' in df_raw.columns:
        st.subheader("Persona Distribution")
        pc = df_raw['_persona'].value_counts()
        fig = px.bar(x=pc.index, y=pc.values, color=pc.index,
                     color_discrete_sequence=px.colors.qualitative.Set2,
                     labels={'x': 'Persona', 'y': 'Count'})
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.caption("Ishanaa Analytics · Built for Vedant & Team · March 2026")
