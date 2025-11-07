
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix
)
from io import BytesIO

st.set_page_config(page_title="Personal Loan Propensity | XYZ Bank", layout="wide")

st.title("Personal Loan Propensity Dashboard — XYZ Bank")

st.caption("Upload UniversalBank.csv or use the default one. Target column: **Personal Loan / Personal_Loan**. ID will be dropped automatically.")

@st.cache_data
def load_csv(file):
    df = pd.read_csv(file)
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    # standardize common columns
    if "PersonalLoan" in df.columns and "Personal_Loan" not in df.columns:
        df = df.rename(columns={"PersonalLoan":"Personal_Loan"})
    # drop id-like
    for c in list(df.columns):
        if c.lower() in ["id","customerid","customer_id"]:
            df = df.drop(columns=[c])
    return df

def get_target_col(df):
    for t in ["Personal_Loan","PersonalLoan"]:
        if t in df.columns:
            return t
    return None

def ensure_numeric(df):
    # Make object/bool columns numeric if possible
    for c in df.columns:
        if df[c].dtype == "bool":
            df[c] = df[c].astype(int)
        if df[c].dtype == "object":
            try:
                df[c] = pd.to_numeric(df[c])
            except:
                pass
    return df

# Default data
default_path = "UniversalBank.csv"
try:
    df_default = load_csv(default_path)
except Exception as e:
    df_default = pd.DataFrame()

with st.sidebar:
    st.header("Data")
    up = st.file_uploader("Upload UniversalBank.csv", type=["csv"], accept_multiple_files=False)
    if up is not None:
        df = load_csv(up)
    elif not df_default.empty:
        df = df_default.copy()
    else:
        df = pd.DataFrame()
    st.write("Rows:", 0 if df is None else len(df))
    st.write("Columns:", 0 if df is None else len(df.columns))

if df is None or df.empty:
    st.info("Please upload **UniversalBank.csv** to proceed.")
    st.stop()

df = ensure_numeric(df)
target_col = get_target_col(df)
if target_col is None:
    st.error("Target column 'Personal Loan' not found. Make sure the CSV has 'Personal Loan' or 'Personal_Loan'.")
    st.stop()

feature_cols = [c for c in df.columns if c != target_col]

tab1, tab2, tab3 = st.tabs(["📊 EDA & Insights", "🤖 Train & Evaluate Models", "🧪 Score New Data & Download"])

with tab1:
    st.subheader("Customer Insights (5 complex charts)")
    colA, colB = st.columns(2)

    # 1. Conversion by Income Decile (Stacked bar + rate line)
    with colA:
        st.markdown("**1) Conversion Rate by Income Deciles (Stacked Counts + Line Rate)**")
        if "Income" in df.columns:
            tmp = df.copy()
            tmp["Income_decile"] = pd.qcut(tmp["Income"].rank(method="first"), 10, labels=False)
            conv = tmp.groupby("Income_decile")[target_col].agg(["mean","count","sum"]).reset_index()
            fig = go.Figure()
            fig.add_bar(x=conv["Income_decile"], y=conv["sum"], name="Accepted (1)")
            fig.add_bar(x=conv["Income_decile"], y=conv["count"]-conv["sum"], name="Rejected (0)")
            fig.add_trace(go.Scatter(x=conv["Income_decile"], y=conv["mean"], mode="lines+markers", name="Conversion Rate", yaxis="y2"))
            fig.update_layout(barmode="stack", yaxis2=dict(overlaying="y", side="right", title="Rate"))
            fig.update_xaxes(title="Income Decile (Low → High)")
            fig.update_yaxes(title="Customers")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Income column not found.")

    # 2. Uplift: Online banking vs CreditCard segments
    with colB:
        st.markdown("**2) Cross-Segment Uplift: Online × CreditCard on Conversion**")
        for col in ["Online","CreditCard"]:
            if col not in df.columns:
                st.warning(f"{col} not in data.")
        if all([c in df.columns for c in ["Online","CreditCard"]]):
            temp = df.groupby(["Online","CreditCard"])[target_col].mean().reset_index()
            temp["Segment"] = temp["Online"].map({0:"Offline",1:"Online"}) + " × " + temp["CreditCard"].map({0:"No Card",1:"Card"})
            fig = px.bar(temp, x="Segment", y=target_col, text=target_col)
            fig.update_yaxes(title="Conversion Rate")
            st.plotly_chart(fig, use_container_width=True)

    # 3. Partial-like view: Binned CCAvg vs Rate
    with colA:
        st.markdown("**3) Average Credit Card Spend (CCAvg) vs Conversion (Binned Trend)**")
        if "CCAvg" in df.columns:
            tmp = df.copy()
            tmp["CC_bin"] = pd.qcut(tmp["CCAvg"].rank(method="first"), 15, labels=False)
            g = tmp.groupby("CC_bin")[target_col].mean().reset_index()
            fig = px.line(g, x="CC_bin", y=target_col, markers=True)
            fig.update_xaxes(title="CCAvg Bin (Low → High)")
            fig.update_yaxes(title="Conversion Rate")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("CCAvg column not found.")

    # 4. Education × Income heatmap of acceptance rate
    with colB:
        st.markdown("**4) Heatmap: Education × Income (bins) Acceptance Rate**")
        if "Education" in df.columns and "Income" in df.columns:
            temp = df.copy()
            temp["IncBin"] = pd.qcut(temp["Income"].rank(method="first"), 8, labels=False)
            piv = temp.pivot_table(index="Education", columns="IncBin", values=target_col, aggfunc="mean")
            fig = px.imshow(piv, labels=dict(x="Income Bin", y="Education", color="Acceptance Rate"))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Education/Income missing.")

    # 5. Feature correlations with target (top 10)
    st.markdown("**5) Correlation with Target (Top 10 Features)**")
    num_cols = df[feature_cols + [target_col]].select_dtypes(include=[np.number]).columns.tolist()
    corr = df[num_cols].corr()[target_col].drop(target_col).sort_values(ascending=False)
    top10 = corr.head(10)
    fig = px.bar(top10, x=top10.index, y=top10.values)
    fig.update_xaxes(title="Feature")
    fig.update_yaxes(title="Correlation with Personal Loan")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Apply 3 Algorithms and Generate Performance Metrics")
    col1, col2, col3 = st.columns(3)
    test_size = col1.slider("Test size", 0.1, 0.5, 0.3, 0.05)
    random_state = col2.number_input("Random State", value=42, step=1)
    threshold = col3.slider("Decision Threshold (on probability)", 0.1, 0.9, 0.5, 0.05)

    X = df[feature_cols]
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=int(random_state))

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=int(random_state)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=int(random_state), n_jobs=-1),
        "Gradient Boosted Trees": GradientBoostingClassifier(random_state=int(random_state)),
    }

    if st.button("Run Models"):
        rows = []
        roc_fig = go.Figure()
        cm_tabs = st.tabs([f"CM: {name}" for name in models.keys()])
        feat_tabs = st.tabs([f"Features: {name}" for name in models.keys()])

        for i, (name, model) in enumerate(models.items()):
            model.fit(X_train, y_train)
            proba_train = model.predict_proba(X_train)[:,1]
            proba_test = model.predict_proba(X_test)[:,1]

            y_pred_train = (proba_train >= threshold).astype(int)
            y_pred_test = (proba_test >= threshold).astype(int)

            train_acc = accuracy_score(y_train, y_pred_train)
            test_acc = accuracy_score(y_test, y_pred_test)
            prec = precision_score(y_test, y_pred_test, zero_division=0)
            rec = recall_score(y_test, y_pred_test, zero_division=0)
            f1 = f1_score(y_test, y_pred_test, zero_division=0)
            auc = roc_auc_score(y_test, proba_test)

            rows.append([name, train_acc, test_acc, prec, rec, f1, auc])

            fpr, tpr, _ = roc_curve(y_test, proba_test)
            roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={auc:.3f})"))

            with cm_tabs[i]:
                st.markdown("**Train**")
                cm_train = confusion_matrix(y_train, y_pred_train, labels=[0,1])
                fig1 = px.imshow(cm_train, text_auto=True, x=["Pred 0","Pred 1"], y=["True 0","True 1"], color_continuous_scale="Blues")
                st.plotly_chart(fig1, use_container_width=True)
                st.markdown("**Test**")
                cm_test = confusion_matrix(y_test, y_pred_test, labels=[0,1])
                fig2 = px.imshow(cm_test, text_auto=True, x=["Pred 0","Pred 1"], y=["True 0","True 1"], color_continuous_scale="Greens")
                st.plotly_chart(fig2, use_container_width=True)

            with feat_tabs[i]:
                if hasattr(model, "feature_importances_"):
                    imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(15)
                    fig_imp = px.bar(imp, x=imp.index, y=imp.values)
                    fig_imp.update_xaxes(title="Feature")
                    fig_imp.update_yaxes(title="Importance")
                    st.plotly_chart(fig_imp, use_container_width=True)
                else:
                    st.info("Model has no native feature importances.")

        roc_fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Baseline", line=dict(dash="dash")))
        roc_fig.update_layout(title="ROC Curves (Test Set)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(roc_fig, use_container_width=True)

        met = pd.DataFrame(rows, columns=["Algorithm","Training Accuracy","Testing Accuracy","Precision","Recall","F1-Score","AUC"]).round(4)
        st.dataframe(met, use_container_width=True)
        csv = met.to_csv(index=False).encode("utf-8")
        st.download_button("Download Metrics CSV", data=csv, file_name="model_metrics.csv", mime="text/csv")

with tab3:
    st.subheader("Score New Data & Download")
    st.markdown("Upload a CSV with the same feature columns; the app will train on the main dataset and score the uploaded file.")
    upl = st.file_uploader("Upload new customer file to score", type=["csv"], key="scorefile")
    algo = st.selectbox("Choose model for scoring", ["Random Forest","Gradient Boosted Trees","Decision Tree"], index=0)
    test_size2 = st.slider("Train/Test split for model training (on base data)", 0.1, 0.5, 0.3, 0.05, key="split2")
    seed2 = st.number_input("Random State", value=42, step=1, key="seed2")
    thr2 = st.slider("Decision Threshold", 0.1, 0.9, 0.5, 0.05, key="thr2")

    if st.button("Train & Score"):
        X = df[feature_cols]
        y = df[target_col]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size2, stratify=y, random_state=int(seed2))

        model_map = {
            "Decision Tree": DecisionTreeClassifier(random_state=int(seed2)),
            "Random Forest": RandomForestClassifier(n_estimators=300, random_state=int(seed2), n_jobs=-1),
            "Gradient Boosted Trees": GradientBoostingClassifier(random_state=int(seed2)),
        }
        model = model_map[algo]
        model.fit(X_train, y_train)

        if upl is None:
            st.warning("Please upload a file to score.")
        else:
            newdf = pd.read_csv(upl)
            newdf.columns = [c.strip().replace(" ", "_") for c in newdf.columns]
            # keep ID if present
            missing = [c for c in feature_cols if c not in newdf.columns]
            if missing:
                st.error(f"The uploaded file is missing columns: {missing}")
            else:
                X_new = newdf[feature_cols]
                prob = model.predict_proba(X_new)[:,1]
                pred = (prob >= thr2).astype(int)
                out = newdf.copy()
                out["Personal_Loan_Pred"] = pred
                out["Loan_Probability"] = np.round(prob, 4)
                st.success("Scoring complete.")
                st.dataframe(out.head(50), use_container_width=True)
                from io import BytesIO
                buf = BytesIO()
                out.to_csv(buf, index=False)
                st.download_button("Download Scored File (CSV)", data=buf.getvalue(), file_name="scored_customers.csv", mime="text/csv")

st.markdown("---")
st.caption("Built for Marketing Heads to convert insights into actions: segment targeting, channel prioritization, and offer design.")
