import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ML imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, confusion_matrix, roc_curve


# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Employee Attrition Dashboard", 
    page_icon="👤", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ CUSTOM CSS FOR LIGHT THEME ------------------
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #4A90E2;
        --secondary-color: #7ED321;
        --accent-color: #F5A623;
        --danger-color: #D0021B;
        --light-bg: #F8F9FA;
        --card-bg: #FFFFFF;
        --text-primary: #2C3E50;
        --text-secondary: #7F8C8D;
    }
    
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: var(--light-bg);
    }
    
    .sidebar .sidebar-content {
        background-color: var(--light-bg);
    }
    
    /* Header styling */
    h1 {
        color: var(--text-primary);
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 700;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, var(--card-bg) 0%, #F0F8FF 100%);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-left: 4px solid var(--primary-color);
        margin-bottom: 1rem;
    }
    
    /* Section headers */
    h2 {
        color: var(--text-primary);
        border-bottom: 2px solid var(--primary-color);
        padding-bottom: 0.5rem;
        margin-top: 2rem;
    }
    
    /* Success/Error messages */
    .stSuccess {
        background-color: #E8F5E8;
        border: 1px solid var(--secondary-color);
        border-radius: 8px;
    }
    
    .stError {
        background-color: #FFE8E8;
        border: 1px solid var(--danger-color);
        border-radius: 8px;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, var(--primary-color) 0%, #357ABD 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(74, 144, 226, 0.3);
    }
    
    /* Sidebar widgets */
    .stSelectbox > div > div {
        background-color: var(--card-bg);
        border-radius: 8px;
    }
    
    .stSlider > div > div {
        background-color: var(--card-bg);
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ------------------ CONSTANTS ------------------
MODEL_PATH = Path("random_forest_model.pkl")
DATA_PATH = Path("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Use a consistent set of raw feature columns present in IBM dataset
RAW_FEATURE_COLUMNS = [
    "Age",
    "MonthlyIncome",
    "YearsAtCompany",
    "YearsSinceLastPromotion",
    "Education",
    "JobSatisfaction",
    "WorkLifeBalance",
    "OverTime",
    "Department",
]


@st.cache_resource(show_spinner=False)
def load_or_train_model() -> Pipeline:
    """Load a trained model pipeline if available; otherwise train from CSV and save.

    The trained object is a sklearn Pipeline with a ColumnTransformer and RandomForestClassifier.
    """
    if MODEL_PATH.exists():
        try:
            pipeline: Pipeline = joblib.load(MODEL_PATH)
            # If metrics not present, compute them without retraining (using CSV)
            if not hasattr(pipeline, "_metrics") and DATA_PATH.exists():
                try:
                    df_eval = pd.read_csv(DATA_PATH)
                    X_eval = df_eval[RAW_FEATURE_COLUMNS].copy()
                    y_eval = (df_eval["Attrition"].astype(str).str.strip().str.lower() == "yes").astype(int)
                    _, X_test_eval, _, y_test_eval = train_test_split(
                        X_eval, y_eval, test_size=0.2, random_state=42, stratify=y_eval
                    )
                    y_prob = pipeline.predict_proba(X_test_eval)[:, 1]
                    y_pred = (y_prob >= 0.5).astype(int)
                    pipeline._metrics = {
                        "accuracy": float(accuracy_score(y_test_eval, y_pred)),
                        "recall": float(recall_score(y_test_eval, y_pred)),
                        "roc_auc": float(roc_auc_score(y_test_eval, y_prob)),
                    }
                except Exception:
                    pass
            return pipeline
        except Exception:
            pass  # Fall back to retrain if loading fails

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found at {DATA_PATH}. Please add the CSV or provide a model at {MODEL_PATH}."
        )

    df = pd.read_csv(DATA_PATH)

    # Ensure required columns exist
    missing_cols = [c for c in RAW_FEATURE_COLUMNS + ["Attrition"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {missing_cols}")

    # Prepare features and target
    X = df[RAW_FEATURE_COLUMNS].copy()
    y = (df["Attrition"].astype(str).str.strip().str.lower() == "yes").astype(int)

    categorical_features = ["OverTime", "Department"]
    numeric_features = [
        "Age",
        "MonthlyIncome",
        "YearsAtCompany",
        "YearsSinceLastPromotion",
        "Education",
        "JobSatisfaction",
        "WorkLifeBalance",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        remainder="passthrough",
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ])

    # Train
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)

    # Evaluate on holdout
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    pipeline._metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }

    # Persist
    try:
        joblib.dump(pipeline, MODEL_PATH)
    except Exception:
        # Non-fatal in read-only envs
        pass

    return pipeline


@st.cache_resource(show_spinner=False)
def load_training_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data not found at {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner=False)
def compute_eval_curves(_pipeline: Pipeline) -> dict:
    """Compute evaluation artifacts on a fixed holdout split for charts.

    Returns keys: y_test, y_pred, y_prob, fpr, tpr, thresholds, cm
    """
    df = load_training_data()
    X = df[RAW_FEATURE_COLUMNS].copy()
    y = (df["Attrition"].astype(str).str.strip().str.lower() == "yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    y_prob = _pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    return {
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "cm": cm,
    }

def get_transformed_feature_names(pipeline: Pipeline, input_columns: list[str], expected_len: int) -> list[str]:
    """Return transformed feature names matching the model's feature_importances_ length.

    Falls back to generic names if lengths don't match to avoid runtime errors.
    """
    try:
        pre = pipeline.named_steps.get("preprocess")
        names: list[str] = []
        if hasattr(pre, "get_feature_names_out"):
            # Try with explicit input columns first for consistent ordering
            try:
                names = list(pre.get_feature_names_out(input_columns))
            except Exception:
                names = list(pre.get_feature_names_out())

        if not names:
            names = input_columns[:]

        # If mismatch, create safe generic names aligned to importances length
        if len(names) != expected_len:
            return [f"feature_{i}" for i in range(expected_len)]
        return names
    except Exception:
        return [f"feature_{i}" for i in range(expected_len)]


# ------------------ DASHBOARD HEADER ------------------
st.markdown("""
<div style="text-align: center; padding: 2rem 0; background: linear-gradient(135deg, #4A90E2 0%, #7ED321 100%); 
            border-radius: 15px; margin-bottom: 2rem; color: white;">
    <h1 style="color: white; margin: 0; font-size: 2.5rem; font-weight: 700;"> 👤 Employee Attrition Dashboard</h1>
    <p style="color: rgba(255,255,255,0.9); margin: 0.5rem 0 0 0; font-size: 1.2rem;">Predict and Analyze Employee Retention</p>
</div>
""", unsafe_allow_html=True)


# ------------------ LOAD MODEL ------------------
with st.spinner("Loading model..."):
    try:
        model_pipeline = load_or_train_model()
        model_loaded_ok = True
    except Exception as e:
        model_pipeline = None
        model_loaded_ok = False
        st.error("Model unavailable and training failed. Please check the CSV/model file.")
        st.exception(e)


# ------------------ SIDEBAR INPUT ------------------
st.sidebar.markdown("""
<div style="background: linear-gradient(135deg, #4A90E2 0%, #7ED321 100%); 
            padding: 1rem; border-radius: 10px; margin-bottom: 1.5rem; text-align: center;">
    <h3 style="color: white; margin: 0; font-size: 1.3rem;">📋 Employee Information</h3>
</div>
""", unsafe_allow_html=True)

# Personal Information Section
st.sidebar.markdown("### 👤 Personal Information")
age = st.sidebar.slider("Age", 18, 60, 30, help="Employee's age")
monthly_income = st.sidebar.slider("Monthly Income ($)", 1000, 20000, 5000, step=100, help="Monthly salary")

# Work Experience Section
st.sidebar.markdown("### 💼 Work Experience")
years_at_company = st.sidebar.slider("Years at Company", 0, 40, 5, help="Years of service")
years_since_promotion = st.sidebar.slider("Years Since Last Promotion", 0, 15, 2, help="Time since last promotion")

# Job Satisfaction Section
st.sidebar.markdown("### 😊 Job Satisfaction")
education = st.sidebar.selectbox("Education Level", [1, 2, 3, 4, 5], index=2, help="1=Below College, 2=College, 3=Bachelor, 4=Master, 5=Doctor")
job_satisfaction = st.sidebar.selectbox("Job Satisfaction (1–4)", [1, 2, 3, 4], index=2, help="1=Low, 2=Medium, 3=High, 4=Very High")
work_life_balance = st.sidebar.selectbox("Work-Life Balance (1–4)", [1, 2, 3, 4], index=2, help="1=Bad, 2=Good, 3=Better, 4=Best")

# Work Conditions Section
st.sidebar.markdown("### ⚙️ Work Conditions")
overtime = st.sidebar.selectbox("OverTime", ["Yes", "No"], index=1, help="Does employee work overtime?")
department = st.sidebar.selectbox(
    "Department", ["Sales", "Research & Development", "Human Resources"], index=1, help="Employee's department"
)

input_row = {
    "Age": age,
    "MonthlyIncome": monthly_income,
    "YearsAtCompany": years_at_company,
    "YearsSinceLastPromotion": years_since_promotion,
    "Education": education,
    "JobSatisfaction": job_satisfaction,
    "WorkLifeBalance": work_life_balance,
    "OverTime": overtime,
    "Department": department,
}
input_df = pd.DataFrame([input_row], columns=RAW_FEATURE_COLUMNS)


# ------------------ PREDICT BUTTON ------------------
st.sidebar.markdown("---")
if st.sidebar.button("🔮 Predict Attrition Risk", type="primary", use_container_width=True):
    st.session_state.predict_clicked = True


# ------------------ PREDICTION ------------------
if model_loaded_ok and st.session_state.predict_clicked:
    try:
        proba = float(model_pipeline.predict_proba(input_df)[0][1])
        pred = int(proba >= 0.5)

        # Create prediction result with enhanced styling
        if pred == 1:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #FF6B6B 0%, #FF8E8E 100%); 
                        padding: 2rem; border-radius: 15px; text-align: center; color: white; margin: 1rem 0;">
                <h2 style="color: white; margin: 0 0 1rem 0;">⚠️ HIGH ATTRITION RISK</h2>
                <p style="font-size: 1.2rem; margin: 0;">This employee is likely to leave</p>
                <p style="font-size: 1.5rem; margin: 0.5rem 0 0 0; font-weight: bold;">Confidence: {:.1f}%</p>
            </div>
            """.format(proba * 100), unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #7ED321 0%, #9AE34E 100%); 
                        padding: 2rem; border-radius: 15px; text-align: center; color: white; margin: 1rem 0;">
                <h2 style="color: white; margin: 0 0 1rem 0;">✅ LOW ATTRITION RISK</h2>
                <p style="font-size: 1.2rem; margin: 0;">This employee is likely to stay</p>
                <p style="font-size: 1.5rem; margin: 0.5rem 0 0 0; font-weight: bold;">Confidence: {:.1f}%</p>
            </div>
            """.format((1 - proba) * 100), unsafe_allow_html=True)
    except Exception as e:
        st.error("Prediction failed due to a feature mismatch. Please retrain the model.")
        st.exception(e)
elif model_loaded_ok and not st.session_state.predict_clicked:
    st.info("👈 Set inputs on the left, then click 'Predict Attrition Risk' to get started.")


# ------------------ KPIs ------------------
if st.session_state.predict_clicked and model_loaded_ok:
    st.markdown("### 📊 Model Performance Metrics")
    col1, col2, col3 = st.columns(3)
    metrics = getattr(model_pipeline, "_metrics", None)
    
    if metrics:
        with col1:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #4A90E2 0%, #6BB6FF 100%); 
                        padding: 1.5rem; border-radius: 12px; text-align: center; color: white; margin: 0.5rem 0;">
                <h3 style="color: white; margin: 0 0 0.5rem 0; font-size: 1.1rem;">🎯 Accuracy</h3>
                <p style="font-size: 2rem; margin: 0; font-weight: bold;">{metrics['accuracy']*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #7ED321 0%, #9AE34E 100%); 
                        padding: 1.5rem; border-radius: 12px; text-align: center; color: white; margin: 0.5rem 0;">
                <h3 style="color: white; margin: 0 0 0.5rem 0; font-size: 1.1rem;">🔍 Recall (Attrition)</h3>
                <p style="font-size: 2rem; margin: 0; font-weight: bold;">{metrics['recall']*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #F5A623 0%, #FFB84D 100%); 
                        padding: 1.5rem; border-radius: 12px; text-align: center; color: white; margin: 0.5rem 0;">
                <h3 style="color: white; margin: 0 0 0.5rem 0; font-size: 1.1rem;">📈 ROC-AUC</h3>
                <p style="font-size: 2rem; margin: 0; font-weight: bold;">{metrics['roc_auc']:.3f}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        with col1:
            st.metric(label="🎯 Accuracy", value="—")
        with col2:
            st.metric(label="🔍 Recall (Attrition)", value="—")
        with col3:
            st.metric(label="📈 ROC-AUC", value="—")


# ------------------ CHARTS ------------------
if st.session_state.predict_clicked and model_loaded_ok:
    st.markdown("### 📊 Feature Importance Analysis")
    try:
        rf = model_pipeline.named_steps["model"]
        importances_array = rf.feature_importances_
        feature_names = get_transformed_feature_names(
            model_pipeline, RAW_FEATURE_COLUMNS, expected_len=len(importances_array)
        )
        importances = pd.Series(importances_array, index=feature_names)
        top_features = importances.sort_values(ascending=False).head(10)

        # Create both bar chart and pie chart
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📈 Feature Importance (Bar Chart)")
            fig, ax = plt.subplots(figsize=(8, 6))
            colors = plt.cm.Set3(np.linspace(0, 1, len(top_features)))
            bars = ax.barh(range(len(top_features)), top_features.values, color=colors)
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features.index)
            ax.set_xlabel("Importance Score")
            ax.set_title("Top 10 Most Important Features", fontsize=14, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            st.markdown("#### 🥧 Feature Importance (Pie Chart)")
            fig, ax = plt.subplots(figsize=(8, 6))
            colors = plt.cm.Set3(np.linspace(0, 1, len(top_features)))
            wedges, texts, autotexts = ax.pie(top_features.values, labels=top_features.index, 
                                             autopct='%1.1f%%', colors=colors, startangle=90)
            ax.set_title("Feature Importance Distribution", fontsize=14, fontweight='bold')
            plt.setp(autotexts, size=8, weight="bold")
            plt.setp(texts, size=8)
            plt.tight_layout()
        st.pyplot(fig)
            
    except Exception as e:
        st.warning("Couldn't render feature importances.")
        st.exception(e)


if st.session_state.predict_clicked and model_loaded_ok:
    st.markdown("### 📉 Model Performance Curves")
    try:
        curves = compute_eval_curves(model_pipeline)
        fig3, ax3 = plt.subplots(figsize=(8, 6))
        ax3.plot(curves["fpr"], curves["tpr"], label="ROC Curve", linewidth=3, color='#4A90E2')
        ax3.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier", alpha=0.7)
        ax3.set_xlabel("False Positive Rate", fontsize=12)
        ax3.set_ylabel("True Positive Rate", fontsize=12)
        ax3.set_title("ROC Curve - Model Performance", fontsize=14, fontweight='bold')
        ax3.legend(fontsize=11)
        ax3.grid(True, alpha=0.3)
        ax3.set_facecolor('#F8F9FA')
        plt.tight_layout()
        st.pyplot(fig3)
    except Exception as e:
        st.info("Could not compute ROC curve.")
        st.exception(e)

if st.session_state.predict_clicked and model_loaded_ok:
    st.markdown("### 🧮 Confusion Matrix")
    try:
        curves = compute_eval_curves(model_pipeline)
        cm = curves["cm"]
        fig4, ax4 = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=True, ax=ax4,
                    xticklabels=["Predicted No", "Predicted Yes"], 
                    yticklabels=["Actual No", "Actual Yes"],
                    annot_kws={"size": 14, "weight": "bold"})
        ax4.set_xlabel("Predicted Label", fontsize=12, fontweight='bold')
        ax4.set_ylabel("Actual Label", fontsize=12, fontweight='bold')
        ax4.set_title("Confusion Matrix", fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig4)
    except Exception as e:
        st.info("Could not compute confusion matrix.")
        st.exception(e)


if st.session_state.predict_clicked and model_loaded_ok:
    st.markdown("### 📊 Training Data Distribution")
    if DATA_PATH.exists():
        try:
            df_view = pd.read_csv(DATA_PATH, usecols=["Attrition"]).copy()
            counts = df_view["Attrition"].value_counts().reindex(["No", "Yes"]).fillna(0)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 📈 Class Distribution (Bar Chart)")
                fig2, ax2 = plt.subplots(figsize=(6, 5))
                colors = ['#7ED321', '#FF6B6B']
                bars = ax2.bar(counts.index, counts.values, color=colors, alpha=0.8)
                ax2.set_title("Employee Attrition Distribution", fontsize=14, fontweight='bold')
                ax2.set_ylabel("Number of Employees", fontsize=12)
                ax2.set_xlabel("Attrition Status", fontsize=12)
                ax2.grid(axis='y', alpha=0.3)
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax2.text(bar.get_x() + bar.get_width()/2., height + 10,
                            f'{int(height)}', ha='center', va='bottom', fontweight='bold')
                
                plt.tight_layout()
            st.pyplot(fig2)
            
            with col2:
                st.markdown("#### 🥧 Class Distribution (Pie Chart)")
                fig3, ax3 = plt.subplots(figsize=(6, 5))
                colors = ['#7ED321', '#FF6B6B']
                wedges, texts, autotexts = ax3.pie(counts.values, labels=counts.index, 
                                                 autopct='%1.1f%%', colors=colors, 
                                                 startangle=90, explode=(0.05, 0.05))
                ax3.set_title("Attrition Distribution", fontsize=14, fontweight='bold')
                plt.setp(autotexts, size=12, weight="bold", color="white")
                plt.setp(texts, size=11, weight="bold")
                plt.tight_layout()
                st.pyplot(fig3)
                
        except Exception:
            st.info("Could not display class distribution from CSV.")
    else:
        st.info("Training CSV not found; class distribution unavailable.")

if st.session_state.predict_clicked and model_loaded_ok and DATA_PATH.exists():
    st.markdown("### 🏷️ Attrition Analysis by Department and Overtime")
    try:
        df_vis = load_training_data()
        # Normalize key columns
        df_vis["AttritionFlag"] = (df_vis["Attrition"].astype(str).str.strip().str.lower() == "yes").astype(int)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 Attrition Rate by Department")
            fig5, ax5 = plt.subplots(figsize=(8, 5))
        rate = (
            df_vis.groupby(["Department", "OverTime"])['AttritionFlag']
            .mean()
            .reset_index(name="AttritionRate")
        )
        sns.barplot(data=rate, x="Department", y="AttritionRate", hue="OverTime", ax=ax5, 
                   palette=['#4A90E2', '#FF6B6B'])
        ax5.set_ylim(0, 1)
        ax5.set_title("Attrition Rate by Department & Overtime", fontsize=14, fontweight='bold')
        ax5.set_ylabel("Attrition Rate", fontsize=12)
        ax5.set_xlabel("Department", fontsize=12)
        ax5.grid(axis='y', alpha=0.3)
        ax5.legend(title="Overtime", fontsize=10)
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig5)
        
        with col2:
            st.markdown("#### 🥧 Department Distribution")
            dept_counts = df_vis['Department'].value_counts()
            fig6, ax6 = plt.subplots(figsize=(8, 5))
            colors = plt.cm.Set3(np.linspace(0, 1, len(dept_counts)))
            wedges, texts, autotexts = ax6.pie(dept_counts.values, labels=dept_counts.index, 
                                              autopct='%1.1f%%', colors=colors, startangle=90)
            ax6.set_title("Employee Distribution by Department", fontsize=14, fontweight='bold')
            plt.setp(autotexts, size=10, weight="bold")
            plt.setp(texts, size=10)
            plt.tight_layout()
            st.pyplot(fig6)
            
    except Exception as e:
        st.info("Could not render attrition rates by Department/OverTime.")
        st.exception(e)

if st.session_state.predict_clicked and model_loaded_ok and DATA_PATH.exists():
    st.markdown("### 💵 Income Analysis")
    try:
        df_vis = load_training_data()
        df_vis["AttritionFlag"] = (df_vis["Attrition"].astype(str).str.strip().str.lower() == "yes").astype(int)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 Income Distribution by Attrition")
            fig7, ax7 = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df_vis, x="Attrition", y="MonthlyIncome", ax=ax7, 
                       palette=['#7ED321', '#FF6B6B'])
            ax7.set_title("Monthly Income vs Attrition", fontsize=14, fontweight='bold')
            ax7.set_ylabel("Monthly Income ($)", fontsize=12)
            ax7.set_xlabel("Attrition Status", fontsize=12)
            ax7.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig7)
        
        with col2:
            st.markdown("#### 📈 Income Distribution (Histogram)")
            fig8, ax8 = plt.subplots(figsize=(8, 5))
            for attrition_status in df_vis['Attrition'].unique():
                subset = df_vis[df_vis['Attrition'] == attrition_status]
                color = '#7ED321' if attrition_status == 'No' else '#FF6B6B'
                ax8.hist(subset['MonthlyIncome'], alpha=0.7, label=attrition_status, 
                        color=color, bins=20)
            ax8.set_title("Income Distribution by Attrition", fontsize=14, fontweight='bold')
            ax8.set_xlabel("Monthly Income ($)", fontsize=12)
            ax8.set_ylabel("Frequency", fontsize=12)
            ax8.legend()
            ax8.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig8)
            
    except Exception as e:
        st.info("Could not render income vs attrition plot.")
        st.exception(e)
