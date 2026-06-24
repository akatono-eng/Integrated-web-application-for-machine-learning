import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import (mean_squared_error, r2_score, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve)

# ---------------- HOME PAGE ----------------
def home_page():
    st.title("📊 Final Integrated ML Dashboard")
    st.subheader("Project Overview")
    st.write("This app integrates Regression, Classification, Clustering, PCA, and Ensemble Learning models.")

    st.subheader("Dataset Descriptions")
    st.write("""
    - California Housing Dataset (Regression)
    - Heart Disease Dataset (Classification)
    - Mall Customers Dataset (Clustering)
    - Breast Cancer Dataset (PCA)
    - Credit Card Fraud Dataset (Ensemble)
    """)

# ---------------- REGRESSION PAGE ----------------
def regression_page():
    st.header("🏠 Regression Page - California Housing")

    data = fetch_california_housing(as_frame=True)
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model_choice = st.sidebar.selectbox(
        "Select Regression Model",
        ["Linear Regression", "Polynomial Regression", "Decision Tree", "Random Forest"]
    )

    if model_choice == "Linear Regression":
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    elif model_choice == "Polynomial Regression":
        poly = make_pipeline(PolynomialFeatures(degree=2), LinearRegression())
        poly.fit(X_train, y_train)
        y_pred = poly.predict(X_test)
        model = poly

    elif model_choice == "Decision Tree":
        model = DecisionTreeRegressor(max_depth=5)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    elif model_choice == "Random Forest":
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    st.subheader("Enter Features for Prediction")
    inputs = {col: st.number_input(col, value=float(X[col].mean())) for col in X.columns}
    input_df = pd.DataFrame([inputs])

    if st.button("Predict House Price"):
        prediction = model.predict(input_df)[0]
        st.success(f"Predicted House Price: {prediction:.2f}")

    st.subheader("Performance Metrics")
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_test - y_pred))
    r2 = r2_score(y_test, y_pred)

    st.write(f"MSE: {mse:.2f}")
    st.write(f"RMSE: {rmse:.2f}")
    st.write(f"MAE: {mae:.2f}")
    st.write(f"R²: {r2:.2f}")

# ---------------- CLASSIFICATION PAGE ----------------
def classification_page():
    st.header("❤️ Heart Disease Classification Page")
    df = pd.read_csv("heart.csv")  
    X, y = df.drop("target", axis=1), df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Naïve Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "k-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Support Vector Machine": SVC(kernel='rbf', probability=True)
    }

    model_choice = st.sidebar.selectbox("Select Classifier", list(models.keys()))
    clf = models[model_choice]
    clf.fit(X_train, y_train)

    st.subheader("Enter Patient Details")
    inputs = {col: st.number_input(col, value=float(X[col].mean())) for col in X.columns}
    input_df = pd.DataFrame([inputs])

    if st.button("Classify"):
        pred = clf.predict(input_df)[0]
        st.success(f"Prediction: {'Heart Disease' if pred==1 else 'No Heart Disease'}")

    y_pred = clf.predict(X_test)
    st.subheader("Performance Metrics")
    st.write("Accuracy:", accuracy_score(y_test, y_pred))
    st.write("Precision:", precision_score(y_test, y_pred))
    st.write("Recall:", recall_score(y_test, y_pred))
    st.write("F1 Score:", f1_score(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    st.pyplot(fig)

    fpr, tpr, _ = roc_curve(y_test, clf.predict_proba(X_test)[:,1])
    fig2, ax2 = plt.subplots()
    ax2.plot(fpr, tpr, label=f"{model_choice}")
    ax2.plot([0,1],[0,1],'k--')
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend()
    st.pyplot(fig2)

# ---------------- CLUSTERING PAGE ----------------
def clustering_page():
    st.header("👥 Clustering Page")

    # Imports for clustering
    from sklearn.datasets import make_blobs
    from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
    from sklearn.metrics import silhouette_score

    # Example dataset (replace with Mall Customers later)
    X, _ = make_blobs(n_samples=200, centers=3, random_state=42)

    # Dropdown for model selection
    model_choice = st.sidebar.selectbox("Select Clustering Model", ["KMeans", "Hierarchical", "DBSCAN"])

    # Model logic
    if model_choice == "KMeans":
        model = KMeans(n_clusters=3, random_state=42)
        clusters = model.fit_predict(X)

    elif model_choice == "Hierarchical":
        model = AgglomerativeClustering(n_clusters=3)
        clusters = model.fit_predict(X)

    elif model_choice == "DBSCAN":
        model = DBSCAN(eps=0.5, min_samples=5)
        clusters = model.fit_predict(X)

    # Plot clusters
    fig, ax = plt.subplots()
    ax.scatter(X[:, 0], X[:, 1], c=clusters, cmap="viridis")
    st.pyplot(fig)

    # Evaluation
    st.subheader("Cluster Evaluation")
    if len(set(clusters)) > 1 and -1 not in clusters:
        score = silhouette_score(X, clusters)
        st.write("Silhouette Score:", score)
    else:
        st.write("Silhouette Score not available (single cluster or noise only).")

    # Recommendations
    st.write("Marketing Recommendations:")
    st.write("- Cluster 0: Budget-conscious customers")
    st.write("- Cluster 1: Premium customers")
    st.write("- Cluster 2: Mid-range customers")


# ---------------- PCA PAGE ----------------
def pca_page():
    st.header("🔍 PCA & Feature Selection Page")
    data = load_breast_cancer()
    X, y = data.data, data.target

    n_comp = st.sidebar.slider("Select number of components", 2, 10, 5)
    pca = PCA(n_components=n_comp)
    X_pca = pca.fit_transform(X)

    st.write("Explained Variance Ratio:", pca.explained_variance_ratio_)

    fig, ax = plt.subplots()
    ax.plot(np.cumsum(pca.explained_variance_ratio_))
    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Cumulative Explained Variance")
    st.pyplot(fig)
# ---------------- ENSEMBLE PAGE ----------------
def ensemble_page():
    st.header("🤝 Ensemble Learning Page - Credit Card Fraud Detection")
    df = pd.read_csv("creditcard.csv")  

    # Reduce size for deployment
    if len(df) > 20000:
        df = df.sample(n=20000, random_state=42)

    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, StackingClassifier, VotingClassifier
    import xgboost as xgb

    # Base models
    log_reg = LogisticRegression(max_iter=1000)
    rf = RandomForestClassifier(n_estimators=100)
    knn = KNeighborsClassifier()

    models = {
        "Logistic Regression": log_reg,
        "Random Forest": rf,
        "KNN": knn,
        "AdaBoost": AdaBoostClassifier(n_estimators=100),
        "Gradient Boosting": GradientBoostingClassifier(),
        "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss"),
        "Voting Classifier": VotingClassifier(estimators=[
            ('lr', log_reg), ('rf', rf), ('knn', knn)], voting='soft'),
        "Stacking Classifier": StackingClassifier(estimators=[
            ('lr', log_reg), ('rf', rf), ('knn', knn)], final_estimator=LogisticRegression())
    }

    model_choice = st.sidebar.selectbox("Select Ensemble Base Model", list(models.keys()))
    clf = models[model_choice]
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:,1]

    st.subheader("Performance Metrics")
    st.write("Accuracy:", accuracy_score(y_test, y_pred))
    st.write("Precision:", precision_score(y_test, y_pred))
    st.write("Recall:", recall_score(y_test, y_pred))
    st.write("F1 Score:", f1_score(y_test, y_pred))
    st.write("ROC-AUC:", roc_auc_score(y_test, y_proba))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    st.pyplot(fig)

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig2, ax2 = plt.subplots()
    ax2.plot(fpr, tpr, label=f"{model_choice}")
    ax2.plot([0,1],[0,1],'k--')
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(loc="lower right")
    st.pyplot(fig2)

# ---------------- MAIN APP ----------------
def main():
    st.sidebar.title("Navigation Menu")
    page = st.sidebar.radio("Go to:", 
        ["Home", "Regression", "Classification", "Clustering", "PCA & Feature Selection", "Ensemble Learning"])

    if page == "Home":
        home_page()
    elif page == "Regression":
        regression_page()
    elif page == "Classification":
        classification_page()
    elif page == "Clustering":
        clustering_page()
    elif page == "PCA & Feature Selection":
        pca_page()
    elif page == "Ensemble Learning":
        ensemble_page()

if __name__ == "__main__":
    main()
