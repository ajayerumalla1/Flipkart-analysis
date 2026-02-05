import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import seaborn as sns
import os 
import time
import mlflow
import mlflow.sklearn
import optuna
from optuna.integration import MLflowCallback
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier
import joblib

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
nltk.download('stopwords')
nltk.download('wordnet')
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Load data (adjust path as needed)
df = pd.read_csv(r"D:\MLOPS\data.csv")

df.info()
print(df.info())
print("\nShape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())

# Clean column names
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", "_", regex=True)
)

# Drop unwanted columns
df = df.drop(columns=["month", "place_of_review"])

# Handle missing values
df["reviewer_name"] = df["reviewer_name"].fillna(df["reviewer_name"].mode()[0])
df["review_title"] = df["review_title"].fillna("no title")
df["review_text"] = df["review_text"].fillna("")

df["up_votes"] = df["up_votes"].fillna(df["up_votes"].mean())
df["down_votes"] = df["down_votes"].fillna(df["down_votes"].mean())

# Text cleaning
df['review_text'] = df['review_text'].str.lower()
df['review_text'] = df['review_text'].str.replace(r'[^a-z\s]', '', regex=True)

# Efficient text preprocessing
def preprocess_text(text):
    words = text.split()
    processed_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return " ".join(processed_words)

df['review_text'] = df['review_text'].apply(preprocess_text)

# Remove neutral ratings
df = df[df["ratings"] != 3]

# Initialize sentiment column
df["sentiment"] = 0

# Use .loc for safe assignment
for idx in df.index:
    if df.loc[idx, "ratings"] >= 4:
        df.loc[idx, "sentiment"] = 1
    else:
        df.loc[idx, "sentiment"] = 0

print(df.columns)

# Prepare data
X = df[["review_text", "up_votes", "down_votes"]]  # Must be DataFrame for ColumnTransformer
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Define base pipeline (will be updated in objectives)
pipeline = Pipeline([
    ("preprocessor", None),  # Placeholder
    ("model", KNeighborsClassifier())
])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Objective functions (updated to redefine preprocessor with chosen scaler)


def objective_dt(trial):
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=5000), "review_text"),
            ("num", scaler, ["up_votes", "down_votes"]),
        ]
    )
    
    pipeline.set_params(
        preprocessor=preprocessor,
        model=DecisionTreeClassifier(
            criterion=trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
            max_depth=trial.suggest_int("max_depth", 2, 30),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
            max_features=trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
            random_state=42,
        ),
    )
    return cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="accuracy").mean()

def objective_svm(trial):
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    kernel = trial.suggest_categorical("kernel", ["linear", "rbf", "poly", "sigmoid"])
    
    params = {
        "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "kernel": kernel,
    }
    
    if kernel != "linear":
        params["gamma"] = trial.suggest_float("gamma", 1e-4, 1e-1, log=True)
    if kernel == "poly":
        params["degree"] = trial.suggest_int("degree", 2, 5)
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=5000), "review_text"),
            ("num", scaler, ["up_votes", "down_votes"]),
        ]
    )
    
    pipeline.set_params(
        preprocessor=preprocessor,
        model=SVC(**params),
    )
    return cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="accuracy").mean()



def objective_rf(trial):
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=5000), "review_text"),
            ("num", scaler, ["up_votes", "down_votes"]),
        ]
    )
    
    pipeline.set_params(
        preprocessor=preprocessor,
        model=RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 500, 50),
            criterion=trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
            max_depth=trial.suggest_int("max_depth", 5, 40),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            bootstrap=trial.suggest_categorical("bootstrap", [True, False]),
            random_state=42,
            n_jobs=-1,
        ),
    )
    return cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="accuracy").mean()

def objective_gb(trial):
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=5000), "review_text"),
            ("num", scaler, ["up_votes", "down_votes"]),
        ]
    )
    
    pipeline.set_params(
        preprocessor=preprocessor,
        model=GradientBoostingClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 500, 50),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            max_depth=trial.suggest_int("max_depth", 2, 10),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
            max_features=trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            random_state=42,
        ),
    )
    return cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="accuracy").mean()

def objective_xgb(trial):
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=5000), "review_text"),
            ("num", "passthrough", ["up_votes", "down_votes"]),
        ]
    )

    pipeline.set_params(
        preprocessor=preprocessor,
        model=XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 500, 50),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            random_state=42,
            eval_metric="logloss",
            tree_method="hist"
        )
    )

    return cross_val_score(
        pipeline, X_train, y_train,
        cv=skf, scoring="accuracy", error_score="raise"
    ).mean()





# Objectives map
objectives = {
    "DecisionTree": objective_dt,
    "SVM": objective_svm,
    "RandomForest": objective_rf,
    "GradientBoosting": objective_gb,
}

mlflow.set_experiment("telecon_pred6")

# Main loop
results = {}
model_dict = {}
scaler_dict = {}

for model_name, obj_fn in objectives.items():
    print(f"\n--- Optimizing {model_name} ---")
    
    mlflow_cb = MLflowCallback(
        tracking_uri=None,
        metric_name="cv_accuracy",
        mlflow_kwargs={"nested": True}
    )
    
    study = optuna.create_study(direction="maximize")
    
    start_fit = time.time()
    study.optimize(obj_fn, n_trials=10, callbacks=[mlflow_cb])
    fit_time = time.time() - start_fit
    
    print(f"Best CV accuracy for {model_name}: {study.best_value:.4f}")
    best_params = study.best_params
    results[model_name] = {"best_params": best_params, "best_cv_accuracy": study.best_value}
    
    # Rebuild preprocessor and set pipeline for final fit
    scaler_type = best_params["scaler_type"]
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=5000), "review_text"),
            ("num", scaler, ["up_votes", "down_votes"]),
        ]
    )
    
    if model_name == "KNN":
        pipeline.set_params(
            preprocessor=preprocessor,
            model=KNeighborsClassifier(
                n_neighbors=best_params["n_neighbors"],
                weights=best_params["weights"],
                p=best_params["p"]
            )
        )
    elif model_name == "DecisionTree":
        pipeline.set_params(
            preprocessor=preprocessor,
            model=DecisionTreeClassifier(
                criterion=best_params["criterion"],
                max_depth=best_params["max_depth"],
                min_samples_split=best_params["min_samples_split"],
                min_samples_leaf=best_params["min_samples_leaf"],
                max_features=best_params["max_features"],
                random_state=42
            )
        )
    elif model_name == "SVM":
        params = {"kernel": best_params["kernel"], "C": best_params["C"]}
        if best_params["kernel"] in ["rbf", "poly", "sigmoid"]:
            params["gamma"] = best_params["gamma"]
        if best_params["kernel"] == "poly":
            params["degree"] = best_params["degree"]
        pipeline.set_params(
            preprocessor=preprocessor,
            model=SVC(**params)
        )
    elif model_name == "GaussianNB":
        pipeline.set_params(
            preprocessor=preprocessor,
            model=GaussianNB(var_smoothing=best_params["var_smoothing"])
        )
    elif model_name == "RandomForest":
        pipeline.set_params(
            preprocessor=preprocessor,
            model=RandomForestClassifier(
                n_estimators=best_params["n_estimators"],
                criterion=best_params["criterion"],
                max_depth=best_params["max_depth"],
                min_samples_split=best_params["min_samples_split"],
                min_samples_leaf=best_params["min_samples_leaf"],
                max_features=best_params["max_features"],
                bootstrap=best_params["bootstrap"],
                random_state=42,
                n_jobs=-1
            )
        )
    elif model_name == "GradientBoosting":
        pipeline.set_params(
            preprocessor=preprocessor,
            model=GradientBoostingClassifier(
                n_estimators=best_params["n_estimators"],
                learning_rate=best_params["learning_rate"],
                max_depth=best_params["max_depth"],
                min_samples_split=best_params["min_samples_split"],
                min_samples_leaf=best_params["min_samples_leaf"],
                max_features=best_params["max_features"],
                subsample=best_params["subsample"],
                random_state=42
            )
        )
    
    # Train the final model
    pipeline.fit(X_train, y_train)
    
    # Evaluate on test data
    start_test = time.time()
    y_pred = pipeline.predict(X_test)
    test_time = time.time() - start_test
    
    train_acc = pipeline.score(X_train, y_train)
    test_acc = accuracy_score(y_test, y_pred)
    
    print(f"{model_name} Training Accuracy: {train_acc:.4f}, Testing Accuracy: {test_acc:.4f}")
    print(f"{model_name} Fit Time: {fit_time:.2f}s, Test Time: {test_time:.2f}s")
    
    # Save model manually to track model size
    model_path = f"{model_name}_final_model.pkl"
    joblib.dump(pipeline, model_path)
    model_size = os.path.getsize(model_path)
    
    for i, model in enumerate(objectives.keys()):
        model_dict[model] = i
    
    for i, scaler_type in enumerate(['standard', 'minmax']):
        scaler_dict[scaler_type] = i
    
    mlflow.log_metric(f"model_id", model_dict[model_name])
    mlflow.log_metric(f"Scalar_id", scaler_dict[scaler_type])
    mlflow.log_metric(f"train_accuracy", train_acc)
    mlflow.log_metric(f"test_accuracy", test_acc)
    mlflow.log_metric(f"train_time", fit_time)
    mlflow.log_metric(f"test_time", test_time)
    mlflow.log_metric(f"model_size", model_size)
    mlflow.sklearn.log_model(pipeline, name=f"{model_name}iris_model")
    os.remove(model_path)
    
    results[model_name].update({
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "fit_time": fit_time,
        "test_time": test_time,
        "model_size_bytes": model_size
    })
    mlflow.end_run()

# Summary
print("\n--- Summary ---")
for model_name, res in results.items():
    print(f"{model_name}: CV Acc={res['best_cv_accuracy']:.4f}, Train Acc={res['train_accuracy']:.4f}, "
          f"Test Acc={res['test_accuracy']:.4f}, Fit Time={res['fit_time']:.2f}s, "
          f"Model Size={res['model_size_bytes']} bytes")