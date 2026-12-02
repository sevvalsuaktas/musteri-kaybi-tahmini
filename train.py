import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Veri Yükleme ve Temizleme
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df = df.drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical_features = [
    "Contract",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaymentMethod",
]

X = df[numeric_features + categorical_features]
y = df["Churn"]

# Eğitim ve Test Ayrımı (%80 Eğitim, %20 Test)
# stratify=y sayesinde %73-%27 sınıf oranı her iki kümede de korunur
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Ön İşleme (Preprocessing) Adımı
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

# Kıyaslanacak Modeller
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42,
    ),
}

best_model_name = None
best_pipeline = None
best_roc_auc = 0.0
results = []

# Her Modeli Pipeline İçinde Eğit ve Değerlendir
for name, model in models.items():
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    results.append(
        {
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
        }
    )

    # En yüksek ROC-AUC değerini veren modeli seç
    if roc_auc > best_roc_auc:
        best_roc_auc = roc_auc
        best_model_name = name
        best_pipeline = pipeline

# Karşılaştırma Tablosunu Yazdır
results_df = pd.DataFrame(results)
print("\n--- MODEL KARŞILAŞTIRMA SONUÇLARI ---")
print(results_df.to_string(index=False))

# En İyi Modeli Kaydet
joblib.dump(best_pipeline, "churn_model.pkl")
print(f"\nEn iyi model seçildi ve kaydedildi: {best_model_name} (ROC-AUC: {best_roc_auc:.4f})")
print("Oluşturulan dosya: churn_model.pkl")