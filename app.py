import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# 1. BEFORE: Baseline Logistic Regression (trained on X_train_tfidf)
baseline_lr = models["Logistic Regression"]
y_train_base = baseline_lr.predict(X_train_tfidf)
y_test_base = baseline_lr.predict(X_test_tfidf)

# 2. AFTER: Tuned Logistic Regression (uses the same X_train and X_test—no re-cleaning!)
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
])

param_grid = {
    "tfidf__max_features": [3000, 5000, 8000],
    "clf__C": [0.1, 1, 10, 50],
}

grid = GridSearchCV(pipe, param_grid, scoring="f1", cv=5, n_jobs=-1)
grid.fit(X_train, y_train)

y_train_tuned = grid.predict(X_train)
y_test_tuned = grid.predict(X_test)

# 3. Train vs. Test Accuracy Table
acc_df = pd.DataFrame([
    {
        "Stage": "Before (Baseline LR)",
        "Train Accuracy": round(accuracy_score(y_train, y_train_base), 4),
        "Test Accuracy": round(accuracy_score(y_test, y_test_base), 4),
    },
    {
        "Stage": "After (Tuned LR)",
        "Train Accuracy": round(accuracy_score(y_train, y_train_tuned), 4),
        "Test Accuracy": round(accuracy_score(y_test, y_test_tuned), 4),
    },
]).set_index("Stage")

print("Best Parameters:", grid.best_params_)
print("\n=== ACCURACY COMPARISON (BEFORE vs. AFTER) ===")
print(acc_df)

# 4. Detailed Classification Reports
print("\n=== BEFORE: BASELINE LOGISTIC REGRESSION ===")
print(classification_report(y_test, y_test_base, target_names=["Ham", "Spam"]))

print("=== AFTER: TUNED LOGISTIC REGRESSION ===")
print(classification_report(y_test, y_test_tuned, target_names=["Ham", "Spam"]))

# 5. Side-by-Side Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, preds, title in zip(
    axes,
    [y_test_base, y_test_tuned],
    ["Before: Baseline LR", "After: Tuned LR"]
):
    ConfusionMatrixDisplay.from_predictions(
        y_test, preds, display_labels=["Ham", "Spam"], cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(title, fontweight="bold")

plt.tight_layout()
plt.show()

# 6. Export Final Model & Vectorizer for Streamlit
final_vectorizer = grid.best_estimator_.named_steps["tfidf"]
final_model = grid.best_estimator_.named_steps["clf"]

joblib.dump(final_model, "model.joblib")
joblib.dump(final_vectorizer, "vectorizer.joblib")
