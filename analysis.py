import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score, confusion_matrix
import joblib

# ==========================================
# 1. DATA LOADING & PREPROCESSING (VITALS ONLY)
# ==========================================
print("LOADING DATA...")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
column_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']

df = pd.read_csv(url, names=column_names, na_values="?")

# Impute Missing Values (Only 'ca' is needed now, but we keep 'thal' just in case)
df['ca'] = df['ca'].fillna(df['ca'].mode()[0])
df['thal'] = df['thal'].fillna(df['thal'].mode()[0])

# Target Engineering (Binary Classification)
df['target'] = df['num'].apply(lambda x: 1 if x > 0 else 0)

# --- MODIFICATION: DROP COMPLEX CLINICAL FEATURES ---
# We remove 'cp', 'thal', 'slope', 'restecg' to match your Streamlit App inputs.
print("Removing complex clinical features to match App inputs...")
df_clean = df.drop(columns=['num', 'cp', 'thal', 'slope', 'restecg'])

# Feature Engineering
# Since we dropped the categorical columns (cp, thal, slope, restecg), 
# we no longer need One-Hot Encoding. The remaining columns are all numeric or binary.
X = df_clean.drop('target', axis=1)
y = df_clean['target']

print(f"Final Features used for training: {list(X.columns)}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Save Columns
joblib.dump(X.columns, 'model/model_columns.pkl')

# ==========================================
# 2. CLASSIFICATION MODELS WITH DETAILED TUNING
# ==========================================
print("\nRUNNING CLASSIFICATION GRID SEARCH...")
results = []

def evaluate_and_log(model_name, grid_search, X_test, y_test):
    # --- Print ALL Tuning Results ---
    print(f"\n--- {model_name} Tuning Results ---")
    means = grid_search.cv_results_['mean_test_score']
    params = grid_search.cv_results_['params']
    
    sorted_indices = np.argsort(means)[::-1]
    
    for i in sorted_indices:
        print(f"  CV Accuracy: {means[i]:.4f} | Params: {params[i]}")

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    
    # metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    return {
        'Model': model_name,
        'Best Params': str(grid_search.best_params_), 
        'Val (CV) Acc': round(grid_search.best_score_, 4), # Added Validation Score
        'Test Accuracy': round(acc, 4),
        'Precision': round(prec, 4),
        'Recall': round(rec, 4),
        'F1 Score': round(f1, 4),
        'Model_Obj': best_model 
    }

# --- A. Logistic Regression ---
log_params = {
    'C': [0.01, 1, 10],
    'penalty': ['l2'], 
    'solver': ['lbfgs'] 
}
print(" -> Starting Logistic Regression Grid Search...")
log_grid = GridSearchCV(LogisticRegression(max_iter=1000, random_state=42), log_params, cv=5)
log_grid.fit(X_train, y_train)
results.append(evaluate_and_log("Logistic Regression", log_grid, X_test, y_test))

# --- B. Decision Tree ---
dt_params = {
    'max_depth': [3, 5, 10],
    'criterion': ['gini', 'entropy']
}
print(" -> Starting Decision Tree Grid Search...")
dt_grid = GridSearchCV(DecisionTreeClassifier(random_state=42), dt_params, cv=5)
dt_grid.fit(X_train, y_train)
results.append(evaluate_and_log("Decision Tree", dt_grid, X_test, y_test))

# --- C. AdaBoost ---
ada_params = {
    'n_estimators': [50, 100],
    'learning_rate': [0.1, 1.0]
}
print(" -> Starting AdaBoost Grid Search...")
ada_grid = GridSearchCV(AdaBoostClassifier(algorithm='SAMME', random_state=42), ada_params, cv=5)
ada_grid.fit(X_train, y_train)
results.append(evaluate_and_log("AdaBoost", ada_grid, X_test, y_test))

# ==========================================
# 3. SELECT BEST CLASSIFIER & PRINT TABLE
# ==========================================
results_df = pd.DataFrame(results)

# Find model with highest Test Accuracy
best_row = results_df.loc[results_df['Test Accuracy'].idxmax()]
best_model = best_row['Model_Obj']

joblib.dump(best_model, 'model/heart_model.pkl')
print(f"\n🏆 Best Model Selected: {best_row['Model']} (Test Accuracy: {best_row['Test Accuracy']})")

# Print Table
print_df = results_df.drop(columns=['Model_Obj'])
print("\n=== FINAL METRICS TABLE (Validation vs Test) ===")
pd.set_option('display.max_colwidth', None)
print(print_df.to_string(index=False))
print("=================================================\n")
print_df.to_csv("model_metrics.csv", index=False)

# ==========================================
# 4. VISUALIZATIONS
# ==========================================
print("GENERATING PLOTS...")

# --- Plot A: Feature Importance ---
# NOTE: This will now strictly show importance of Vitals (Age, BP, etc.)
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    top_n = 10 
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[indices][:top_n], y=X.columns[indices][:top_n], palette='viridis')
    plt.title(f'Feature Importance (Vitals Only) - {best_model.__class__.__name__}')
    plt.tight_layout()
    plt.savefig('plots/feature_importance.png')
    print(" -> Saved 'feature_importance.png'")

elif hasattr(best_model, 'coef_'):
    importances = best_model.coef_[0]
    indices = np.argsort(np.abs(importances))[::-1]
    top_n = 10
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[indices][:top_n], y=X.columns[indices][:top_n], palette='coolwarm')
    plt.title(f'Feature Coefficients (Vitals Only) - {best_model.__class__.__name__}')
    plt.tight_layout()
    plt.savefig('plots/feature_importance.png')
    print(" -> Saved 'feature_importance.png'")

# --- Plot B: Confusion Matrix ---
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, best_model.predict(X_test))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Healthy', 'Disease'], 
            yticklabels=['Healthy', 'Disease'])
plt.title(f"Confusion Matrix ({best_model.__class__.__name__})")
plt.savefig("plots/confusion_matrix.png")
print(" -> Saved 'confusion_matrix.png'")

# --- Plot C: Decision Tree Visualization ---
if isinstance(best_model, DecisionTreeClassifier):
    plt.figure(figsize=(20, 10))
    plot_tree(best_model, feature_names=list(X.columns), class_names=['Healthy', 'Disease'], filled=True, rounded=True)
    plt.title("Decision Tree Visualization")
    plt.savefig("plots/decision_tree_plot.png")
    print(" -> Saved 'decision_tree_plot.png'")

# ==========================================
# 5. LINEAR REGRESSION TUNING
# ==========================================
print("\nRUNNING RIDGE REGRESSION TUNING...")
# Note: These features are all vitals, so this section works perfectly without changes
reg_features = ['age', 'trestbps', 'thalach']
X_reg = df_clean[reg_features]
y_reg = df_clean['chol']
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

ridge_params = {'alpha': [0.1, 1.0, 10.0, 100.0]}
ridge_grid = GridSearchCV(Ridge(), ridge_params, cv=5, scoring='neg_mean_squared_error')
ridge_grid.fit(X_reg_train, y_reg_train)

# --- Print Ridge Tuning Results ---
print("--- Ridge Regression Tuning Results ---")
means = ridge_grid.cv_results_['mean_test_score'] 
params = ridge_grid.cv_results_['params']

for mean, param in zip(means, params):
    print(f"  Neg MSE: {mean:.2f} | Params: {param}")

best_ridge = ridge_grid.best_estimator_
y_reg_pred = best_ridge.predict(X_reg_test)
rmse = np.sqrt(mean_squared_error(y_reg_test, y_reg_pred))
r2 = r2_score(y_reg_test, y_reg_pred)

print(f"\nFinal Ridge Test RMSE: {rmse:.2f}")
print(f"Final Ridge Test R2: {r2:.4f}")