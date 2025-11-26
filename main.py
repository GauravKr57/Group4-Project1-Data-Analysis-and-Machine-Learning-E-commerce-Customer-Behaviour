import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, RocCurveDisplay
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import seaborn as sns 

sns.set_style("whitegrid")

# Loading the dataset
df = pd.read_csv('customer.csv')



# Separating numerical and categorical columns
numerical_columns = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
if 'PurchaseStatus' in numerical_columns:
    numerical_columns.remove('PurchaseStatus') # Remove target from features
categorical_columns = df.select_dtypes(include=['object']).columns.tolist()

# Impute missing values for numerical columns with the mean and categorical columns with most frequent i.e mode
numerical_imputer = SimpleImputer(strategy='mean')
df[numerical_columns] = numerical_imputer.fit_transform(df[numerical_columns])

categorical_imputer = SimpleImputer(strategy='most_frequent')
df[categorical_columns] = categorical_imputer.fit_transform(df[categorical_columns])

# Handle negative values in numerical columns (replace with column mean)
for col in numerical_columns:
    col_mean = df[col].mean()
    df[col] = df[col].apply(lambda x: x if x >= 0 else col_mean)



# EDA PLOTS

print("\nGenerating EDA Plots...")

# Plot 1: Target Variable Distribution (PurchaseStatus)
plt.figure(figsize=(6, 5))
sns.countplot(x='PurchaseStatus', data=df)
plt.title('Distribution of Purchase Status (Target Variable)')
plt.xlabel('Purchase Status (0: No Purchase, 1: Purchase)')
plt.ylabel('Count')
plt.savefig('target_distribution.png')
plt.close()

# Plot 2: Numerical Feature Distribution (Age)
plt.figure(figsize=(8, 6))
sns.histplot(df['Age'], kde=True, bins=30)
plt.title('Distribution of Customer Age')
plt.xlabel('Age (Years)')
plt.ylabel('Frequency')
plt.savefig('age_distribution.png')
plt.close()

# Plot 3: Categorical Feature Distribution (ProductCategory)
plt.figure(figsize=(10, 6))
sns.countplot(y='ProductCategory', data=df, order=df['ProductCategory'].value_counts().index)
plt.title('Distribution of Product Category')
plt.xlabel('Count')
plt.ylabel('Product Category')
plt.tight_layout()
plt.savefig('product_category_distribution.png')
plt.close()


# 4. Correlation Heatmap
plt.figure(figsize=(12, 10))
# combine numeric features with target for correlation analysis
corr_cols = numerical_columns + ['PurchaseStatus']
corr_matrix = df[corr_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig('heatmap.png')
plt.close()


# 5. Numerical Distributions vs Target (Boxplots)
# Plotting key numeric features to check for outliers and separation
key_numeric_features = ['AnnualIncome', 'Age', 'TimeSpentOnWebsite', 'LastPurchaseDaysAgo', 'CustomerSatisfaction', 'DiscountsAvailed']
plt.figure(figsize=(15, 10))
for i, col in enumerate(key_numeric_features):
    plt.subplot(2, 3, i+1)
    sns.boxplot(x='PurchaseStatus', y=col, data=df, palette='Set2')
    plt.title(f'{col} Distribution by Target')
plt.tight_layout()
plt.savefig('numerical_distribution.png')
plt.close()


# 6. Categorical Conversion Rates (Bar Plots)
# Visualizing which categories have higher purchase probability
plt.figure(figsize=(18, 5))
plot_cats = ['Region', 'ReferralSource', 'CustomerSegment']
for i, col in enumerate(plot_cats):
    if col in df.columns:
        plt.subplot(1, 3, i+1)
        prop_df = df.groupby(col)['PurchaseStatus'].mean().reset_index()
        sns.barplot(x=col, y='PurchaseStatus', data=prop_df, palette='muted')
        plt.title(f'Purchase Probability by {col}')
        plt.ylabel('Conversion Rate')
        plt.ylim(0, 1)
plt.tight_layout()
plt.savefig('categorical_conversions.png')
plt.close()




# FEATURE ENGINEERING


# Using np.divide to prevent Inf values from division by zero
df['AvgSessionDuration'] = np.divide(df['TimeSpentOnWebsite'], df['SessionCount'], out=np.zeros_like(df['TimeSpentOnWebsite'], dtype=float), where=df['SessionCount'] != 0)
df['PagesPerSession'] = np.divide(df['SessionCount'], df['NumberOfPurchases'], out=np.zeros_like(df['SessionCount'], dtype=float), where=df['NumberOfPurchases'] != 0)
df['ClickThroughRate'] = np.divide(df['NumberOfPurchases'], df['SessionCount'], out=np.zeros_like(df['NumberOfPurchases'], dtype=float), where=df['SessionCount'] != 0)

# Interaction between Time Spent and Number of Purchases
df['Engagement'] = df['TimeSpentOnWebsite'] * df['NumberOfPurchases']

# Log transformation of AnnualIncome to reduce skewness
df['AnnualIncome'] = np.log1p(df['AnnualIncome'])

# Customer Lifetime Value (CLV): Interaction between tenure and number of purchases
df['CLV'] = df['CustomerTenureYears'] * df['NumberOfPurchases']

# Update numerical columns list
engineered_features = ['AvgSessionDuration', 'PagesPerSession', 'ClickThroughRate', 'Engagement', 'CLV']
numerical_columns.extend(engineered_features)



# ENCODING CATEGORICAL COLUMNS

# Label Encoding for binary categorical columns 
label_encoder = LabelEncoder()
df['Gender'] = label_encoder.fit_transform(df['Gender'])
df['LoyaltyProgram'] = label_encoder.fit_transform(df['LoyaltyProgram'])

# One-Hot Encoding for multi-class categorical columns
categorical_for_ohe = [col for col in categorical_columns if col not in ['Gender', 'LoyaltyProgram']]
encoder = OneHotEncoder(drop='first', sparse_output=False)
encoded_df = pd.DataFrame(encoder.fit_transform(df[categorical_for_ohe]))
encoded_df.columns = encoder.get_feature_names_out(categorical_for_ohe)

# Combining encoded categorical columns with the numerical columns
cols_to_drop = categorical_columns + ['PurchaseStatus']
df_encoded = pd.concat([df.drop(cols_to_drop, axis=1), encoded_df], axis=1)


# Infinity and Nan Handling before passing to model
cols_to_clean = df_encoded.select_dtypes(include=np.number).columns.tolist()


if df_encoded[cols_to_clean].isnull().values.any():
    df_encoded = df_encoded.fillna(df_encoded[cols_to_clean].mean(numeric_only=True))




# FEATURE SCALING OF NUMERICAL COLUMNS

# Standardize numerical features
scaler = StandardScaler()
cols_to_scale = df_encoded.select_dtypes(include=np.number).columns.tolist()
df_encoded[cols_to_scale] = scaler.fit_transform(df_encoded[cols_to_scale])

# Ensure the target variable is binary (0 or 1)
df['PurchaseStatus'] = df['PurchaseStatus'].astype(int)




# TRAINING AND TESTING AND APPLYING DIFFERENT MODELS


# Prepare features and target 
df_encoded['PurchaseStatus'] = df['PurchaseStatus']
X = df_encoded.drop('PurchaseStatus', axis=1)
y = df['PurchaseStatus']

# Split dataset into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Train Logistic Regression 
log_reg = LogisticRegression(random_state=42, max_iter=1000)
log_reg.fit(X_train, y_train)
y_pred_log_reg = log_reg.predict(X_val)
print("Logistic Regression Evaluation:")
print(classification_report(y_val, y_pred_log_reg))

# Train Random Forest Classifier
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_val)
print("Random Forest Evaluation:")
print(classification_report(y_val, y_pred_rf))

# Train XGBoost Classifier
xgb_model = xgb.XGBClassifier(random_state=42)
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_val)
print("XGBoost Evaluation:")
print(classification_report(y_val, y_pred_xgb))

# Hyperparameter tuning for Random Forest using GridSearchCV
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [5, 10, 15]
}
grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3)
grid_search.fit(X_train, y_train)

# Best parameters and performance for Random Forest
print("Best Parameters for Random Forest:")
print(grid_search.best_params_)
print(f"Best CV score: {grid_search.best_score_}")

# Evaluate the best model on the test set
best_rf_model = grid_search.best_estimator_
y_pred_test = best_rf_model.predict(X_test)
print("Best Random Forest Model Evaluation on Test Set:")
print(classification_report(y_test, y_pred_test))

# Evaluate on ROC-AUC
roc_auc = roc_auc_score(y_test, best_rf_model.predict_proba(X_test)[:, 1])
print(f"ROC-AUC: {roc_auc}")



# MACHINE LEARNING plots

print("\nGenerating Machine Learning Plots...")

# Plot 4: Feature Importance from the Best Random Forest Model
feature_importances = pd.Series(best_rf_model.feature_importances_, index=X_train.columns)
top_features = feature_importances.nlargest(15)

plt.figure(figsize=(8, 8))
sns.barplot(x=top_features.values, y=top_features.index)
plt.title('Top 15 Feature Importances (Random Forest)')
plt.xlabel('Feature Importance Score')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.close()

# Plot 5: ROC Curve for the Best Random Forest Model on the test set
plt.figure(figsize=(8, 8))
RocCurveDisplay.from_estimator(best_rf_model, X_test, y_test)
plt.plot([0, 1], [0, 1], 'k--', label='Baseline (AUC = 0.5)')
plt.title('ROC Curve for Best Random Forest Model')
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR)')
plt.legend()
plt.grid(True)
plt.savefig('roc_curve.png')
plt.close()



print("\nGenerating Combined ROC-AUC Plot...")

# Plot 6: Combined ROC Curve for all three models (Logistic Regression, XGBoost, and Best Random Forest)
plt.figure(figsize=(10, 8))
ax = plt.gca()

# 1. Plot Logistic Regression ROC
log_reg_disp = RocCurveDisplay.from_estimator(log_reg, X_test, y_test, name='Logistic Regression', ax=ax)

# 2. Plot XGBoost ROC
xgb_model_disp = RocCurveDisplay.from_estimator(xgb_model, X_test, y_test, name='XGBoost Classifier', ax=ax)

# 3. Plot Best Random Forest ROC
best_rf_disp = RocCurveDisplay.from_estimator(best_rf_model, X_test, y_test, name='Best Random Forest', ax=ax)

# Add baseline and customize plot
plt.plot([0, 1], [0, 1], 'k--', label='Baseline (AUC = 0.5)')
plt.title('ROC Curve Comparison for Classification Models')
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR)')
plt.legend(loc='lower right')
plt.grid(True)
plt.savefig('all_model_roc_curve.png') 
plt.close()
