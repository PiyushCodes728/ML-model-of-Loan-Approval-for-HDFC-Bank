# =========================
# Section 1: Importing Libraries
# =========================
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from imblearn.over_sampling import SMOTE   # pip install imbalanced-learn
import matplotlib.pyplot as plt

# =========================
# Section 2: Preprocessing & Feature Engineering
# =========================
df = pd.read_csv("train_u6lujuX_CVtuZ9i (1).csv")

df.drop(columns=["Loan_ID"], inplace=True)

X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"].map({'Y': 1, 'N': 0})

cat_cols = X.select_dtypes(include=["object"]).columns
num_cols = X.select_dtypes(include=[np.number]).columns

num_imputer = SimpleImputer(strategy="mean")
cat_imputer = SimpleImputer(strategy="most_frequent")
X[num_cols] = num_imputer.fit_transform(X[num_cols])
X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])

X["TotalIncome"] = X["ApplicantIncome"] + X["CoapplicantIncome"]

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_encoded = pd.DataFrame(
    encoder.fit_transform(X[cat_cols]),
    columns=encoder.get_feature_names_out(cat_cols),
    index=X.index
)

X_final = pd.concat([X[num_cols], X_encoded, X[["TotalIncome"]]], axis=1)

# Feature selection for top 12 important features
fs = SelectKBest(mutual_info_classif, k=12)
X_selected = fs.fit_transform(X_final, y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_selected)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Handle class imbalance with SMOTE
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)

# Section 3: Modeling with Naive Bayes
nb_model = GaussianNB()
nb_model.fit(X_train_sm, y_train_sm)
nb_preds = nb_model.predict(X_test)
nb_probs = nb_model.predict_proba(X_test)[:, 1] 

nb_acc = accuracy_score(y_test, nb_preds)
print(f"Naive Bayes boosted accuracy: {nb_acc:.3f}")

pd.DataFrame(X_scaled).to_csv("preprocessed_loan_data_scaled.csv", index=False)
print("Preprocessed dataset saved as 'preprocessed_loan_data_scaled.csv'")

# Section 4: Results Visualization

#Confusion Matrix
cm = confusion_matrix(y_test, nb_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Rejected (0)", "Approved (1)"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix - Naive Bayes")
plt.show()

#Predicted Probability Distribution
plt.figure(figsize=(6,4))
plt.hist(nb_probs, bins=20, color='orange', edgecolor='black')
plt.title("Distribution of Predicted Probabilities")
plt.xlabel("Predicted Probability of Loan Approval (Y)")
plt.ylabel("Frequency")
plt.grid(alpha=0.3)
plt.show()

#Pie Chart of Predicted Classes
plt.figure(figsize=(4,4))
class_counts = pd.Series(nb_preds).value_counts()
plt.pie(class_counts, labels=["Rejected (0)", "Approved (1)"], autopct='%1.1f%%', colors=['lightcoral', 'lightgreen'])
plt.title("Predicted Class Distribution")
plt.show()
