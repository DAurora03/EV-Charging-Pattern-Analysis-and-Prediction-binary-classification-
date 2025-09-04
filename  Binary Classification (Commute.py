# Week 2: Binary Classification (Commuter vs Non-Commuter) 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("ev_charging_patterns.csv")

# Drop rows where target is missing
data = df.dropna(subset=["User Type"]).copy()

# Binary Target
data["User Type Binary"] = data["User Type"].apply(lambda x: "Commuter" if x=="Commuter" else "Non-Commuter")

# Feature Engineering
data["Charging Start Time"] = pd.to_datetime(data["Charging Start Time"])
data["Hour"] = data["Charging Start Time"].dt.hour
data["DayOfWeek_Num"] = data["Charging Start Time"].dt.dayofweek
data["IsWeekend"] = data["DayOfWeek_Num"].isin([5, 6]).astype(int)
data["SOC_Diff"] = data["State of Charge (End %)"] - data["State of Charge (Start %)"]

# Keep only strong predictors
features = [
    "Battery Capacity (kWh)", "SOC_Diff", "Charging Duration (hours)",
    "Charging Cost (USD)", "Temperature (°C)", "Hour", "IsWeekend"
]
X = data[features]
y = data["User Type Binary"]

# Encode target
le = LabelEncoder()
y = le.fit_transform(y)  # Commuter=1, Non-Commuter=0

# Handle missing values
imputer = SimpleImputer(strategy="mean")
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Scale numeric features
scaler = StandardScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model: Random Forest Classifier
rf = RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced", random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

# Accuracy & Report
print("Binary Classification Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Binary Classification (Commuter vs Non-Commuter)")
plt.show()
