from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
import joblib
from sklearn.linear_model import LogisticRegression





def modelisation():

    preprocessor=joblib.load("/opt/airflow/data/processed/preprocessor.joblib")

    model_SVC = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', SVC(probability=True))
    ])

    model_RF = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model_GB = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', GradientBoostingClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model_LR=Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            max_iter=1000,
            random_state=42
        ))

    ])

    joblib.dump(
            model_SVC,
            "/opt/airflow/models/modelisation/SVC.joblib"
    )
    joblib.dump(
                model_RF,
                "/opt/airflow/models/modelisation/Random_Forest.joblib"
    )
    joblib.dump(
                model_GB,
                "/opt/airflow/models/modelisation/Gradient_Boosting.joblib"
    )

    joblib.dump(
                model_LR,
                "/opt/airflow/models/modelisation/Logistic_Regression.joblib"
    )


NUMERIC_COLUMNS = [
    "Age",
    "Year_of_Study",
    "Sleep_Hours",
    "Study_Hours_Per_Week",
    "GPA",
    "Social_Media_Hours",
    "Screen_Time_Hours",
    "Financial_Stress",
    "Family_Support",
    "Attendance_Rate",
]

NOMINAL_COLUMNS = ["Gender", "Part_Time_Job", "Previous_Mental_Health_History"]

ORDINAL_COLUMNS = ["Physical_Activity", "Diet_Quality"]

DEFAULT_BEST_PARAMS = {
    "classifier__C": 0.1,
    "classifier__kernel": "linear",
}

DEFAULT_BEST_INFO = {
    "best_model": "SVC",
    "best_cv_f1_macro": 0.7458216454962935,
    "best_params": DEFAULT_BEST_PARAMS,
    "test_accuracy": 0.7684478371501272,
    "test_f1_macro": 0.7681534269556048,
}


def train_best_model(X, y, params=None):
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUMERIC_COLUMNS),
        ("nominal", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), NOMINAL_COLUMNS),
        ("ordinal", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(categories=[
                ["Low", "Moderate", "High"],
                ["Poor", "Average", "Good"],
            ])),
        ]), ORDINAL_COLUMNS),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", SVC(probability=True)),
    ])
    model.set_params(**(params or DEFAULT_BEST_PARAMS))
    model.fit(X, y)
    return model

