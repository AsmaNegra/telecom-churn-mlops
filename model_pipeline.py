import joblib
import pickle
import pandas as pd
import numpy as np
from imblearn.combine import SMOTEENN
from scipy.stats import zscore
from scipy.stats import anderson
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def load_data(x_path, y_path):
    x = pd.read_csv(x_path)
    y = pd.read_csv(y_path)
    return x, y


def data_transformation(X, y):
    X["Churn"] = X["Churn"].astype(int)
    y["Churn"] = y["Churn"].astype(int)

    X["International plan"] = X["International plan"].map({"No": 0, "Yes": 1})
    y["International plan"] = y["International plan"].map({"No": 0, "Yes": 1})

    X["Voice mail plan"] = X["Voice mail plan"].map({"No": 0, "Yes": 1})
    y["Voice mail plan"] = y["Voice mail plan"].map({"No": 0, "Yes": 1})

    encoder_state = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder_area = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    print("✅ Encoders loaded successfully")

    print("\n5️⃣ Applying One-Hot Encoding to 'State' and 'Area code'...")
    encoded_states_X = encoder_state.transform(X[["State"]])
    encoded_states_y = encoder_state.transform(y[["State"]])

    encoded_states_df_X = pd.DataFrame(
    encoded_states_X,
    columns=encoder_state.get_feature_names_out(["State"]),
    )
    encoded_states_df_y = pd.DataFrame(
        encoded_states_y,
        columns=encoder_state.get_feature_names_out(["State"]),
    )

    encoded_area_X = encoder_area.transform(X[["Area code"]])
    encoded_area_y = encoder_area.transform(y[["Area code"]])

    encoded_area_df_X = pd.DataFrame(
        encoded_area_X,
        columns=encoder_area.get_feature_names_out(["Area code"]),
    )

    encoded_area_df_y = pd.DataFrame(
        encoded_area_y,
        columns=encoder_area.get_feature_names_out(["Area code"]),
    )
    print("✅ One-Hot Encoding applied successfully")

    X = X.drop(["State", "Area code"], axis=1)
    y = y.drop(["State", "Area code"], axis=1)

    X = pd.concat([X, encoded_states_df_X, encoded_area_df_X], axis=1)
    y = pd.concat([y, encoded_states_df_y, encoded_area_df_y], axis=1)

    return X, y


def remove_outliers_normal(X):
    selected_columns = [
        "Account length",
        "Total day minutes",
        "Total day calls",
        "Total day charge",
        "Total eve minutes",
        "Total eve calls",
        "Total eve charge",
        "Total night minutes",
        "Total night calls",
        "Total night charge",
        "Total intl minutes",
        "Total intl calls",
        "Total intl charge",
    ]

    selected_normal_columns = []
    selected_other_columns = []

    # Split columns into normally distributed and others
    for col in selected_columns:
        result = anderson(X[col])
        if result.statistic < result.critical_values[2]:  # Use the same result object
            selected_normal_columns.append(col)
        else:
            selected_other_columns.append(col)

    if selected_normal_columns:
        z_scores = zscore(X[selected_normal_columns])
        X = X[(np.abs(z_scores) < 3).all(axis=1)]

    return X, selected_other_columns


def remove_outliers_other(df, columns):
    for column in columns:
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        df = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

    return df


selected_columns = [
    "Account length",
    "Total day minutes",
    "Total day calls",
    "Total day charge",
    "Total eve minutes",
    "Total eve calls",
    "Total eve charge",
    "Total night minutes",
    "Total night calls",
    "Total night charge",
    "Total intl minutes",
    "Total intl calls",
    "Total intl charge",
]


def feature_engineering(X, y):
    X["Total calls"] = (
            X["Total day calls"]
            + X["Total eve calls"]
            + X["Total night calls"]
            + X["Total intl calls"]
    )
    X["Total charge"] = (
            X["Total day charge"]
            + X["Total eve charge"]
            + X["Total night charge"]
            + X["Total intl charge"]
    )

    y["Total calls"] = (
            y["Total day calls"]
            + y["Total eve calls"]
            + y["Total night calls"]
            + y["Total intl calls"]
    )
    y["Total charge"] = (
            y["Total day charge"]
            + y["Total eve charge"]
            + y["Total night charge"]
            + y["Total intl charge"]
    )
    X["CScalls Rate"] = X["Customer service calls"] / X["Account length"]
    y["CScalls Rate"] = y["Customer service calls"] / y["Account length"]

    correlated_columns = [
        "Total day minutes",
        "Total eve minutes",
        "Total night minutes",
        "Total intl minutes",
        "Voice mail plan",
    ]
    X.drop(correlated_columns, axis=1, inplace=True)
    y.drop(correlated_columns, axis=1, inplace=True)

    return X, y


def prepare_data(X, y):
    X_train = X.drop(["Churn"], axis=1)
    y_train = X["Churn"]
    X_test = y.drop(["Churn"], axis=1)
    y_test = y["Churn"]

    desired_ratio = 30 / 70
    smote_enn = SMOTEENN(sampling_strategy=desired_ratio, random_state=42)
    X_resampled, y_resampled = smote_enn.fit_resample(X_train, y_train)

    scaler = StandardScaler()
    X_train_scaled = scaler.transform(X_resampled)
    X_test_scaled = scaler.transform(X_test)

    return X_resampled, y_resampled, X_test, y_test, X_train_scaled, X_test_scaled


def load_and_prepare_pipeline():
    print("Chargement des données...")
    X, y = load_data()

    print("Transformation des données...")
    X, y = data_transformation(X, y)

    print("Traitement des outliers...")
    X, other_columns = remove_outliers_normal(X)
    X = remove_outliers_other(X, other_columns)

    print("Feature engineering...")
    X, y = feature_engineering(X, y)

    print("Préparation finale des données...")
    X_resampled, y_resampled, X_test, y_test, X_train_scaled, X_test_scaled = prepare_data(X, y)

    return X_resampled, y_resampled, X_test, y_test, X_train_scaled, X_test_scaled


def train_model(X_train_scaled, y_resampled):
    best_xgb_model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.010456615064309005,
        max_depth=6,
        min_child_weight=1,
        subsample=0.9770655750185249,
        colsample_bytree=0.9963810297134166,
        gamma=4.089657707682731,
        objective='binary:logistic',
        eval_metric='logloss'
    )

    best_xgb_model.fit(X_train_scaled, y_resampled)

    return best_xgb_model


def evaluate_model(best_xgb_model, X_test_scaled, y_test):
    y_pred = best_xgb_model.predict(X_test_scaled)
    print("- Classification Report:")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    acc = accuracy_score(y_test, y_pred)
    print(f" Accuracy: {acc:.4f}")
    return acc


def load_data_only():
    return load_data()


def prepare_data_only():
    return load_and_prepare_pipeline()


def save_model(XGBoost_best_model, scaler, encoder_state, encoder_area, prefix="XGBoost"):
    with open(f"{prefix}.pkl", "wb") as f:
        pickle.dump(XGBoost_best_model, f)
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("encoder_state.pkl", "wb") as f:
        pickle.dump(encoder_state, f)
    with open("encoder_area.pkl", "wb") as f:
        pickle.dump(encoder_area, f)
    print("✅ Modèle et préprocesseurs sauvegardés.")


def load_model(prefix="XGBoost"):
    with open(f"{prefix}.pkl", "rb") as f:
        XGBoost_best_model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("encoder_state.pkl", "rb") as f:
        encoder_state = pickle.load(f)
    with open("encoder_area.pkl", "rb") as f:
        encoder_area = pickle.load(f)

    return XGBoost_best_model, scaler, encoder_state, encoder_area




























# X, y = load_data()
# X, y = data_transformation(X, y)
# arr = remove_outliers_normal(X)
# X = remove_outliers_other(arr[0], arr[1])
#
# X, y = feature_engineering(X, y)
#
# X_resampled, y_resampled, X_test, y_test, X_train_scaled, X_test_scaled = prepare_data(X, y)
# best_xgb_model = train_model(X_train_scaled, y_resampled)
# acc = evaluate_model(best_xgb_model, X_test_scaled, y_test)
# print(best_xgb_model)
# print(acc)
# # print(X_resampled.shape)
# # print(y_resampled.shape)
# # print(X_test_scaled.shape)
# # print(X_train_scaled.shape)
# scaler = joblib.load('scaler.pkl')
# encoder_state = joblib.load('encoder_state.pkl')
# encoder_area = joblib.load('encoder_area.pkl')
# save_model(best_xgb_model, scaler, encoder_state, encoder_area)
# XGBoost_best_model, scaler, encoder_state, encoder_area = load_model(prefix="XGBoost")
# print(XGBoost_best_model)
