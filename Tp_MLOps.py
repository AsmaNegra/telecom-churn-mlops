# import joblib
# import pandas as pd
# import numpy as np
# # import matplotlib.pyplot as plt
# # import seaborn as sns
# # from sklearn.ensemble import GradientBoostingClassifier
# # from sklearn.ensemble import RandomForestClassifier
# # from xgboost import XGBClassifier
# # import xgboost as xgb
# from imblearn.over_sampling import SMOTE
# # # Preprocessing and metrics
# from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
# # from sklearn.metrics import (
# #     accuracy_score,
# #     confusion_matrix,
# #     classification_report,
# #     ConfusionMatrixDisplay
# # )

# # # Model selection and validation
# # from sklearn.model_selection import (
# #     train_test_split,
# #     cross_val_score,
# #     KFold,
# #     StratifiedKFold,
# #     GridSearchCV
# # )

# # # Classification models
# # from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeClassifierCV, SGDClassifier
# # from sklearn.svm import SVC
# # from sklearn.neighbors import KNeighborsClassifier
# # from sklearn.tree import DecisionTreeClassifier
# # from sklearn.ensemble import (
# #     RandomForestClassifier,
# #     AdaBoostClassifier,
# #     GradientBoostingClassifier,
# #     BaggingClassifier,
# #     VotingClassifier
# # )
# # from xgboost import XGBClassifier
# # from sklearn.naive_bayes import GaussianNB

# # # Resampling techniques
# from imblearn.combine import SMOTEENN

# # # Statistical tests and feature selection
# from scipy.stats import shapiro, zscore
# # from sklearn import feature_selection, metrics
# from scipy.stats import anderson
# # from sklearn.preprocessing import LabelEncoder
# # from sklearn.linear_model import LogisticRegression
# # from sklearn.svm import SVC
# # from sklearn.tree import DecisionTreeClassifier
# # from sklearn.ensemble import RandomForestClassifier
# # from sklearn.metrics import confusion_matrix, classification_report
# # from sklearn.model_selection import train_test_split
# # from sklearn.preprocessing import StandardScaler
# # from sklearn.naive_bayes import GaussianNB
# # from sklearn.neighbors import KNeighborsClassifier
# # from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
# # from sklearn.neural_network import MLPClassifier
# # from xgboost import XGBClassifier
# # import optuna
# # from sklearn.ensemble import GradientBoostingClassifier
# # from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# # from sklearn.model_selection import train_test_split


# def load_data():
#     X = pd.read_csv('churn-bigml-80.csv')
#     y = pd.read_csv('churn-bigml-20.csv')
#     return X,y

# x,y = load_data()
# if x.empty or y.empty:
#     print("❌ Error: Data loading failed.")
# else:
#     print("✅ Data loaded successfully.")

# # print(x.shape, y.shape)
# # print(x.head())
# # print(y.head())

# # Remove outliers using IQR method for non-normally distributed features this function will called in prepare_data
# def remove_outliers(df, columns):
#     for column in columns:
#         Q1 = df[column].quantile(0.25)
#         Q3 = df[column].quantile(0.75)
#         IQR = Q3 - Q1

#         lower_bound = Q1 - 1.5 * IQR
#         upper_bound = Q3 + 1.5 * IQR

#         df = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

#     return df

# def prepare_data(X,y):
#     print("="*50)
#     print("🔧 Starting data preparation...")
#     print("="*50)

#     print("\n1️⃣ Converting 'Churn' to integer...")
#     X['Churn'] = X['Churn'].astype(int)
#     y['Churn'] = y['Churn'].astype(int)
#     print("✅ Churn conversion successful")

#     print("\n2️⃣ Encoding 'International plan'...")
#     X['International plan'] = X['International plan'].map({'No': 0, 'Yes': 1})
#     y['International plan'] = y['International plan'].map({'No': 0, 'Yes': 1})
#     print(f"✅ International plan encoded (X: {X['International plan'].nunique()} unique values)")

#     print("\n3️⃣ Encoding 'Voice mail plan'...")
#     X['Voice mail plan'] = X['Voice mail plan'].map({'No': 0, 'Yes': 1})
#     y['Voice mail plan'] = y['Voice mail plan'].map({'No': 0, 'Yes': 1})
#     print(f"✅ Voice mail plan encoded (X: {X['Voice mail plan'].nunique()} unique values)")

#     print("\n4️⃣ Loading pre-trained encoders...")
#     encoder_state = joblib.load('encoder_state.pkl')
#     encoder_area = joblib.load('encoder_area.pkl')
#     print("✅ Encoders loaded successfully")

#     print("\n5️⃣ Applying One-Hot Encoding to 'State' and 'Area code'...")
#     encoded_states_X = encoder_state.transform(X[['State']])
#     encoded_states_y = encoder_state.transform(y[['State']])

#     encoded_states_df_X = pd.DataFrame(encoded_states_X, columns=encoder_state.get_feature_names_out(['State']))
#     encoded_states_df_y = pd.DataFrame(encoded_states_y, columns=encoder_state.get_feature_names_out(['State']))

#     encoded_area_X = encoder_area.transform(X[['Area code']])
#     encoded_area_y = encoder_area.transform(y[['Area code']])

#     encoded_area_df_X = pd.DataFrame(encoded_area_X, columns=encoder_area.get_feature_names_out(['Area code']))
#     encoded_area_df_y = pd.DataFrame(encoded_area_y, columns=encoder_area.get_feature_names_out(['Area code']))
#     print("✅ One-Hot Encoding applied successfully")

#     X = X.drop(['State', 'Area code'], axis=1)
#     y = y.drop(['State', 'Area code'], axis=1)
    

#     X = pd.concat([X, encoded_states_df_X, encoded_area_df_X], axis=1)
#     y = pd.concat([y, encoded_states_df_y, encoded_area_df_y], axis=1)

#     # print("X_encoded shape:", X.shape)
#     # print("y_encoded shape:", y.shape)

#     # print("X_encoded :", X)
#     # print("y_encoded :", y)
    
#     print("\n6️⃣ Removing outliers...")

#     #Normality test

#     selected_columns = [
#         'Account length','Total day minutes', 'Total day calls', 'Total day charge',
#         'Total eve minutes', 'Total eve calls', 'Total eve charge',
#         'Total night minutes', 'Total night calls', 'Total night charge',
#         'Total intl minutes', 'Total intl calls', 'Total intl charge'
#     ]

#     selected_normal_columns=[]
#     selected_other_columns=[]
#     for column in selected_columns:
#         result = anderson(X[column])
#         if result.statistic < result.critical_values[2]:  # Comparaison avec le seuil de 5%
#             selected_normal_columns.append(column)
#         else:
#             selected_other_columns.append(column)

#     # Remove outliers using Z-score method for normally distributed features
#     print("Normal columns for Z-score outlier removal:")
#     z_scores = zscore(X[selected_normal_columns])
#     abs_z_scores = np.abs(z_scores)
#     filtered_entries = (abs_z_scores < 3).all(axis=1)
#     # Afficher le nombre d'outliers détectés
#     n_outliers = (~filtered_entries).sum()
#     print(f"Number of outliers detected: {n_outliers}")

#     X = X[filtered_entries]

#     # Vérifier si des données restent après suppression
#     if len(X) == 0:
#         print("❌ Error: All rows removed! No data left after outlier removal.")
#     else:
#         print(f"✅ Outlier removal successful for normal columns. Remaining rows: {len(X)}")

#     print("Other columns for IQR outlier removal:")
#     X = remove_outliers(X, selected_other_columns)
#     print(f"✅ Outlier removal successful for other columns. Remaining rows: {len(X)}")

#     print("="*50)
#     print("\n7️⃣ Feature engineering...")
#     X['Total calls'] = X['Total day calls'] + X['Total eve calls'] + X['Total night calls'] + X['Total intl calls']
#     X['Total charge'] = X['Total day charge'] + X['Total eve charge'] + X['Total night charge'] + X['Total intl charge']

#     y['Total calls'] = y['Total day calls'] + y['Total eve calls'] + y['Total night calls'] + y['Total intl calls']
#     y['Total charge'] = y['Total day charge'] + y['Total eve charge'] + y['Total night charge'] + y['Total intl charge']
#     X['CScalls Rate'] = X['Customer service calls'] / X['Account length']
#     y['CScalls Rate'] = y['Customer service calls'] / y['Account length']
#     print("Removing the most correlated features...")
#     correlated_columns = ['Total day minutes',
#                         'Total eve minutes',
#                         'Total night minutes',
#                         'Total intl minutes',
#                         'Voice mail plan']
#     X.drop(correlated_columns, axis=1, inplace=True)
#     y.drop(correlated_columns, axis=1, inplace=True)
#     print("✅ Feature engineering completed.")


#     return X, y

# X, y = prepare_data(x, y)

# def train_model(X, y):
#     print("="*50)
#     print("🚀 Starting model training...")
#     print("Preparing the splits...")
#     X_train=X.drop(['Churn'],axis=1)
#     y_train=X['Churn']
#     X_test=y.drop(['Churn'],axis=1)
#     y_test=y['Churn']
    
#     print("Balancing the dataset with SMOTE...")
#     desired_ratio = 30 / 70
#     smote_enn = SMOTEENN(sampling_strategy=desired_ratio, random_state=42)
#     X_resampled, y_resampled = smote_enn.fit_resample(X_train, y_train)
#     y_resampled.value_counts()
#     print(X_resampled.head(), y_resampled.head())
#     print("✅ Dataset balanced successfully.")

#     scaler = joblib.load('scaler.pkl')
#     X_train_scaled = scaler.transform(X_resampled)
#     X_test_scaled = scaler.transform(X_test)
#     print(X_train_scaled.head(), y_test_scaled.head())
#     print("✅ Data scaling completed.")
    
#     return X_resampled, y_resampled, X_test_scaled, y_test

# train_model(X, y)