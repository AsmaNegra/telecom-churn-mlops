"""
=============================================================================
API FastAPI pour la Prédiction de Churn - Atelier 4 MLOps
=============================================================================
Cette API expose les fonctionnalités du modèle XGBoost entraîné pour prédire
le churn des clients Telecom.

Endpoints disponibles:
- GET  /           : Page d'accueil
- GET  /health     : Vérification de l'état de l'API
- POST /predict    : Prédiction de churn pour un client
- POST /retrain    : Réentraînement du modèle (simulé)

Auteur: Atelier MLOps
Date: Décembre 2025
=============================================================================
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import pickle
import pandas as pd
import numpy as np
import os
from typing import Optional, Dict, Any
import traceback

# =============================================================================
# ÉTAPE 1: Initialisation de l'application FastAPI
# =============================================================================
app = FastAPI(
    title="Churn Prediction API",
    description="""
    ## API de Prédiction de Churn - Telecom
    
    Cette API permet de:
    * **Prédire** si un client va churner ou non
    * **Vérifier** l'état de santé de l'API
    * **Réentraîner** le modèle avec de nouveaux hyperparamètres
    
    Le modèle utilisé est **XGBoost** optimisé avec Optuna.
    """,
    version="1.0.0",
    contact={"name": "MLOps Team", "email": "mlops@example.com"},
)

# Ajouter CORS pour permettre les requêtes depuis le frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# ÉTAPE 2: Définition des modèles Pydantic pour la validation des données
# =============================================================================


class CustomerData(BaseModel):
    """
    Modèle de données pour les informations client.
    Tous les champs correspondent aux features utilisées dans le dataset.
    """

    # Informations de compte
    State: str = Field(
        ..., description="État du client (ex: 'TX', 'CA', 'NY')", example="TX"
    )
    Account_Length: int = Field(
        ..., description="Durée du compte en jours", example=128
    )
    Area_Code: int = Field(
        ..., description="Code de zone (408, 415 ou 510)", example=415
    )

    # Plan souscrit
    International_Plan: str = Field(
        ..., description="Plan international ('Yes' ou 'No')", example="No"
    )
    Voice_Mail_Plan: str = Field(
        ..., description="Plan messagerie vocale ('Yes' ou 'No')", example="Yes"
    )

    # Messages vocaux
    Number_Vmail_Messages: int = Field(
        ..., description="Nombre de messages vocaux", example=25
    )

    # Appels et charges - Jour
    Total_Day_Minutes: float = Field(
        ..., description="Minutes d'appels de jour", example=265.1
    )
    Total_Day_Calls: int = Field(
        ..., description="Nombre d'appels de jour", example=110
    )
    Total_Day_Charge: float = Field(
        ..., description="Frais d'appels de jour", example=45.07
    )

    # Appels et charges - Soir
    Total_Eve_Minutes: float = Field(
        ..., description="Minutes d'appels du soir", example=197.4
    )
    Total_Eve_Calls: int = Field(..., description="Nombre d'appels du soir", example=99)
    Total_Eve_Charge: float = Field(
        ..., description="Frais d'appels du soir", example=16.78
    )

    # Appels et charges - Nuit
    Total_Night_Minutes: float = Field(
        ..., description="Minutes d'appels de nuit", example=244.7
    )
    Total_Night_Calls: int = Field(
        ..., description="Nombre d'appels de nuit", example=91
    )
    Total_Night_Charge: float = Field(
        ..., description="Frais d'appels de nuit", example=11.01
    )

    # Appels et charges - International
    Total_Intl_Minutes: float = Field(
        ..., description="Minutes d'appels internationaux", example=10.0
    )
    Total_Intl_Calls: int = Field(
        ..., description="Nombre d'appels internationaux", example=3
    )
    Total_Intl_Charge: float = Field(
        ..., description="Frais d'appels internationaux", example=2.70
    )

    # Service client
    Customer_Service_Calls: int = Field(
        ..., description="Nombre d'appels au service client", example=1
    )

    class Config:
        json_schema_extra = {
            "example": {
                "State": "TX",
                "Account_Length": 128,
                "Area_Code": 415,
                "International_Plan": "No",
                "Voice_Mail_Plan": "Yes",
                "Number_Vmail_Messages": 25,
                "Total_Day_Minutes": 265.1,
                "Total_Day_Calls": 110,
                "Total_Day_Charge": 45.07,
                "Total_Eve_Minutes": 197.4,
                "Total_Eve_Calls": 99,
                "Total_Eve_Charge": 16.78,
                "Total_Night_Minutes": 244.7,
                "Total_Night_Calls": 91,
                "Total_Night_Charge": 11.01,
                "Total_Intl_Minutes": 10.0,
                "Total_Intl_Calls": 3,
                "Total_Intl_Charge": 2.70,
                "Customer_Service_Calls": 1,
            }
        }


class PredictionResponse(BaseModel):
    """Modèle de réponse pour les prédictions"""

    prediction: str = Field(..., description="Résultat: 'Churn' ou 'No Churn'")
    probability: float = Field(..., description="Probabilité de churn (0-1)")
    confidence: str = Field(..., description="Confiance en pourcentage")
    details: Dict[str, Any] = Field(default={}, description="Détails supplémentaires")


class RetrainRequest(BaseModel):
    """Modèle pour les requêtes de réentraînement"""

    hyperparameters: Optional[Dict[str, Any]] = Field(
        default=None, description="Hyperparamètres pour le réentraînement"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "hyperparameters": {
                    "n_estimators": 200,
                    "learning_rate": 0.1,
                    "max_depth": 6,
                }
            }
        }


class HealthResponse(BaseModel):
    """Modèle de réponse pour le health check"""

    status: str
    model_loaded: bool
    scaler_loaded: bool
    encoders_loaded: bool


# =============================================================================
# ÉTAPE 3: Variables globales pour le modèle et les préprocesseurs
# =============================================================================
model = None
scaler = None
encoder_state = None
encoder_area = None


# =============================================================================
# ÉTAPE 4: Chargement du modèle et des préprocesseurs au démarrage
# =============================================================================
@app.on_event("startup")
def load_model_and_preprocessors():
    """
    Charge le modèle XGBoost et tous les préprocesseurs (scaler, encoders)
    au démarrage de l'application.
    """
    global model, scaler, encoder_state, encoder_area

    try:
        print("=" * 60)
        print("🚀 Démarrage de l'API Churn Prediction")
        print("=" * 60)

        # Charger le modèle XGBoost
        if os.path.exists("XGBoost.pkl"):
            model = joblib.load("XGBoost.pkl")
            # Fix pour compatibilité entre versions de XGBoost
            if hasattr(model, "use_label_encoder"):
                delattr(model, "use_label_encoder")
            print("✅ Modèle XGBoost chargé avec succès")
        else:
            print("⚠️ Fichier XGBoost.pkl non trouvé")
            model = None

        # Charger le scaler
        if os.path.exists("scaler.pkl"):
            scaler = joblib.load("scaler.pkl")
            print("✅ Scaler chargé avec succès")
        else:
            print("⚠️ Fichier scaler.pkl non trouvé")
            scaler = None

        # Charger l'encoder pour State
        if os.path.exists("encoder_state.pkl"):
            encoder_state = joblib.load("encoder_state.pkl")
            print("✅ Encoder State chargé avec succès")
        else:
            print("⚠️ Fichier encoder_state.pkl non trouvé")
            encoder_state = None

        # Charger l'encoder pour Area code
        if os.path.exists("encoder_area.pkl"):
            encoder_area = joblib.load("encoder_area.pkl")
            print("✅ Encoder Area Code chargé avec succès")
        else:
            print("⚠️ Fichier encoder_area.pkl non trouvé")
            encoder_area = None

        print("=" * 60)
        print("🎉 Initialisation terminée!")
        print("=" * 60)

    except Exception as e:
        print(f"❌ Erreur lors du chargement: {str(e)}")
        print(traceback.format_exc())


# =============================================================================
# ÉTAPE 5: Fonction de prétraitement des données
# =============================================================================
def preprocess_input_data(data: dict) -> np.ndarray:
    """
    Prétraite les données d'entrée pour correspondre au format attendu par le modèle.

    Cette fonction effectue:
    1. Conversion en DataFrame
    2. Encodage binaire des plans (Yes/No -> 1/0)
    3. OneHot Encoding pour State et Area code
    4. Feature engineering (Total calls, Total charge, CScalls Rate)
    5. Suppression des colonnes corrélées
    6. Scaling avec StandardScaler

    Args:
        data: Dictionnaire contenant les données client

    Returns:
        np.ndarray: Données prétraitées et scalées
    """
    # 1. Créer un DataFrame avec les données
    input_df = pd.DataFrame(
        [
            {
                "Account length": data["Account_Length"],
                "Number vmail messages": data["Number_Vmail_Messages"],
                "Total day minutes": data["Total_Day_Minutes"],
                "Total day calls": data["Total_Day_Calls"],
                "Total day charge": data["Total_Day_Charge"],
                "Total eve minutes": data["Total_Eve_Minutes"],
                "Total eve calls": data["Total_Eve_Calls"],
                "Total eve charge": data["Total_Eve_Charge"],
                "Total night minutes": data["Total_Night_Minutes"],
                "Total night calls": data["Total_Night_Calls"],
                "Total night charge": data["Total_Night_Charge"],
                "Total intl minutes": data["Total_Intl_Minutes"],
                "Total intl calls": data["Total_Intl_Calls"],
                "Total intl charge": data["Total_Intl_Charge"],
                "Customer service calls": data["Customer_Service_Calls"],
                "International plan": data["International_Plan"],
                "Voice mail plan": data["Voice_Mail_Plan"],
                "State": data["State"],
                "Area code": data["Area_Code"],
            }
        ]
    )

    print(f"📊 Données d'entrée: {input_df.shape}")

    # 2. Encodage binaire des plans (Yes/No -> 1/0)
    input_df["International plan"] = input_df["International plan"].map(
        {"Yes": 1, "No": 0}
    )
    input_df["Voice mail plan"] = input_df["Voice mail plan"].map({"Yes": 1, "No": 0})

    # 3. OneHot Encoding pour State
    encoded_state = encoder_state.transform(input_df[["State"]])
    encoded_state_df = pd.DataFrame(
        encoded_state, columns=encoder_state.get_feature_names_out(["State"])
    )

    # 4. OneHot Encoding pour Area code
    input_df["Area code"] = input_df["Area code"].astype(str)  # Convertir en string
    encoded_area = encoder_area.transform(input_df[["Area code"]])
    encoded_area_df = pd.DataFrame(
        encoded_area, columns=encoder_area.get_feature_names_out(["Area code"])
    )

    # 5. Supprimer les colonnes originales State et Area code
    input_df = input_df.drop(["State", "Area code"], axis=1)

    # 6. Ajouter les colonnes encodées
    input_df = pd.concat(
        [
            input_df.reset_index(drop=True),
            encoded_state_df.reset_index(drop=True),
            encoded_area_df.reset_index(drop=True),
        ],
        axis=1,
    )

    # 7. Feature Engineering (comme dans le notebook)
    input_df["Total calls"] = (
        input_df["Total day calls"]
        + input_df["Total eve calls"]
        + input_df["Total night calls"]
        + input_df["Total intl calls"]
    )

    input_df["Total charge"] = (
        input_df["Total day charge"]
        + input_df["Total eve charge"]
        + input_df["Total night charge"]
        + input_df["Total intl charge"]
    )

    input_df["CScalls Rate"] = (
        input_df["Customer service calls"] / input_df["Account length"]
    )

    # 8. Supprimer les colonnes corrélées (comme dans le notebook)
    correlated_columns = [
        "Total day minutes",
        "Total eve minutes",
        "Total night minutes",
        "Total intl minutes",
        "Voice mail plan",
    ]

    for col in correlated_columns:
        if col in input_df.columns:
            input_df = input_df.drop(col, axis=1)

    print(f"📊 Features après prétraitement: {input_df.shape[1]} colonnes")

    # 9. Déterminer le nombre de features attendu par le scaler
    n_features_expected = scaler.n_features_in_
    print(f"📊 Le scaler attend {n_features_expected} features")

    if n_features_expected == 14:
        # Le modèle a été entraîné sur les 14 features importantes
        XGB_features = [
            "Total charge",
            "Area code_415",
            "Area code_408",
            "Customer service calls",
            "Area code_510",
            "Total intl calls",
            "International plan",
            "Number vmail messages",
            "State_SC",
            "State_TX",
            "State_MT",
            "Total intl charge",
            "State_IL",
            "CScalls Rate",
        ]

        # S'assurer que toutes les colonnes existent (mettre 0 si absente)
        for col in XGB_features:
            if col not in input_df.columns:
                input_df[col] = 0

        # Ne garder que les 14 features dans le bon ordre
        input_df = input_df[XGB_features]
        print(f"📊 Mode 14 features sélectionné")
    else:
        # Le modèle a été entraîné sur toutes les features (69)
        # Ne pas faire de sélection, garder toutes les colonnes
        print(f"📊 Mode {n_features_expected} features (toutes)")

    print(f"📊 Features finales: {input_df.shape[1]} colonnes")
    print(f"📊 Colonnes: {list(input_df.columns)}")

    # 10. Scaling avec StandardScaler
    input_scaled = scaler.transform(input_df.values)

    return input_scaled


# =============================================================================
# ÉTAPE 6: Endpoints de l'API
# =============================================================================


@app.get("/", tags=["Accueil"])
def read_root():
    """
    Page d'accueil de l'API.

    Retourne un message de bienvenue et des informations sur l'API.
    """
    return {
        "message": "🎉 Bienvenue sur l'API de Prédiction de Churn!",
        "description": "API pour prédire le churn des clients Telecom",
        "version": "1.0.0",
        "endpoints": {
            "GET /": "Cette page",
            "GET /health": "Vérification de l'état de l'API",
            "POST /predict": "Prédiction de churn pour un client",
            "POST /retrain": "Réentraînement du modèle",
            "GET /docs": "Documentation Swagger UI",
        },
        "status": "active",
    }


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check():
    """
    Vérifie l'état de santé de l'API.

    Retourne le statut de chargement du modèle et des préprocesseurs.
    """
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        model_loaded=model is not None,
        scaler_loaded=scaler is not None,
        encoders_loaded=(encoder_state is not None and encoder_area is not None),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prédiction"])
def predict(data: CustomerData):
    """
    Prédit si un client va churner ou non.

    Cette endpoint:
    1. Valide les données d'entrée
    2. Prétraite les données (encoding, scaling, feature engineering)
    3. Effectue la prédiction avec le modèle XGBoost
    4. Retourne la prédiction avec la probabilité de churn

    Args:
        data: Données du client (CustomerData)

    Returns:
        PredictionResponse: Prédiction et probabilité de churn

    Raises:
        HTTPException: Si le modèle n'est pas chargé ou si une erreur survient
    """
    # Vérifier que le modèle est chargé
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle n'est pas chargé. Veuillez redémarrer l'API.",
        )

    if scaler is None or encoder_state is None or encoder_area is None:
        raise HTTPException(
            status_code=503,
            detail="Les préprocesseurs ne sont pas chargés. Veuillez redémarrer l'API.",
        )

    try:
        print("=" * 60)
        print("🎯 Nouvelle requête de prédiction")
        print("=" * 60)
        print(f"📥 Données reçues: {data.model_dump()}")

        # Prétraiter les données
        input_scaled = preprocess_input_data(data.model_dump())
        print(f"📊 Shape après prétraitement: {input_scaled.shape}")

        # Faire la prédiction
        prediction = model.predict(input_scaled)
        probability = model.predict_proba(input_scaled)

        # Extraire les résultats
        churn_probability = float(probability[0][1])
        no_churn_probability = float(probability[0][0])
        prediction_label = "Churn" if prediction[0] == 1 else "No Churn"

        print(f"✅ Prédiction: {prediction_label}")
        print(f"✅ Probabilité de churn: {churn_probability:.2%}")
        print("=" * 60)

        return PredictionResponse(
            prediction=prediction_label,
            probability=round(churn_probability, 4),
            confidence=f"{churn_probability:.2%}",
            details={
                "churn_probability": round(churn_probability, 4),
                "no_churn_probability": round(no_churn_probability, 4),
                "model": "XGBoost",
                "state": data.State,
                "customer_service_calls": data.Customer_Service_Calls,
            },
        )

    except Exception as e:
        print(f"❌ Erreur lors de la prédiction: {str(e)}")
        print(traceback.format_exc())
        raise HTTPException(
            status_code=400, detail=f"Erreur lors de la prédiction: {str(e)}"
        )


@app.post("/retrain", tags=["Entraînement"])
def retrain(data: RetrainRequest):
    """
    Endpoint pour réentraîner le modèle (simulation).

    Dans un environnement de production, cet endpoint déclencherait
    un pipeline de réentraînement avec les nouveaux hyperparamètres.

    Args:
        data: Hyperparamètres pour le réentraînement

    Returns:
        dict: Confirmation du réentraînement
    """
    try:
        hyperparams = data.hyperparameters or {}

        print("=" * 60)
        print("🔄 Demande de réentraînement reçue")
        print(f"📋 Hyperparamètres: {hyperparams}")
        print("=" * 60)

        # Dans un vrai scénario, on déclencherait ici le réentraînement
        # Par exemple: appeler un job Airflow, lancer un script, etc.

        return {
            "message": "✅ Demande de réentraînement reçue",
            "status": "success",
            "hyperparameters_received": hyperparams,
            "note": "Dans un environnement de production, cela déclencherait un pipeline de réentraînement.",
        }

    except Exception as e:
        print(f"❌ Erreur lors du réentraînement: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Erreur lors du réentraînement: {str(e)}"
        )


# =============================================================================
# ÉTAPE 7: Interface Web (Frontend HTML/CSS/JavaScript)
# =============================================================================

HTML_PAGE = """
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🔮 Prédiction de Churn - Telecom</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        
        h1 {
            text-align: center;
            color: white;
            margin-bottom: 10px;
            font-size: 2.5em;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        
        .subtitle {
            text-align: center;
            color: rgba(255,255,255,0.9);
            margin-bottom: 30px;
            font-size: 1.2em;
        }
        
        .card {
            background: white;
            border-radius: 20px;
            padding: 30px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            margin-bottom: 20px;
        }
        
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 20px;
        }
        
        .form-section {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 15px;
            border-left: 4px solid #667eea;
        }
        
        .form-section h3 {
            color: #667eea;
            margin-bottom: 15px;
            font-size: 1.1em;
        }
        
        .form-group {
            margin-bottom: 15px;
        }
        
        label {
            display: block;
            margin-bottom: 5px;
            color: #333;
            font-weight: 500;
            font-size: 0.9em;
        }
        
        input, select {
            width: 100%;
            padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            font-size: 1em;
            transition: border-color 0.3s, box-shadow 0.3s;
        }
        
        input:focus, select:focus {
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.2);
        }
        
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px 40px;
            font-size: 1.2em;
            border-radius: 30px;
            cursor: pointer;
            display: block;
            width: 100%;
            max-width: 400px;
            margin: 30px auto;
            transition: transform 0.3s, box-shadow 0.3s;
            font-weight: bold;
        }
        
        .btn:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
        }
        
        .btn:disabled {
            opacity: 0.7;
            cursor: not-allowed;
            transform: none;
        }
        
        .result-card {
            display: none;
            text-align: center;
            padding: 40px;
            border-radius: 20px;
            margin-top: 20px;
        }
        
        .result-card.churn {
            background: linear-gradient(135deg, #ff6b6b 0%, #ee5a5a 100%);
            color: white;
        }
        
        .result-card.no-churn {
            background: linear-gradient(135deg, #51cf66 0%, #40c057 100%);
            color: white;
        }
        
        .result-icon {
            font-size: 4em;
            margin-bottom: 20px;
        }
        
        .result-title {
            font-size: 2em;
            margin-bottom: 10px;
        }
        
        .result-probability {
            font-size: 3em;
            font-weight: bold;
            margin: 20px 0;
        }
        
        .result-details {
            background: rgba(255,255,255,0.2);
            padding: 20px;
            border-radius: 15px;
            margin-top: 20px;
            text-align: left;
        }
        
        .result-details p {
            margin: 8px 0;
            font-size: 1.1em;
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 40px;
        }
        
        .spinner {
            border: 4px solid rgba(255,255,255,0.3);
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 50px;
            height: 50px;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .api-links {
            text-align: center;
            margin-top: 30px;
        }
        
        .api-links a {
            color: white;
            margin: 0 15px;
            text-decoration: none;
            padding: 10px 20px;
            background: rgba(255,255,255,0.2);
            border-radius: 20px;
            transition: background 0.3s;
        }
        
        .api-links a:hover {
            background: rgba(255,255,255,0.3);
        }
        
        .health-status {
            position: fixed;
            top: 20px;
            right: 20px;
            padding: 10px 20px;
            border-radius: 20px;
            font-size: 0.9em;
            color: white;
        }
        
        .health-status.healthy {
            background: #51cf66;
        }
        
        .health-status.unhealthy {
            background: #ff6b6b;
        }
    </style>
</head>
<body>
    <div class="health-status" id="healthStatus">⏳ Vérification...</div>
    
    <div class="container">
        <h1>🔮 Prédiction de Churn</h1>
        <p class="subtitle">Analysez le risque de départ de vos clients Telecom avec notre modèle XGBoost</p>
        
        <div class="card">
            <form id="predictionForm">
                <div class="form-grid">
                    <!-- Section Compte -->
                    <div class="form-section">
                        <h3>📋 Informations du Compte</h3>
                        <div class="form-group">
                            <label for="state">État</label>
                            <select id="state" name="State" required>
                                <option value="TX">Texas (TX)</option>
                                <option value="CA">Californie (CA)</option>
                                <option value="NY">New York (NY)</option>
                                <option value="FL">Floride (FL)</option>
                                <option value="IL">Illinois (IL)</option>
                                <option value="SC">Caroline du Sud (SC)</option>
                                <option value="MT">Montana (MT)</option>
                                <option value="OH">Ohio (OH)</option>
                                <option value="WA">Washington (WA)</option>
                                <option value="AZ">Arizona (AZ)</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label for="accountLength">Durée du compte (jours)</label>
                            <input type="number" id="accountLength" name="Account_Length" value="128" required>
                        </div>
                        <div class="form-group">
                            <label for="areaCode">Code de zone</label>
                            <select id="areaCode" name="Area_Code" required>
                                <option value="415">415</option>
                                <option value="408">408</option>
                                <option value="510">510</option>
                            </select>
                        </div>
                    </div>
                    
                    <!-- Section Plans -->
                    <div class="form-section">
                        <h3>📱 Plans souscrits</h3>
                        <div class="form-group">
                            <label for="intlPlan">Plan International</label>
                            <select id="intlPlan" name="International_Plan" required>
                                <option value="No">Non</option>
                                <option value="Yes">Oui</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label for="vmailPlan">Plan Messagerie Vocale</label>
                            <select id="vmailPlan" name="Voice_Mail_Plan" required>
                                <option value="Yes">Oui</option>
                                <option value="No">Non</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label for="vmailMessages">Nb Messages Vocaux</label>
                            <input type="number" id="vmailMessages" name="Number_Vmail_Messages" value="25" required>
                        </div>
                    </div>
                    
                    <!-- Section Appels Jour -->
                    <div class="form-section">
                        <h3>☀️ Appels de Jour</h3>
                        <div class="form-group">
                            <label for="dayMinutes">Minutes</label>
                            <input type="number" step="0.1" id="dayMinutes" name="Total_Day_Minutes" value="265.1" required>
                        </div>
                        <div class="form-group">
                            <label for="dayCalls">Nombre d'appels</label>
                            <input type="number" id="dayCalls" name="Total_Day_Calls" value="110" required>
                        </div>
                        <div class="form-group">
                            <label for="dayCharge">Frais ($)</label>
                            <input type="number" step="0.01" id="dayCharge" name="Total_Day_Charge" value="45.07" required>
                        </div>
                    </div>
                    
                    <!-- Section Appels Soir -->
                    <div class="form-section">
                        <h3>🌆 Appels du Soir</h3>
                        <div class="form-group">
                            <label for="eveMinutes">Minutes</label>
                            <input type="number" step="0.1" id="eveMinutes" name="Total_Eve_Minutes" value="197.4" required>
                        </div>
                        <div class="form-group">
                            <label for="eveCalls">Nombre d'appels</label>
                            <input type="number" id="eveCalls" name="Total_Eve_Calls" value="99" required>
                        </div>
                        <div class="form-group">
                            <label for="eveCharge">Frais ($)</label>
                            <input type="number" step="0.01" id="eveCharge" name="Total_Eve_Charge" value="16.78" required>
                        </div>
                    </div>
                    
                    <!-- Section Appels Nuit -->
                    <div class="form-section">
                        <h3>🌙 Appels de Nuit</h3>
                        <div class="form-group">
                            <label for="nightMinutes">Minutes</label>
                            <input type="number" step="0.1" id="nightMinutes" name="Total_Night_Minutes" value="244.7" required>
                        </div>
                        <div class="form-group">
                            <label for="nightCalls">Nombre d'appels</label>
                            <input type="number" id="nightCalls" name="Total_Night_Calls" value="91" required>
                        </div>
                        <div class="form-group">
                            <label for="nightCharge">Frais ($)</label>
                            <input type="number" step="0.01" id="nightCharge" name="Total_Night_Charge" value="11.01" required>
                        </div>
                    </div>
                    
                    <!-- Section International -->
                    <div class="form-section">
                        <h3>🌍 Appels Internationaux</h3>
                        <div class="form-group">
                            <label for="intlMinutes">Minutes</label>
                            <input type="number" step="0.1" id="intlMinutes" name="Total_Intl_Minutes" value="10.0" required>
                        </div>
                        <div class="form-group">
                            <label for="intlCalls">Nombre d'appels</label>
                            <input type="number" id="intlCalls" name="Total_Intl_Calls" value="3" required>
                        </div>
                        <div class="form-group">
                            <label for="intlCharge">Frais ($)</label>
                            <input type="number" step="0.01" id="intlCharge" name="Total_Intl_Charge" value="2.70" required>
                        </div>
                    </div>
                    
                    <!-- Section Service Client -->
                    <div class="form-section">
                        <h3>📞 Service Client</h3>
                        <div class="form-group">
                            <label for="serviceCalls">Appels au Service Client</label>
                            <input type="number" id="serviceCalls" name="Customer_Service_Calls" value="1" required min="0" max="10">
                        </div>
                        <p style="color: #666; font-size: 0.85em; margin-top: 10px;">
                            ⚠️ Un nombre élevé d'appels peut indiquer une insatisfaction
                        </p>
                    </div>
                </div>
                
                <button type="submit" class="btn" id="submitBtn">
                    🔮 Prédire le Churn
                </button>
            </form>
            
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p style="color: #667eea; font-size: 1.2em;">Analyse en cours...</p>
            </div>
            
            <div class="result-card" id="resultCard">
                <div class="result-icon" id="resultIcon"></div>
                <div class="result-title" id="resultTitle"></div>
                <div class="result-probability" id="resultProbability"></div>
                <div class="result-details" id="resultDetails"></div>
            </div>
        </div>
        
        <div class="api-links">
            <a href="/docs">📚 Documentation Swagger</a>
            <a href="/redoc">📖 ReDoc</a>
            <a href="/health">💚 État de l'API</a>
        </div>
    </div>
    
    <script>
        // Vérifier l'état de l'API
        async function checkHealth() {
            const statusEl = document.getElementById('healthStatus');
            try {
                const response = await fetch('/health');
                const data = await response.json();
                if (data.status === 'healthy') {
                    statusEl.textContent = '✅ API Opérationnelle';
                    statusEl.className = 'health-status healthy';
                } else {
                    statusEl.textContent = '❌ API Indisponible';
                    statusEl.className = 'health-status unhealthy';
                }
            } catch (error) {
                statusEl.textContent = '❌ Erreur de connexion';
                statusEl.className = 'health-status unhealthy';
            }
        }
        
        checkHealth();
        setInterval(checkHealth, 30000);
        
        // Gérer la soumission du formulaire
        document.getElementById('predictionForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            
            const form = e.target;
            const submitBtn = document.getElementById('submitBtn');
            const loading = document.getElementById('loading');
            const resultCard = document.getElementById('resultCard');
            
            // Préparer les données
            const formData = {
                State: form.State.value,
                Account_Length: parseInt(form.Account_Length.value),
                Area_Code: parseInt(form.Area_Code.value),
                International_Plan: form.International_Plan.value,
                Voice_Mail_Plan: form.Voice_Mail_Plan.value,
                Number_Vmail_Messages: parseInt(form.Number_Vmail_Messages.value),
                Total_Day_Minutes: parseFloat(form.Total_Day_Minutes.value),
                Total_Day_Calls: parseInt(form.Total_Day_Calls.value),
                Total_Day_Charge: parseFloat(form.Total_Day_Charge.value),
                Total_Eve_Minutes: parseFloat(form.Total_Eve_Minutes.value),
                Total_Eve_Calls: parseInt(form.Total_Eve_Calls.value),
                Total_Eve_Charge: parseFloat(form.Total_Eve_Charge.value),
                Total_Night_Minutes: parseFloat(form.Total_Night_Minutes.value),
                Total_Night_Calls: parseInt(form.Total_Night_Calls.value),
                Total_Night_Charge: parseFloat(form.Total_Night_Charge.value),
                Total_Intl_Minutes: parseFloat(form.Total_Intl_Minutes.value),
                Total_Intl_Calls: parseInt(form.Total_Intl_Calls.value),
                Total_Intl_Charge: parseFloat(form.Total_Intl_Charge.value),
                Customer_Service_Calls: parseInt(form.Customer_Service_Calls.value)
            };
            
            // Afficher le chargement
            submitBtn.disabled = true;
            loading.style.display = 'block';
            resultCard.style.display = 'none';
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify(formData)
                });
                
                const data = await response.json();
                
                if (response.ok) {
                    // Afficher le résultat
                    const isChurn = data.prediction === 'Churn';
                    
                    resultCard.className = 'result-card ' + (isChurn ? 'churn' : 'no-churn');
                    document.getElementById('resultIcon').textContent = isChurn ? '⚠️' : '✅';
                    document.getElementById('resultTitle').textContent = isChurn ? 
                        'Client à Risque de Churn' : 'Client Fidèle';
                    document.getElementById('resultProbability').textContent = data.confidence;
                    
                    document.getElementById('resultDetails').innerHTML = `
                        <p><strong>📊 Probabilité de Churn:</strong> ${(data.details.churn_probability * 100).toFixed(2)}%</p>
                        <p><strong>💚 Probabilité de rester:</strong> ${(data.details.no_churn_probability * 100).toFixed(2)}%</p>
                        <p><strong>🤖 Modèle:</strong> ${data.details.model}</p>
                        <p><strong>📍 État:</strong> ${data.details.state}</p>
                        <p><strong>📞 Appels Service Client:</strong> ${data.details.customer_service_calls}</p>
                    `;
                    
                    resultCard.style.display = 'block';
                } else {
                    alert('Erreur: ' + (data.detail || 'Erreur inconnue'));
                }
            } catch (error) {
                alert('Erreur de connexion: ' + error.message);
            } finally {
                submitBtn.disabled = false;
                loading.style.display = 'none';
            }
        });
    </script>
</body>
</html>
"""


@app.get("/web", response_class=HTMLResponse, tags=["Interface Web"])
def web_interface():
    """
    Interface web pour la prédiction de churn.
    Accessible via le navigateur pour une utilisation conviviale.
    """
    return HTML_PAGE


# =============================================================================
# ÉTAPE 8: Point d'entrée principal (pour exécution directe)
# =============================================================================
if __name__ == "__main__":
    import uvicorn

    print("🚀 Démarrage du serveur FastAPI...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
