import argparse
import joblib
import mlflow
import mlflow.sklearn
from datetime import datetime
from elasticsearch import Elasticsearch

X = "churn-bigml-80.csv"
y = "churn-bigml-20.csv"

from model_pipeline import (

    load_data_only,
    prepare_data_only,
    train_model,
    evaluate_model,
    save_model,
    load_model

)

# =============================================================================
# Configuration MLflow
# =============================================================================
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("Churn_Prediction")

# =============================================================================
# Configuration Elasticsearch
# =============================================================================
ES_HOST = "http://localhost:9200"
ES_INDEX = "mlflow-logs"

def get_elasticsearch_client():
    """Connexion à Elasticsearch"""
    try:
        es = Elasticsearch(
            ES_HOST,
            verify_certs=False,
            request_timeout=30
        )
        # Test de connexion avec info() au lieu de ping()
        info = es.info()
        print(f"✅ Connexion à Elasticsearch réussie! Version: {info['version']['number']}")
        return es
    except Exception as e:
        print(f"❌ Erreur de connexion Elasticsearch: {e}")
        return None

def send_log_to_elasticsearch(es, log_type, data):
    """Envoyer un log vers Elasticsearch"""
    if es is None:
        return
    
    try:
        doc = {
            "timestamp": datetime.now().isoformat(),
            "log_type": log_type,
            **data
        }
        es.index(index=ES_INDEX, document=doc)
        print(f"📤 Log envoyé à Elasticsearch: {log_type}")
    except Exception as e:
        print(f"❌ Erreur envoi log Elasticsearch: {e}")


def run_load_data():

    print("Chargement des données seulement...")
    X, y = load_data_only()
    print(f" Données chargées - X: {X.shape}, y: {y.shape}")
    return X, y


def run_prepare_data():

    print("Chargement et préparation des données...")
    X_resampled, y_resampled, X_test, y_test, X_train_scaled, X_test_scaled = prepare_data_only()
    print(f"Données préparées:")
    print(f"   - X_resampled: {X_resampled.shape}")
    print(f"   - y_resampled: {y_resampled.shape}")
    print(f"   - X_test: {X_test.shape}")
    print(f"   - y_test: {y_test.shape}")
    return X_resampled, y_resampled, X_test, y_test, X_train_scaled, X_test_scaled


def run_train():

    print("Entraînement du modèle...")
    X_resampled, y_resampled, X_test, y_test, X_train_scaled, X_test_scaled = prepare_data_only()
    
    # Connexion à Elasticsearch
    es = get_elasticsearch_client()
    
    # Démarrer un run MLflow
    with mlflow.start_run(run_name="XGBoost_Churn_Model") as run:
        
        # Récupérer l'ID du run MLflow
        run_id = run.info.run_id
        
        # Hyperparamètres du modèle
        params = {
            "n_estimators": 200,
            "learning_rate": 0.010456615064309005,
            "max_depth": 6,
            "min_child_weight": 1,
            "subsample": 0.9770655750185249,
            "colsample_bytree": 0.9963810297134166,
            "gamma": 4.089657707682731,
            "objective": "binary:logistic"
        }
        
        # Logger les hyperparamètres
        print("📋 Logging des hyperparamètres dans MLflow...")
        for param_name, param_value in params.items():
            mlflow.log_param(param_name, param_value)
        
        # Envoyer les hyperparamètres vers Elasticsearch
        send_log_to_elasticsearch(es, "hyperparameters", {
            "run_id": run_id,
            "experiment": "Churn_Prediction",
            "params": params
        })
        
        # Entraîner le modèle
        model = train_model(X_train_scaled, y_resampled)
        
        # Log de début d'entraînement
        send_log_to_elasticsearch(es, "training_start", {
            "run_id": run_id,
            "message": "Entraînement du modèle XGBoost démarré",
            "train_samples": len(y_resampled),
            "test_samples": len(y_test)
        })
        
        # Faire des prédictions pour calculer les métriques
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculer les métriques
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Logger les métriques dans MLflow
        print("📈 Logging des métriques dans MLflow...")
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("roc_auc", roc_auc)
        
        # Envoyer les métriques vers Elasticsearch
        metrics_data = {
            "run_id": run_id,
            "experiment": "Churn_Prediction",
            "model": "XGBoost",
            "accuracy": accuracy,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
            "roc_auc": roc_auc
        }
        send_log_to_elasticsearch(es, "metrics", metrics_data)
        
        # Logger le modèle
        print("🗃️ Logging du modèle dans MLflow...")
        mlflow.sklearn.log_model(model, "xgboost_model")
        
        # Sauvegarder localement aussi
        scaler = joblib.load('scaler.pkl')
        encoder_state = joblib.load('encoder_state.pkl')
        encoder_area = joblib.load('encoder_area.pkl')
        save_model(model, scaler, encoder_state, encoder_area, "XGBoost")
        
        # Logger les artifacts (fichiers .pkl)
        mlflow.log_artifact("XGBoost.pkl")
        mlflow.log_artifact("scaler.pkl")
        mlflow.log_artifact("encoder_state.pkl")
        mlflow.log_artifact("encoder_area.pkl")
        
        # Log de fin d'entraînement vers Elasticsearch
        send_log_to_elasticsearch(es, "training_complete", {
            "run_id": run_id,
            "message": "Entraînement terminé avec succès",
            "model": "XGBoost",
            "accuracy": accuracy
        })
        
        print(f"✅ Entraînement terminé avec succès!")
        print(f"📊 Métriques enregistrées dans MLflow:")
        print(f"   - Accuracy: {accuracy:.4f}")
        print(f"   - F1-Score: {f1:.4f}")
        print(f"   - Precision: {precision:.4f}")
        print(f"   - Recall: {recall:.4f}")
        print(f"   - ROC-AUC: {roc_auc:.4f}")
        print(f"🔗 Voir les résultats sur: http://localhost:5000")
        print(f"📊 Voir les logs sur Kibana: http://localhost:5601")
        
    return model


def run_evaluate():

    print("Évaluation du modèle...")
    X_resampled, y_resampled, X_test, y_test, X_train_scaled, X_test_scaled = prepare_data_only()
    model, scaler, encoder_state, encoder_area = load_model("XGBoost")
    accuracy = evaluate_model(model, X_test_scaled, y_test)
    print(f"Accuracy finale: {accuracy:.4f}")
    return accuracy


def run_full_pipeline():

    print(" Démarrage du pipeline complet...")


    X_resampled, y_resampled, X_test, y_test, X_train_scaled, X_test_scaled = run_prepare_data()


    model = run_train()


    accuracy = run_evaluate()

    print(f"Pipeline complet terminé! Accuracy: {accuracy:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Pipeline de prédiction de churn client")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["load_data", "prepare_data", "train", "evaluate", "predict", "full_pipeline"],
        default="full_pipeline",
        help="Mode d'exécution: load_data, prepare_data, train, evaluate, predict, ou full_pipeline"
    )
    parser.add_argument(
        "--model_prefix",
        type=str,
        default="XGBoost",
        help="Préfixe pour le nom du modèle"
    )

    args = parser.parse_args()

    if args.mode == "load_data":
        run_load_data()

    elif args.mode == "prepare_data":
        run_prepare_data()

    elif args.mode == "train":
        run_train()

    elif args.mode == "evaluate":
        run_evaluate()



    elif args.mode == "full_pipeline":
        run_full_pipeline()

    else:
        print("Mode non reconnu. Utilisez --help pour voir les options disponibles.")


if __name__ == "__main__":
    main()
