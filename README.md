# 📱 Telecom Churn Prediction - MLOps Project

A machine learning operations project to predict customer churn in telecom using XGBoost, with a FastAPI backend and web interface.

## 🎯 Project Overview

This project implements an end-to-end MLOps solution for predicting customer churn (customer attrition) in the telecom industry. It includes:
- **Machine Learning Pipeline**: Data preprocessing, training, and evaluation
- **REST API**: FastAPI backend for real-time predictions
- **Web Interface**: User-friendly dashboard for predictions and model monitoring
- **Model Management**: Hyperparameter optimization with Optuna

### Dataset
- **Source**: BigML Telecom Churn Dataset
- **Training set**: 80% of data (churn-bigml-80.csv)
- **Test set**: 20% of data (churn-bigml-20.csv)

## 🌐 Website / Web Interface

A web interface is available for easy model interaction and real-time predictions.

## 🏗️ Project Structure

```
.
├── app.py                      # FastAPI application
├── main.py                     # Main entry point
├── model_pipeline.py           # ML pipeline (training & preprocessing)
├── Tp_MLOps.py                 # Additional ML operations
├── Churrn.ipynb                # Exploratory data analysis notebook
├── data/
│   ├── churn-bigml-80.csv      # Training data
│   └── churn-bigml-20.csv      # Test data
├── requirements.txt            # Python dependencies
├── Makefile                    # Build & deployment automation
└── README.md                   # This file
```

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/telecom-churn-mlops.git
cd telecom-churn-mlops
```

2. **Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# or
source venv/bin/activate  # On macOS/Linux
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## 📊 Usage

### 1. Train the Model
```bash
python model_pipeline.py
```
This will:
- Load and preprocess data
- Apply SMOTEENN for class imbalance
- Train XGBoost classifier
- Save the trained model

### 2. Run the API
```bash
python app.py
```
The API will start on `http://localhost:8000`

### 3. Access Interactive Docs
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### 4. Run Analysis Notebook
```bash
jupyter notebook Churrn.ipynb
```

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Home page |
| GET | `/health` | Check API status |
| POST | `/predict` | Predict churn for a customer |
| POST | `/retrain` | Retrain model with new hyperparameters |

## 🛠️ Tech Stack

- **ML Framework**: XGBoost
- **Hyperparameter Optimization**: Optuna
- **API Framework**: FastAPI
- **Data Processing**: pandas, numpy, scikit-learn
- **Imbalanced Data**: imbalanced-learn (SMOTEENN)
- **Type Validation**: Pydantic

## 📋 Dependencies

See `requirements.txt` for complete list:
- numpy
- pandas
- scikit-learn
- xgboost
- fastapi
- joblib
- optuna
- imbalanced-learn
- scipy

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit changes: `git commit -m 'Add your feature'`
4. Push to branch: `git push origin feature/your-feature`
5. Open a pull request

## 📈 Model Performance

The XGBoost model is optimized using:
- Cross-validation
- Optuna hyperparameter tuning
- SMOTEENN for handling class imbalance
- Multiple evaluation metrics

## 📝 License

MIT License - feel free to use this project for educational and commercial purposes.

## 👥 Authors

- **MLOps Team**

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact the maintainers.
