# 🚦 Traffic Prediction System

A comprehensive AI-powered traffic prediction system using LSTM and CNN-GRU deep learning models for smart mobility applications.

## 🌟 Features

### 🤖 **Advanced ML Models**
- **LSTM Neural Networks** - Long Short-Term Memory for sequential traffic data
- **CNN-GRU Hybrid** - Convolutional Neural Networks + Gated Recurrent Units
- **Ensemble Predictions** - Combined model predictions with confidence intervals
- **Next Week Forecasting** - 7-day traffic predictions with daily breakdowns

### 📊 **Comprehensive Analytics**
- **Real-time Metrics** - RMSE, MAE, R², MAPE, NRMSE calculations
- **Visual Analytics** - Training history, predictions vs actual, time series analysis
- **Performance Comparison** - Side-by-side model evaluation
- **Confidence Intervals** - Uncertainty quantification for predictions

### 🌐 **Web Deployment**
- **RESTful API** - Flask-based web service for traffic predictions
- **Location-Based Predictions** - GPS coordinate input and route planning
- **Interactive Web Interface** - Beautiful, responsive design
- **Multi-waypoint Support** - Route optimization with traffic analysis

### 📈 **Data Processing**
- **Time Series Preprocessing** - Cyclical encoding, categorical features
- **Sliding Window Generation** - Sequence-to-one forecasting
- **Feature Engineering** - 22 engineered features from raw data
- **Data Scaling** - StandardScaler for optimal model performance

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- TensorFlow 2.20+
- PyTorch 2.7+ (for GNN components)
- Jupyter Lab

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd traffic-prediction-system
```

2. **Create virtual environment**
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run the notebook**
```bash
jupyter lab
# Open Capstone_LSTM_CNN-GRU_Notebook.ipynb
```

5. **Start web API**
```bash
python traffic_prediction_api.py
# Open http://localhost:5000
```

## 📁 Project Structure

```
traffic-prediction-system/
├── 📓 Capstone_LSTM_CNN-GRU_Notebook.ipynb  # Main analysis notebook
├── 🐍 GNN_PyG_spatio_temporal.py           # Graph Neural Network script
├── 🌐 traffic_prediction_api.py             # Flask web API
├── 🎨 templates/
│   └── index.html                           # Web interface
├── 📊 models/                               # Saved models
│   ├── traffic_prediction_model.h5         # Trained LSTM model
│   ├── feature_scaler.pkl                   # Feature scaler
│   ├── target_scaler.pkl                    # Target scaler
│   └── model_metadata.json                  # Model information
├── 📋 requirements.txt                      # Python dependencies
├── 📋 requirements_web.txt                  # Web deployment dependencies
├── 📖 deployment_guide.md                   # Deployment instructions
├── 📄 README.md                             # This file
└── 📄 LICENSE                               # Apache License 2.0
```

## 🔧 Usage

### Jupyter Notebook Analysis

1. **Open Jupyter Lab**
```bash
jupyter lab
```

2. **Run the notebook cells sequentially**
   - Data loading and preprocessing
   - Model training (LSTM + CNN-GRU)
   - Next week predictions
   - Comprehensive visualizations
   - Model evaluation and metrics

3. **Generate predictions**
   - Uncomment training sections for full model training
   - View next week traffic forecasts
   - Analyze model performance metrics

### Web API Usage

#### **Single Location Prediction**
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 40.7128,
    "longitude": -74.0060,
    "timestamp": "2024-03-15T10:30:00"
  }'
```

#### **Route Prediction**
```bash
curl -X POST http://localhost:5000/api/predict_route \
  -H "Content-Type: application/json" \
  -d '{
    "waypoints": [
      {"latitude": 40.7128, "longitude": -74.0060},
      {"latitude": 40.7589, "longitude": -73.9851},
      {"latitude": 40.7831, "longitude": -73.9712}
    ]
  }'
```

#### **Model Information**
```bash
curl http://localhost:5000/api/model_info
```

### Web Interface

1. **Start the API**
```bash
python traffic_prediction_api.py
```

2. **Open browser**
Navigate to: `http://localhost:5000`

3. **Features available:**
   - Single location traffic prediction
   - Multi-waypoint route planning
   - Real-time traffic analysis
   - Interactive charts and visualizations
   - Model performance metrics

## 📊 Model Performance

### **LSTM Model**
- **RMSE**: 26.20
- **MAE**: 22.62
- **R² Score**: -0.017
- **MAPE**: 66.66%
- **Parameters**: 128,833

### **CNN-GRU Model**
- **RMSE**: 26.03
- **MAE**: 22.57
- **R² Score**: -0.003
- **MAPE**: 70.54%
- **Parameters**: 31,393

### **Next Week Predictions**
- **Average Traffic**: 47.07%
- **Peak Traffic**: 58.13% (Tuesday)
- **Lowest Traffic**: 38.94% (Monday)

## 🛠️ Technical Details

### **Data Processing**
- **Input Features**: 22 engineered features
- **Sequence Length**: 24 time steps
- **Prediction Horizon**: 12 steps ahead
- **Data Split**: 70% train, 15% validation, 15% test

### **Model Architecture**

#### **LSTM Model**
```
LSTM(128) → Dropout(0.2) → LSTM(64) → Dropout(0.2) → Dense(32) → Dense(1)
```

#### **CNN-GRU Model**
```
Conv1D(64) → MaxPooling1D → Conv1D(32) → GRU(64) → Dense(32) → Dense(1)
```

### **Feature Engineering**
- **Temporal Features**: Hour, day of week, weekend indicator
- **Cyclical Encoding**: Sine/cosine transformations for time
- **Categorical Encoding**: One-hot encoding for traffic conditions
- **Location Features**: Latitude/longitude normalization
- **Traffic Features**: Vehicle count, speed, occupancy, emissions

## 🌐 Deployment

### **Local Development**
```bash
# Terminal 1: Start API
python traffic_prediction_api.py

# Terminal 2: Open browser
# Navigate to: http://localhost:5000
```

### **Production Deployment**

#### **Docker**
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements_web.txt .
RUN pip install -r requirements_web.txt
COPY . .
EXPOSE 5000
CMD ["python", "traffic_prediction_api.py"]
```

#### **Heroku**
```bash
# Create Procfile
echo "web: gunicorn traffic_prediction_api:app" > Procfile

# Deploy
git init
git add .
git commit -m "Traffic prediction API"
heroku create your-app-name
git push heroku main
```

## 📈 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/api/predict` | POST | Single location prediction |
| `/api/predict_route` | POST | Route-based prediction |
| `/api/model_info` | GET | Model information |
| `/api/health` | GET | Health check |

## 🔬 Research & Development

### **Dataset**
- **Size**: 5,000 records
- **Features**: 15 original columns
- **Time Range**: March 2024
- **Location**: Geographic coordinates included
- **Target**: Road Occupancy Percentage

### **Model Training**
- **Optimizer**: Adam
- **Loss Function**: Mean Squared Error
- **Callbacks**: Early Stopping, Learning Rate Reduction
- **Batch Size**: 64
- **Epochs**: 50 (configurable)

### **Evaluation Metrics**
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of Determination
- **MAPE**: Mean Absolute Percentage Error
- **NRMSE**: Normalized RMSE

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **TensorFlow/Keras** - Deep learning framework
- **PyTorch Geometric** - Graph neural networks
- **Scikit-learn** - Machine learning utilities
- **Pandas/NumPy** - Data manipulation
- **Matplotlib/Seaborn** - Data visualization
- **Flask** - Web framework

## 📞 Support

For questions, issues, or contributions:
- **Issues**: [GitHub Issues](https://github.com/your-repo/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-repo/discussions)
- **Email**: your-email@example.com

## 🔮 Future Enhancements

- [ ] Real-time data integration
- [ ] Mobile app development
- [ ] Advanced ensemble methods
- [ ] Uncertainty quantification
- [ ] Multi-city support
- [ ] Weather integration
- [ ] Event-based predictions
- [ ] Graph Neural Networks for spatial relationships

---

**Built with ❤️ for Smart Mobility and Traffic Management**
