# 🌸 Iris Flower Deep Learning Classifier

A machine learning project that classifies iris flower species using both a Perceptron model and a Deep Neural Network built with TensorFlow/Keras.

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Models](#models)
- [Results](#results)
- [Deployment](#deployment)

## Overview

This project demonstrates the classification of iris flowers into three species (Setosa, Versicolor, Virginica) using machine learning techniques. Two models are trained and compared:
1. **Perceptron Classifier** - A simple linear classifier
2. **Deep Neural Network** - A more complex model with better accuracy

## Features

- ✅ Data preprocessing and visualization
- ✅ Two different classification models
- ✅ Model evaluation with accuracy and classification reports
- ✅ Model persistence with joblib and h5 formats
- ✅ Interactive Streamlit web application for predictions
- ✅ Training history visualization

## Installation

### Prerequisites
- Python 3.8 or higher
- pip or conda

### Setup

1. **Clone/Navigate to project directory:**
```bash
cd "d:\My Programs\Deep Learning"
```

2. **Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

### Required Packages
```
numpy
pandas
matplotlib
seaborn
scikit-learn
tensorflow
streamlit
joblib
```

## Project Structure

```
Deep Learning/
├── README.md                 # Project documentation
├── requirements.txt          # Python dependencies
├── model.ipynb              # Main training notebook
├── app.py                   # Streamlit web application
├── model.h5                 # Trained neural network model
├── scaler.pkl               # StandardScaler artifact
├── encoder.pkl              # LabelEncoder artifact
└── Iris.csv                 # Dataset
```

## Usage

### Training Models

Open and run `model.ipynb` in Jupyter Notebook:
```bash
jupyter notebook model.ipynb
```

The notebook performs:
1. Data loading and exploration
2. Data preprocessing and scaling
3. Model training (Perceptron + Deep NN)
4. Model evaluation and visualization
5. Model serialization

### Running the Web Application

Launch the interactive Streamlit app:
```bash
streamlit run app.py
```

Then:
1. Enter the four iris flower measurements (Sepal Length, Sepal Width, Petal Length, Petal Width)
2. Click "Predict" to get the flower species classification
3. View confidence percentage for the prediction

## Models

### Perceptron Classifier
- **Algorithm**: Linear Perceptron
- **Max Iterations**: 1000
- **Accuracy**: ~97%
- **Use Case**: Fast, simple baseline model

### Deep Neural Network
- **Architecture**: 
  - Input Layer: 4 features
  - Hidden Layer 1: 16 neurons (ReLU)
  - Hidden Layer 2: 8 neurons (ReLU)
  - Output Layer: 3 neurons (Softmax)
- **Optimizer**: Adam
- **Loss Function**: Categorical Crossentropy
- **Epochs**: 100
- **Batch Size**: 8
- **Accuracy**: ~98%+
- **Use Case**: Better performance on complex patterns

## Results

### Metrics
- **Train/Test Split**: 80/20 with stratification
- **Scaling**: StandardScaler normalization
- **Validation Split**: 20% of training data

### Model Performance
Both models achieve high accuracy on the iris dataset. The neural network typically outperforms the perceptron by capturing non-linear patterns in the flower measurements.

## Deployment

### Running the App

```bash
streamlit run app.py
```

The Streamlit app provides:
- User-friendly interface for predictions
- Real-time model inference
- Confidence score display
- No manual model loading required (cached for performance)

### Model Files

After training, three artifacts are saved:
- `model.h5` - Keras neural network model
- `scaler.pkl` - Feature scaling transformer
- `encoder.pkl` - Species label encoder

## Dataset

The project uses the classic **Iris Dataset** containing:
- **Samples**: 150 iris flowers
- **Classes**: 3 species (Setosa, Versicolor, Virginica)
- **Features**: 4 measurements
  - Sepal Length (cm)
  - Sepal Width (cm)
  - Petal Length (cm)
  - Petal Width (cm)

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Submit a pull request

## License

MIT License - Feel free to use this project for learning and development.

---

**Author**: Deep Learning Project  
**Last Updated**: 2024
