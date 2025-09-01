# Time-Series Forecasting for Container Dwell Time

**Author:** Lakshay Naresh Ramchandani – MS Data Science, University of Pennsylvania  
**Tech Stack:** Python, Pandas, Scikit-learn, Joblib, GitHub Actions

This repository contains an end-to-end machine learning pipeline for forecasting container dwell times at a port, a critical metric in logistics and supply chain management. The project uses a synthetic time-series dataset and demonstrates a complete workflow from feature engineering to model training, evaluation, and deployment, following MLOps best practices.

## 🚀 Features

- **End-to-End Forecasting Pipeline:** A complete workflow covering data loading, time-series feature engineering (lags, rolling means), model training (RandomForest Regressor), and evaluation.
- **Modular & Reusable Code:** The project is structured with a `src/` directory containing clean, documented, and reusable functions for each stage of the pipeline.
- **Automated CI/CD Pipeline:** Includes a Continuous Integration (CI) workflow with GitHub Actions (`.github/workflows/ci.yml`) that automatically runs the entire training and evaluation pipeline on every push and pull request, ensuring code reliability and model performance.
- **Reproducible Environment:** The `requirements.txt` file is pinned with specific versions to guarantee that the project runs consistently across different environments.
- **Model Serialization:** The trained model is saved using `joblib`, and performance metrics are logged, simulating a real-world model deployment artifact.
- **Alternative Deep Learning Model:** Includes an optional script (`train_lstm.py`) for training an LSTM model for the same forecasting task (requires TensorFlow).

<!-- ## 📂 Project Structure

A clean and scalable project structure designed for clarity and maintainability.

container-dwell-forecasting/
├── .github/
│   └── workflows/
│       └── ci.yml            # Automated CI/CD pipeline workflow
├── .gitignore                # Standard file to ignore Python artifacts
├── README.md                 # You are here!
├── requirements.txt          # Project dependencies
├── data/
│   └── container_timeseries.csv # Synthetic time-series data
├── notebooks/
│   └── forecasting_analysis.ipynb # Notebook for EDA and workflow analysis
├── results/
│   ├── README.md             # Explanation of generated artifacts
│   ├── rf_dwell.joblib       # Serialized RandomForest model
│   ├── rf_metrics.json       # Model performance metrics (MSE, RMSE)
│   └── rf_vs_true.png        # Plot of predicted vs. actual values
└── src/
├── init.py
├── data_utils.py         # Data loading and feature engineering
├── pipeline.py           # Main training and evaluation pipeline script
└── train_lstm.py         # Optional LSTM training script -->


## ⚡ Setup & Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd container-dwell-forecasting
    ```

2.  **Create and activate a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required dependencies from `requirements.txt`:**
    ```bash
    pip install -r requirements.txt
    ```

## ▶️ How to Run the Pipeline

You can run the full training pipeline from the command line. This will generate the model, metrics, and evaluation plot in the `results/` folder.

#### **Run the Main Pipeline Script:**
```bash
python src/pipeline.py
After running, the results/ folder will be populated with the latest model artifacts.

Interactive Analysis in Jupyter:
Start the Jupyter Notebook server:

Bash

jupyter notebook
Open the analysis notebook:
Navigate to notebooks/forecasting_analysis.ipynb to explore the data and see a step-by-step execution of the modeling workflow.

💡 Project Motivation
This project was developed to create a robust, production-ready blueprint for a common and high-impact time-series forecasting problem. It showcases how to structure a machine learning project with a focus on automation, reproducibility, and modularity—key principles in building reliable MLOps systems. This repository serves as a practical example of moving from a research-oriented notebook to an automated, script-based ML pipeline.

📝 Author: Lakshay Naresh Ramchandani