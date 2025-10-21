This Streamlit application delivers an interactive platform for predicting heart disease risk using a machine learning (ML) model trained on the UCI Heart Disease dataset (303 samples, 14 features including age, sex, cholesterol, and thalach). Designed for computer science and ML students, this project leverages scikit-learn algorithms to perform binary classification (presence/absence of heart disease), achieving 85-90% accuracy. It targets healthcare professionals, researchers, and learners, offering a user-friendly interface to input patient data, obtain predictions, and visualize outcomes, thereby supporting early diagnosis and preventive healthcare.
Objective: Create a web-based tool to predict heart disease risk using ML, making it accessible for real-time patient evaluation and educational purposes.
Features:

Input Interface: Users input 13 features (e.g., age, cholesterol, max heart rate) via a form or upload a CSV file.
Model Options: Implements Logistic Regression as a baseline, with switchable options for Random Forest or SVM to enhance accuracy.
Visualization: Displays prediction probability, feature importance (e.g., via SHAP), and a confusion matrix for interpretability.
Dataset Insights: Provides a summary of the UCI dataset (165 positive cases) and model performance metrics (accuracy, F1-score).
Deployment: Runs locally or deployable on Heroku for broader access.

Technologies: Python, Streamlit, scikit-learn (ML models), pandas (data processing), matplotlib/seaborn (visualizations), and optional Flask for API integration.
Dataset: UCI Heart Disease dataset from Cleveland Clinic, featuring variables like trestbps (resting blood pressure) and thal (thallium stress), split into 80% training and 20% testing.
The app opens with a title and dataset overview, followed by a form for feature input. Upon submission, it preprocesses data using StandardScaler, trains the selected model, and outputs the prediction with a confidence score. Visualizations highlight key features (e.g., cholesterol impact), aiding decision-making. Future enhancements include ensemble models like XGBoost for >90% F1-score and integration with wearable device data, aligning with ML advancements in healthcare.
This project serves as a practical learning tool, bridging ML theory with application, and is extensible for clinical research or deployment.
