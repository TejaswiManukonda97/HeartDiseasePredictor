# 🫀 Heart Disease Risk Prediction Tool

A Machine Learning powered web application that predicts the risk of heart disease based on clinical attributes. This project compares three different classification models : **Logistic Regression**, **Decision Tree**, and **AdaBoost** and deploys the best-performing model (Decision Tree) using a **Streamlit** interface.

## 🚀 Project Overview

Heart disease is a leading cause of mortality globally. This tool aims to assist in early diagnosis by analyzing non-invasive medical data (such as Age, Blood Pressure, Cholesterol, etc.) to flag high-risk patients.

* **Dataset:** UCI Cleveland Heart Disease Dataset (303 instances, 14 attributes).
* **Best Model:** Decision Tree (Test Accuracy: ~83.6%).
* **Key Techniques:** Data Preprocessing, One-Hot Encoding, Grid Search Hyperparameter Tuning, K-Means Clustering (for analysis).

## 📸 Demo & UI

### 1. Patient Prediction (Interactive Tool)
Users can input patient vitals to get a real-time risk assessment.
![Patient Prediction UI](screenshots/demo_prediction.png)

### 2. Model Insights
Visualizations including Feature Importance, Confusion Matrix, and Clustering analysis.
![Model Insights UI](screenshots/demo_insights.png)

---

## 🛠️ Tech Stack

* **Language:** Python 3.x
* **Web Framework:** Streamlit
* **Machine Learning:** Scikit-Learn (Logistic Regression, Decision Tree, AdaBoost, K-Means, PCA)
* **Data Manipulation:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn

---

## ⚙️ Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/TejaswiManukonda97/HeartDiseasePredictor.git](https://github.com/TejaswiManukonda97/HeartDiseasePredictor.git)
    cd HeartDiseasePredictor
    ```

2.  **Create a virtual environment (Optional but recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  
    # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

---

## 🏃‍♂️ How to Run

### Step 1: Train the Models
Run the training script to generate the model files (`heart_model.pkl`, `model_columns.pkl`) and visualization images.
```bash
python analysis.py
```

### Step 2: Run the app to launch UI
Run the Streamlit app script to launch UI with prediction tool and visualization images.
```bash
streamlit run app.py
```