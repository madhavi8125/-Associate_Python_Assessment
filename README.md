# Credit Card Fraud Detection using Machine Learning

## Project Overview
This project focuses on detecting fraudulent credit card transactions using machine learning algorithms. Fraud detection is an important problem in financial systems, where identifying fraudulent transactions quickly helps prevent financial losses.

In this project, different machine learning models are trained and evaluated to classify transactions as **fraudulent or legitimate**.

The models used in this project include:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- Random Forest with Feature Selection (RFE)
- Proposed Model: AHBRF (Adaptive Hybrid Balanced Random Forest)

The performance of each model is evaluated using different metrics such as **Accuracy, Precision, Recall, F1 Score, and ROC-AUC**.

---

## Dataset

The dataset used is the **Credit Card Fraud Detection dataset**.

⚠️ Note:
The original dataset file (`creditcard.csv`) is **not included in this repository** because it exceeds GitHub's 100MB file size limit.

You can download the dataset from:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

After downloading, place the dataset in the following folder:
dataset/creditcard.csv

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Git
- GitHub

---

## Project Structure
Associate_Python_Assessment
│
├── code/
│ └── main.py
│
├── case_study/
│
├── paper/
│
├── results/
│
├── README.md
└── requirements.txt

---

## Machine Learning Models Implemented

The following models are implemented and compared:

1. Logistic Regression
2. Random Forest
3. Support Vector Machine (SVM)
4. Random Forest with Recursive Feature Elimination (RFE)
5. Proposed Model: AHBRF

Each model is evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

---

## Evaluation Metrics

The following evaluation metrics are used to assess model performance:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix
- ROC Curve

---

## Results

The Random Forest and the proposed AHBRF model achieved the best performance in detecting fraudulent transactions.

The results include:

- Confusion Matrix
- ROC Curve
- Model Comparison Table

---

## How to Run the Project

1. Clone the repository
git clone https://github.com/madhavi8125/Associate_Python_Assessment.git

3. Navigate to the project folder

cd Associate_Python_Assessment


3. Install required libraries


pip install -r requirements.txt


4. Run the main program


python code/main.py


## Project Demonstration Video

You can watch the full project explanation video here:

Video Link:
https://drive.google.com/file/d/1YDsCFeYZu0RlAgi2QKnr7a4ACDk00Kam/view?usp=sharing
