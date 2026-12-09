# Explainable AI for Phishing Website Detection

**Author:** Avinash Jindal  
**Course:** Capstone (MSAI-699-B01)  
**Institution:** University of the Cumberlands

## Project Overview

This project evaluates machine learning models for detecting phishing websites using URL and webpage characteristics. I compared Logistic Regression with an engineered Random Forest model to evaluate accuracy, recall, false positives, false negatives, and computational efficiency.

## Dataset

I used the PhiUSIIL Phishing URL dataset from the UCI Machine Learning Repository.

- Total records: 235,795
- Selected predictors: 44
- Positive class: Phishing (1)

Dataset source: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

## Model Performance

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 99.9343% | 99.9788% |
| Precision | 99.9703% | 99.9802% |
| Recall | 99.8762% | 99.9703% |
| F1-score | 99.9232% | 99.9752% |
| False positives | 6 | 4 |
| False negatives | 25 | 6 |

Random Forest reduced missed phishing websites by 76% compared with Logistic Regression.

## Testing and Evaluation

I performed three-fold cross-validation, held-out testing, error analysis, and domain-disjoint sensitivity testing. The domain-disjoint experiment achieved 99.9914% accuracy with no overlapping domain strings between the training and testing groups.

## Application Demonstration

I created a Streamlit application to demonstrate predictions from the trained Random Forest model using actual held-out test records.

The interface includes correct phishing detection, correct legitimate classification, missed phishing examples, and false-positive examples.

## Running the Application

Install dependencies:

`python -m pip install -r requirements_week8.txt`

Download the UCI dataset and place the CSV in the project folder.

Prepare the model:

`python prepare_demo.py --csv PhiUSIIL_Phishing_URL_Dataset.csv`

Start the application:

`python -m streamlit run demo_app.py`

## Limitations

This is a research prototype, not a production-ready phishing detection tool. Additional evaluation using newly collected phishing websites, independent datasets, and operational security testing would be necessary before deployment.
