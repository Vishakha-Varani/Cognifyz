# Restaurant Rating Prediction System

## Overview

The Restaurant Rating Prediction System is a Machine Learning project developed to predict the aggregate rating of a restaurant based on various restaurant-related features. The project includes data preprocessing, model training, evaluation, feature importance analysis, and a graphical user interface (GUI) for user interaction.

## Objective

The primary objective of this project is to build a regression model that can accurately predict restaurant ratings using restaurant attributes such as votes, average cost for two, and price range.

## Features

* Data preprocessing and cleaning
* Handling missing values
* Feature selection and analysis
* Random Forest Regression model training
* Model performance evaluation
* Feature importance visualization
* GUI-based prediction system using Tkinter
* Real-time restaurant rating prediction

## Dataset

The dataset contains restaurant information such as:

* Restaurant Name
* City
* Cuisines
* Average Cost for Two
* Price Range
* Votes
* Aggregate Rating
* Online Delivery Availability
* Table Booking Availability

Target Variable:

* Aggregate Rating

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib
* Tkinter

## Machine Learning Workflow

1. Load and preprocess the dataset.
2. Handle missing values.
3. Select relevant features.
4. Split data into training and testing sets.
5. Train the Random Forest Regression model.
6. Evaluate model performance using regression metrics.
7. Analyze feature importance.
8. Predict restaurant ratings through the GUI.

## Evaluation Metrics

The model performance is evaluated using:

* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* Mean Absolute Error (MAE)
* R² Score

## Project Structure

Restaurant-Rating-Prediction-System/

├── Dataset.csv

├── restaurant_rating_predictor.py

├── README.md

├── requirements.txt

└── screenshots/

```
├── gui.png

├── prediction.png

└── feature_importance.png
```

## Installation

1. Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_LINK

2. Install required packages:

pip install -r requirements.txt

3. Run the application:

python restaurant_rating_predictor.py

## Results

The Random Forest Regressor achieved effective prediction performance and identified the most influential factors affecting restaurant ratings. Feature importance analysis revealed that customer votes, average cost, and price range significantly impact restaurant ratings.

## Future Enhancements

* Integration of advanced machine learning models
* Deployment as a web application
* Real-time restaurant recommendation system
* Enhanced data visualization dashboard
* Model optimization using hyperparameter tuning

## Author

Vishakha Varani

Machine Learning Intern – Cognifyz Technologies
