# Iris Flower Classification - AIA College Project

## 1. Project objective
This beginner-level machine learning project predicts the species of an Iris flower
 (Setosa, Versicolor, or Virginica) using four flower measurements.

## 2. Dataset
- Dataset: Iris Species
- Kaggle source: https://www.kaggle.com/datasets/uciml/iris
- 150 records and 4 measurement features plus the target label.
- The included `data/Iris.csv` contains the standard Iris observations in the Kaggle column format.

## 3. Why Logistic Regression?
This is a supervised, multi-class classification problem. Logistic Regression is a
good beginner model because it is simple, fast, interpretable, and works well on
small datasets. The features are numerical, so they are standardized before training.

## 4. Preprocessing
1. Check and remove missing values.
2. Remove duplicate rows.
3. Drop `Id` because it is only a record identifier.
4. Encode the target species labels into numbers.
5. Calculate feature correlations and save a heatmap.
6. Standardize numerical features.

## 5. Train/test split
The data is divided into 80% training data and 20% testing data. `stratify=y`
keeps the class proportions similar in both sets.

## 6. Model training and evaluation
The Logistic Regression model is trained on the training set. It is evaluated using:
- Accuracy
- Precision, recall and F1-score
- Confusion matrix

Run the program to see the exact evaluation results on your computer.

## 7. Requirements
Python 3.9 or later is recommended.

Install libraries:
```bash
pip install -r requirements.txt
```

Run:
```bash
python main.py
```

## 8. Project files
- `main.py` - complete Python source code
- `data/Iris.csv` - dataset
- `requirements.txt` - required Python libraries
- `correlation_heatmap.png` and `confusion_matrix.png` - generated when the program runs

## 9. Conclusion
The project demonstrates the basic machine learning workflow: loading data, cleaning,
preprocessing, splitting, training and evaluating a classification model. The model
predicts one of the three Iris species from flower measurements.

## 10. GitHub submission
1. Sign in at https://github.com/
2. Create a new public repository named `iris-flower-classification`.
3. Upload this project's files and folders.
4. Add this README and commit the changes.
5. Submit the repository URL to your teacher.

## 11. Dataset acknowledgement
Iris Species dataset on Kaggle, originally associated with the UCI Iris dataset.

