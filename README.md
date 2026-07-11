# Spam Mail Detector

This project builds a simple classifier to distinguish between spam and non-spam (ham) emails using text data.

## Objective
The goal is to train a machine learning model that can predict whether a message is spam or ham based on its content.

## Workflow
1. Load a dataset containing messages and labels.
2. Preprocess the text by converting it to lowercase and cleaning it.
3. Convert the text into numerical features using TF-IDF.
4. Split the data into training and testing sets.
5. Train a Logistic Regression model.
6. Evaluate the model using accuracy, precision, and F1 score.

## Files
- [spam_mail_detector.py](spam_mail_detector.py): main implementation of the classifier
- [test_spam_mail_detector.py](test_spam_mail_detector.py): unit tests for preprocessing and training
- [requirements.txt](requirements.txt): Python dependencies

## Run
```bash
python spam_mail_detector.py
```

## Notes
The script can use a public SMS spam dataset when available. If the download is unavailable, it falls back to a small built-in sample dataset so the project still runs.

##requirements
pandas
scikit-learn
numpy
