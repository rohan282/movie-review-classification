# Movie Review Classification

A machine learning project that classifies movie reviews as positive or negative using NLP techniques and a Naive Bayes classifier.

## Dataset

- `train.json` — training set with 25,000 labeled movie reviews
- `test.json` — test set with 25,000 labeled movie reviews
- Each entry contains a `text` field (review) and a `label` field (1 = positive, 0 = negative)

## Project Structure

```
movie_review_classification/
├── train.json
├── test.json
├── moviereview_classification.ipynb
└── movie_review_model.joblib
```

## Approach

**Preprocessing**
- Lowercasing and removal of special characters
- Tokenization using NLTK
- Stopword removal
- Porter Stemming

**Model**
- Count Vectorization (Bag of Words)
- Naive Bayes Classifier
- Hyperparameter tuning via GridSearchCV

**Results**
- Balanced dataset (50/50 positive/negative split)
- 199 duplicate entries removed from test set
- Model saved as `movie_review_model.joblib` for reuse

## Usage

```python
import joblib

model = joblib.load('movie_review_model.joblib')
prediction = model.predict(["This movie was absolutely fantastic!"])
# Output: [1] (positive)
```

## Requirements

```
pandas
numpy
nltk
scikit-learn
joblib
```

Install with:
```bash
pip install pandas numpy nltk scikit-learn joblib
```
