# Model Evaluation and Comparison Report

## 1. Overview

Five supervised classification algorithms were evaluated using the same held-out test dataset.

## 2. Evaluation Metrics

| Model         |   Accuracy |   Precision |   Recall |   F1_Score |   ROC_AUC |
|:--------------|-----------:|------------:|---------:|-----------:|----------:|
| Decision Tree |     0.9966 |      1      |   0.9875 |     0.9937 |    0.9938 |
| KNN           |     0.9474 |      0.9289 |   0.8708 |     0.8989 |    0.9786 |
| Naive Bayes   |     0.9496 |      0.8884 |   0.9292 |     0.9084 |    0.9875 |
| ANN           |     0.9832 |      0.987  |   0.95   |     0.9682 |    0.9951 |
| SVM           |     0.9877 |      0.9872 |   0.9667 |     0.9768 |    0.9965 |

## 3. Model Ranking

|   Rank | Model         |   Accuracy |   Precision |   Recall |   F1_Score |   ROC_AUC |
|-------:|:--------------|-----------:|------------:|---------:|-----------:|----------:|
|      1 | Decision Tree |     0.9966 |      1      |   0.9875 |     0.9937 |    0.9938 |
|      2 | SVM           |     0.9877 |      0.9872 |   0.9667 |     0.9768 |    0.9965 |
|      3 | ANN           |     0.9832 |      0.987  |   0.95   |     0.9682 |    0.9951 |
|      4 | Naive Bayes   |     0.9496 |      0.8884 |   0.9292 |     0.9084 |    0.9875 |
|      5 | KNN           |     0.9474 |      0.9289 |   0.8708 |     0.8989 |    0.9786 |

## 4. Evaluation Methods

- Accuracy
- Precision for the positive class
- Recall for the positive class
- F1-score for the positive class
- ROC-AUC
- Confusion matrices
- Training time

## 5. Interpretation Notes

- Accuracy should not be used alone because the target classes are imbalanced.
- Precision and recall describe different types of model errors.
- ROC-AUC measures discrimination across thresholds.
- Training time depends on the computing environment.
- These results concern recorded dataset labels, not clinical diagnoses.
- Model performance does not establish causal relationships.
