# Model Evaluation and Comparison Report

## 1. Evaluation Metrics

| Model         |   Accuracy |   Precision |   Recall |   F1_Score |   ROC_AUC |
|:--------------|-----------:|------------:|---------:|-----------:|----------:|
| Decision Tree |     0.9966 |      1      |   0.9875 |     0.9937 |    0.9938 |
| KNN           |     0.9474 |      0.9289 |   0.8708 |     0.8989 |    0.9786 |
| Naive Bayes   |     0.9496 |      0.8884 |   0.9292 |     0.9084 |    0.9875 |
| ANN           |     0.9832 |      0.987  |   0.95   |     0.9682 |    0.9951 |
| SVM           |     0.9877 |      0.9872 |   0.9667 |     0.9768 |    0.9965 |

## 2. Model Ranking

|   Rank | Model         |   Accuracy |   Precision |   Recall |   F1_Score |   ROC_AUC |
|-------:|:--------------|-----------:|------------:|---------:|-----------:|----------:|
|      1 | Decision Tree |     0.9966 |      1      |   0.9875 |     0.9937 |    0.9938 |
|      2 | SVM           |     0.9877 |      0.9872 |   0.9667 |     0.9768 |    0.9965 |
|      3 | ANN           |     0.9832 |      0.987  |   0.95   |     0.9682 |    0.9951 |
|      4 | Naive Bayes   |     0.9496 |      0.8884 |   0.9292 |     0.9084 |    0.9875 |
|      5 | KNN           |     0.9474 |      0.9289 |   0.8708 |     0.8989 |    0.9786 |

## 3. Notes
- Recorded dataset labels only; false negatives matter under class imbalance.
