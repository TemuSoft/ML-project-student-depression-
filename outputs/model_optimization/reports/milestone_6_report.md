# Milestone 6: Model Optimization and Additional Analysis

## 1. Baseline Model Results

| Model         |   Accuracy |   Precision |   Recall |   F1_Score |   ROC_AUC |
|:--------------|-----------:|------------:|---------:|-----------:|----------:|
| Decision Tree |     0.9966 |      1      |   0.9875 |     0.9937 |    0.9938 |
| KNN           |     0.9474 |      0.9289 |   0.8708 |     0.8989 |    0.9786 |
| Naive Bayes   |     0.9496 |      0.8884 |   0.9292 |     0.9084 |    0.9875 |
| ANN           |     0.9832 |      0.987  |   0.95   |     0.9682 |    0.9951 |
| SVM           |     0.9877 |      0.9872 |   0.9667 |     0.9768 |    0.9965 |

## 2. Hyperparameter Tuning

| Model         |   Best_CV_F1 |   Best_CV_Precision |   Best_CV_Recall |   Best_CV_ROC_AUC |
|:--------------|-------------:|--------------------:|-----------------:|------------------:|
| Decision Tree |       0.9865 |              0.9866 |           0.9865 |            0.9914 |
| KNN           |       0.9271 |              0.955  |           0.9011 |            0.99   |
| Naive Bayes   |       0.9017 |              0.8857 |           0.9188 |            0.9816 |
| ANN           |       0.9716 |              0.9811 |           0.9625 |            0.9969 |
| SVM           |       0.9791 |              0.9853 |           0.9729 |            0.9969 |

## 3. Optimized Model Results

| Model         |   Accuracy |   Precision |   Recall |   F1_Score |   ROC_AUC |
|:--------------|-----------:|------------:|---------:|-----------:|----------:|
| Decision Tree |     0.9978 |      1      |   0.9917 |     0.9958 |    0.9958 |
| KNN           |     0.9653 |      0.9772 |   0.8917 |     0.9325 |    0.9863 |
| Naive Bayes   |     0.9496 |      0.8884 |   0.9292 |     0.9084 |    0.9875 |
| ANN           |     0.9866 |      0.9872 |   0.9625 |     0.9747 |    0.9975 |
| SVM           |     0.9899 |      0.9793 |   0.9833 |     0.9813 |    0.9972 |

## 4. Baseline vs Optimized Models

| Model         |   Baseline_F1 |   Optimized_F1 |   F1_Improvement |   Baseline_ROC_AUC |   Optimized_ROC_AUC |
|:--------------|--------------:|---------------:|-----------------:|-------------------:|--------------------:|
| Decision Tree |        0.9937 |         0.9958 |           0.0021 |             0.9938 |              0.9958 |
| KNN           |        0.8989 |         0.9325 |           0.0335 |             0.9786 |              0.9863 |
| Naive Bayes   |        0.9084 |         0.9084 |           0      |             0.9875 |              0.9875 |
| ANN           |        0.9682 |         0.9747 |           0.0065 |             0.9951 |              0.9975 |
| SVM           |        0.9768 |         0.9813 |           0.0044 |             0.9965 |              0.9972 |

## 5. Overfitting Investigation

| Model         |   Training_F1 |   Testing_F1 |   F1_Gap |
|:--------------|--------------:|-------------:|---------:|
| Decision Tree |        0.9979 |       0.9958 |   0.0021 |
| KNN           |        1      |       0.9325 |   0.0675 |
| Naive Bayes   |        0.8992 |       0.9084 |  -0.0092 |
| ANN           |        0.9937 |       0.9747 |   0.019  |
| SVM           |        0.9984 |       0.9813 |   0.0171 |

## 6. Feature Importance

| Feature             |   Importance_Mean |   Importance_Std |
|:--------------------|------------------:|-----------------:|
| Health_condition    |            0.6689 |           0.0176 |
| Relationship_status |            0.126  |           0.0135 |
| friend_circle       |            0.0536 |           0.006  |
| Marital_status      |            0.0514 |           0.0046 |
| CGPA                |            0.0497 |           0.0058 |
| Family_background   |            0.0441 |           0.0077 |
| Current_semester    |            0.0258 |           0.0055 |
| Living_style        |            0.0023 |           0.0024 |
| Gender              |            0      |           0      |
| Age                 |            0      |           0      |
| Cost_without_study  |            0      |           0      |
| Home_division       |            0      |           0      |

## 7. Class-Specific Performance

| Model         |   No_Precision |   No_Recall |   Yes_Precision |   Yes_Recall |   Yes_F1 |   Balanced_Accuracy |
|:--------------|---------------:|------------:|----------------:|-------------:|---------:|--------------------:|
| Decision Tree |         0.9969 |      1      |          1      |       0.9917 |   0.9958 |              0.9958 |
| KNN           |         0.9614 |      0.9923 |          0.9772 |       0.8917 |   0.9325 |              0.942  |
| Naive Bayes   |         0.9735 |      0.9571 |          0.8884 |       0.9292 |   0.9084 |              0.9431 |
| ANN           |         0.9863 |      0.9954 |          0.9872 |       0.9625 |   0.9747 |              0.979  |
| SVM           |         0.9939 |      0.9923 |          0.9793 |       0.9833 |   0.9813 |              0.9878 |

## 8. K-means Clustering

|   Number_of_Clusters |   Inertia |   Silhouette_Score |
|---------------------:|----------:|-------------------:|
|                    2 |   26182.9 |             0.1097 |
|                    3 |   24023.5 |             0.1062 |
|                    4 |   22446.2 |             0.1057 |
|                    5 |   21412.5 |             0.1049 |
|                    6 |   20524.7 |             0.0972 |

## 9. Hierarchical Clustering

|   Number_of_Clusters |   Silhouette_Score |
|---------------------:|-------------------:|
|                    2 |             0.0951 |
|                    3 |             0.0978 |
|                    4 |             0.0783 |
|                    5 |             0.0705 |
|                    6 |             0.0641 |

## 10. Limitations

- Findings describe the supplied dataset and do not establish causation.
- Clustering was performed without using the target variable.
- Hierarchical clustering used a sample of training observations.
- Feature importance represents predictive contribution, not causality.
- Results require careful interpretation and independent validation.
