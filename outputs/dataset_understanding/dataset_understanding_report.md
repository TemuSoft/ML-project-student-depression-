
# Student Depression Dataset
## Automated Dataset Understanding Report

Generated: 2026-12-28 10:29:27

## 1. Dataset Overview

- Total records: 4,464
- Total columns: 13
- Numerical columns: 4
- Categorical columns: 9
- Duplicate records: 0
- Total missing values: 0

## 2. Target Variable

Target variable: Depression

| Depression   |   Count |   Percentage |
|:-------------|--------:|-------------:|
| No           |    3263 |      73.0959 |
| Yes          |    1201 |      26.9041 |

## 3. Column Information

| Column              | Description                                           | Data_Type   |   Unique_Values |   Missing_Values | Role                 |
|:--------------------|:------------------------------------------------------|:------------|----------------:|-----------------:|:---------------------|
| Gender              | Gender of the respondent                              | str         |               2 |                0 | Independent Variable |
| Age                 | Age of the student in years                           | int64       |              12 |                0 | Independent Variable |
| Family_background   | Economic or class status of the family                | str         |               3 |                0 | Independent Variable |
| Relationship_status | Romantic relationship status                          | str         |               3 |                0 | Independent Variable |
| Marital_status      | Marital status of the respondent                      | str         |               3 |                0 | Independent Variable |
| Living_style        | Current living arrangement                            | str         |               2 |                0 | Independent Variable |
| Current_semester    | Current academic semester                             | int64       |              14 |                0 | Independent Variable |
| CGPA                | Cumulative Grade Point Average                        | float64     |             169 |                0 | Independent Variable |
| friend_circle       | Whether the respondent has an active friend circle    | str         |               2 |                0 | Independent Variable |
| Health_condition    | General physical health condition                     | str         |               4 |                0 | Independent Variable |
| Cost_without_study  | Estimated living expenses excluding educational fees  | int64       |            1970 |                0 | Independent Variable |
| Home_division       | Home region or division of the respondent             | str         |               8 |                0 | Independent Variable |
| Depression          | Target variable indicating recorded depression status | str         |               2 |                0 | Target               |

## 4. Numerical Statistics

|                    |   count |        mean |         std |   min |     25% |     50% |     75% |   max |   median |   mode |    variance |   missing |
|:-------------------|--------:|------------:|------------:|------:|--------:|--------:|--------:|------:|---------:|-------:|------------:|----------:|
| Age                |    4464 |    22.6192  |    2.02298  | 17    |   21    |   23    |    24   |    28 |    23    |     23 | 4.09245     |         0 |
| Current_semester   |    4464 |     5.40121 |    2.57848  |  0    |    3    |    5    |     7   |    13 |     5    |      5 | 6.64854     |         0 |
| CGPA               |    4464 |     3.41275 |    0.385605 |  2.25 |    3.15 |    3.49 |     3.7 |     4 |     3.49 |      3 | 0.148691    |         0 |
| Cost_without_study |    4464 | 11243       | 6640.14     |  0    | 6100    | 9500    | 15439   | 32000 |  9500    |  10000 | 4.40915e+07 |         0 |

## 5. Missing Value Analysis

|                     |   Missing_Count |   Missing_Percentage |
|:--------------------|----------------:|---------------------:|
| Gender              |               0 |                    0 |
| Age                 |               0 |                    0 |
| Family_background   |               0 |                    0 |
| Relationship_status |               0 |                    0 |
| Marital_status      |               0 |                    0 |
| Living_style        |               0 |                    0 |
| Current_semester    |               0 |                    0 |
| CGPA                |               0 |                    0 |
| friend_circle       |               0 |                    0 |
| Health_condition    |               0 |                    0 |
| Cost_without_study  |               0 |                    0 |
| Home_division       |               0 |                    0 |
| Depression          |               0 |                    0 |

## 6. Categorical Features

Gender, Family_background, Relationship_status, Marital_status, Living_style, friend_circle, Health_condition, Home_division, Depression

## 7. Dataset Source

Kaggle:
https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset

Original publication:
Mendeley Data - Obaidul Haque and Samiul Alom.

## 8. Important Notes

This report describes the dataset before preprocessing.

No missing-value imputation, duplicate removal, feature encoding,
feature scaling, or model training is performed in this phase.

The dataset's Depression column represents the recorded dataset
label and should not be interpreted as a clinical diagnosis.
