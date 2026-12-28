# Exploratory Data Analysis Report

## 1. Dataset Overview

- Total records: 4464
- Total columns: 13
- Numerical features: 4
- Categorical features: 8
- Target variable: Depression

## 2. Target Distribution

| Depression   |   Count |   Percentage |
|:-------------|--------:|-------------:|
| No           |    3263 |         73.1 |
| Yes          |    1201 |         26.9 |

## 3. Numerical Summary

|                    |   count |      mean |      std |   min |     25% |     50% |     75% |   max |   median |    variance |
|:-------------------|--------:|----------:|---------:|------:|--------:|--------:|--------:|------:|---------:|------------:|
| Age                |    4464 |    22.619 |    2.023 | 17    |   21    |   23    |    24   |    28 |    23    | 4.092       |
| Current_semester   |    4464 |     5.401 |    2.578 |  0    |    3    |    5    |     7   |    13 |     5    | 6.649       |
| CGPA               |    4464 |     3.413 |    0.386 |  2.25 |    3.15 |    3.49 |     3.7 |     4 |     3.49 | 0.149       |
| Cost_without_study |    4464 | 11243     | 6640.14  |  0    | 6100    | 9500    | 15439   | 32000 |  9500    | 4.40915e+07 |

## 4. Categorical Features

### Gender

| Gender   |   count |
|:---------|--------:|
| Female   |    2462 |
| Male     |    2002 |

### Family_background

| Family_background   |   count |
|:--------------------|--------:|
| Middle class        |    2642 |
| Lower Middle class  |    1151 |
| Rich class          |     671 |

### Relationship_status

| Relationship_status   |   count |
|:----------------------|--------:|
| Single                |    2803 |
| In a Relationship     |    1457 |
| Complicated           |     204 |

### Marital_status

| Marital_status   |   count |
|:-----------------|--------:|
| Unmarried        |    3619 |
| Married          |     725 |
| Separated        |     120 |

### Living_style

| Living_style   |   count |
|:---------------|--------:|
| Bachelor       |    2449 |
| Family         |    2015 |

### friend_circle

| friend_circle   |   count |
|:----------------|--------:|
| Yes             |    3215 |
| No              |    1249 |

### Health_condition

| Health_condition   |   count |
|:-------------------|--------:|
| Normal             |    1787 |
| Good               |    1162 |
| Abnormal           |     881 |
| Critical           |     634 |

### Home_division

| Home_division   |   count |
|:----------------|--------:|
| Dhaka           |    1527 |
| Khulna          |     548 |
| Rajshahi        |     488 |
| Sylhet          |     445 |
| Chittagong      |     400 |
| Rangpur         |     363 |
| Barisal         |     355 |
| Mymensingh      |     338 |

## 5. EDA Limitations and Notes

- Results describe this dataset and do not establish causation.
- Target labels represent recorded dataset labels, not clinical diagnoses.
- Category percentages should be interpreted alongside sample counts.
- Numerical correlation does not capture all relationships.
- No feature has been removed based solely on EDA findings.
