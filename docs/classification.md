# 90-day repeat purchase classification

We set out to predict whether a customer would make another purchase within 90 days of their current one. We are pleased with the results. The Random Forest led the development comparison, CatBoost led the 2024 holdout comparison, and the Oblique Random Forest earned our best public Kaggle score.

## 1. Initial model comparison

We started by handling missing values and preparing categorical inputs such as payment type. We also added seven features that summarised buying behaviour, including how often the customer usually bought and how recent the current purchase was relative to their usual pattern. We fitted the preprocessing and feature selection separately on each training split so the models could be assessed on later purchases.

We compared **11 classifiers and a simple reference model**. Each model was tested once per year from **2020 to 2023**, using purchases from earlier years for training. The training window grew each year. We left a 90-day gap so that every training example had a known outcome before the evaluation period began. The 2024 holdout was reserved for the final evaluation.

All models in this first comparison used a threshold of **0.50**. We ranked them by mean **F1**, which balances precision (how many predicted repeat purchases actually happened) and recall (how many actual repeat purchases the model identified). Average precision and ROC-AUC help us assess how well the models rank purchases by their likelihood of repeating.

| Model | Mean F1 | Mean precision | Mean recall | Mean average precision | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | **0.7381** | 0.7311 | 0.7482 | 0.8353 | 0.7801 |
| Oblique Random Forest | 0.7338 | 0.7029 | 0.7709 | 0.8182 | 0.7678 |
| Histogram Gradient Boosting | 0.7219 | 0.7420 | 0.7087 | 0.8316 | 0.7707 |
| CatBoost | 0.7219 | 0.7501 | 0.7012 | 0.8382 | 0.7775 |
| Logistic Regression | 0.7165 | 0.7853 | 0.6626 | **0.8400** | **0.7854** |
| AdaBoost | 0.7149 | 0.7635 | 0.6769 | 0.8265 | 0.7740 |
| XGBoost | 0.7134 | 0.7351 | 0.6999 | 0.8318 | 0.7694 |
| Gradient Boosting | 0.7125 | 0.7406 | 0.6910 | 0.8262 | 0.7674 |
| LightGBM | 0.7106 | 0.7418 | 0.6902 | 0.8293 | 0.7654 |
| Dummy (always predicts repeat) | 0.7097 | 0.5513 | 1.0000 | 0.5513 | 0.5000 |
| Decision Tree | 0.6698 | 0.6767 | 0.6702 | 0.7651 | 0.7037 |
| Gaussian Naive Bayes | 0.6523 | 0.8168 | 0.5461 | 0.8012 | 0.7612 |

Random Forest gave the best balance of precision and recall at the chosen threshold. Oblique Random Forest came second and caught more repeat purchases, with more false alarms. Logistic Regression ranked purchases well by probability, but its lower recall at 0.50 held back its F1. The dummy was a useful reference because predicting repeat purchase for everyone already achieved **0.7097 F1**. [Full initial results by year](../results/2026-11-28_13-00-22-945575/classification_cv.csv)

## 2. How we tuned the finalists

We tuned **Random Forest**, **Oblique Random Forest** and **CatBoost**. The first two led the initial F1 ranking. CatBoost gave us a boosting model to compare with the two forests, with F1 similar to Histogram Gradient Boosting and higher average precision.

We used **Optuna with TPE**, the approach demonstrated in class. It starts by trying random settings, then uses the results of earlier trials to decide which settings to try next. For the forests we tried settings such as tree depth and the minimum number of examples per leaf. For CatBoost we tested settings such as tree depth, learning rate and the number of boosting rounds.

For each model and each evaluation year, we ran **15 trials**. We chose the settings using three smaller time splits within the training data, then scored the chosen settings on the later evaluation year. We also tested a decision threshold chosen using only those smaller splits. This gave us three comparisons on the same years.

| Model | Baseline F1 at 0.50 | Tuned F1 at 0.50 | Tuned F1 with a threshold selected on training splits |
|---|---:|---:|---:|
| Random Forest | **0.7381** | 0.7366 | **0.7381** |
| Oblique Random Forest | 0.7338 | **0.7364** | 0.7318 |
| CatBoost | 0.7219 | 0.7233 | **0.7271** |

Tuning improved the Oblique Random Forest at the fixed threshold and CatBoost with a selected threshold. The two Random Forest variants shown at **0.7381** tie when rounded to four decimal places. The original version had a slightly higher unrounded mean and varied less across years, so we selected it at threshold **0.50** before opening the 2024 holdout.

We later tried two smaller changes on the 2020–2023 folds. Removing all seven engineered features increased mean F1 to **0.7431**, although average precision fell slightly. Giving both classes balanced weights lowered mean F1 to **0.7201**. We recorded both as exploratory checks because they took place after the first 2024 evaluation. [Full tuning and follow-up results](../notebooks/classification_modeling.ipynb)

## 3. Final results

We first evaluated the selected Random Forest on **757 purchases from 2024**. It achieved **0.7788 F1**, ahead of the dummy at **0.7519**. We then compared all three finalists on those same purchases. The tuned models used settings and thresholds selected using pre-2024 data.

| Finalist | Threshold | F1 in 2024 | Precision in 2024 | Recall in 2024 | Kaggle public score |
|---|---:|---:|---:|---:|---:|
| Random Forest baseline | 0.500 | 0.7788 | **0.8023** | 0.7566 | 0.79473 |
| Oblique Random Forest tuned | 0.500 | 0.7716 | 0.7691 | 0.7741 | **0.81025** |
| CatBoost tuned | 0.425 | **0.7930** | 0.7442 | **0.8487** | 0.79702 |

The **CatBoost** configuration identified **42 more repeat purchases** than Random Forest in 2024 and generated **48 more false alarms**. On the public Kaggle leaderboard, the **Oblique Random Forest** led by **0.01552** over the Random Forest. We are happy with the outcome. The development results gave us a clear model choice, and testing three finalists showed that each had an advantage at a different stage.

## 4. Reproducing the submissions

We refitted all three submission models on the same **6,469 eligible purchases**. Each saved `.joblib` file contains the model, the fitted preprocessing and the decision threshold. We verified that loading each file reproduces its submitted CSV **byte for byte**, with **986 predictions** in the expected ID order.

| Model | Saved artifact in `models/` |
|---|---|
| Random Forest | `classification_random_forest.joblib` |
| Oblique Random Forest | `classification_oblique_random_forest.joblib` |
| CatBoost | `classification_catboost.joblib` |

Run these commands from the project root after installing the dependencies.

```bash
python -m src.classification_delivery predict --model random_forest
python -m src.classification_delivery predict --model oblique_random_forest
python -m src.classification_delivery predict --model catboost
```

In a clean clone, run the same commands with `train` first to recreate the saved models. The final settings are in [config.yaml](../config.yaml), and the commands write the CSVs to `results/`.

