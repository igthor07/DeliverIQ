# DeliverIQ V2

**Team 11 · C-DAC Mumbai · ML Case Study Hackathon · PS3**

How long will a food order take, and how likely is the customer to give it two stars or less? DeliverIQ answers both questions at checkout. The dashboard also compares rider scenarios and shows a more conservative time for the customer.

## Results

On 4,000 historical orders across five cities, the selected delivery model missed the actual time by **3.58 minutes on average** in absolute terms. The low-rating model ranked orders with a **ROC-AUC of 0.8184**.

| Task | Final model | Pooled out-of-fold result |
|---|---|---|
| Delivery minutes | Lasso, alpha 0.01 | R² 0.9642 · MAE 3.58 min · RMSE 4.54 min |
| Probability of a low rating | L2 logistic regression with interaction features, C 0.05 | ROC-AUC 0.8184 · average precision 0.7281 · Brier score 0.1636 |
| Customer promise | Gradient boosting at the 90th percentile | 89.5% coverage · 7.02 min average buffer |

The **local score of 80.05/100** combines 48.21 points for delivery time and 31.84 for risk ranking. The calculation uses 50 × max(0, R²) + 50 × max(0, 2 × ROC-AUC − 1). The portal scores the hidden test labels separately.

At a 0.50 cutoff, the classifier achieved 75.63% accuracy, 71.64% precision, 53.84% recall and F1 of 0.6148. A separate F1 search on the same validation predictions suggested 0.32 for an alert pilot. The submission preserves the probability of each low rating.

[Model card](MODEL_CARD.md) · [Full metrics](reports/metrics.csv) · [Run summary](reports/report.json) · [Residuals, confusion matrix and ROC](reports/diagnostics.png)

## Run with Docker Desktop

Use Ubuntu with Docker Desktop integration or another Docker Compose environment. Run commands in the project root beside `compose.yaml`. Python, Node.js and Jupyter run inside Docker.

Place the three organizer-provided files in `data/raw/` as `deliveriq_train.csv`, `deliveriq_test.csv` and `deliveriq_sample_submission.csv`. The loader also accepts the three names without the `deliveriq_` prefix. Keep one copy per file.

### Reproduce the experiment

Run this from a clean project copy with the supplied inputs. The first build needs network access. This command refits the models and rewrites the generated reports, predictions and notebook outputs.

    docker compose run --rm --build train python reproduce.py

To run the test suite separately with the built image, use `docker compose run --rm --no-deps --pull never train python -m pytest -q tests/`. The recorded run passed eight tests. All nine notebooks executed successfully. The public notebooks omit sample orders and individual prediction outputs. The private run retains the full outputs.

### Launch the demo

    docker compose up -d --build
    docker compose ps -a

Open the [React dashboard](http://localhost:3000), [FastAPI health check](http://localhost:8000/api/health) or [Streamlit backup](http://localhost:8501). If the app is still starting, check `docker compose logs --tail 40 train`. Stop only this stack with `docker compose stop`.

In **Delivery predictor**, start with Bengaluru on Friday at 9 pm, 6 km, rain, a traffic jam and a bicycle. Record expected minutes, low-rating probability and the promise. Change only the vehicle to motorbike. The difference is a model scenario. It does not prove what would happen after a real reassignment.

## Evidence by notebook

| Notebook | What to inspect |
|---|---|
| [01 · Data quality](notebooks/01_EDA_Data_Quality.ipynb) | Missingness, outliers, distributions, correlations and six findings. Weather is absent on 116 training rows. Mean time is 52.27 minutes versus a median of 47.40. |
| [02 · Features and pipeline](notebooks/02_Features_Pipeline.ipynb) | Compare the original 14 inputs with engineered features. Check fold-specific learning in [src/core.py](src/core.py). |
| [03 · Regression](notebooks/03_Regression_Family.ipynb) | Raw and log versions of five regression methods, coefficient interpretation and logistic odds ratios. |
| [04 · Trees and bagging](notebooks/04_Trees_Bagging_RF.ipynb) | Tree depth selection, bagging, random forest, [out-of-bag scores](reports/folds.csv) and [feature importance](reports/importance.csv). |
| [05 · Boosting](notebooks/05_Boosting.ipynb) | AdaBoost grid search and XGBoost early stopping. See [training curves](reports/curves.csv). |
| [06 · Neural networks](notebooks/06_ANN.ipynb) | Scaled multilayer perceptrons for both targets, learning curves and comparison with forest and XGBoost. |
| [07 · Model selection](notebooks/07_Model_Evaluation.ipynb) | Five-fold means and standard deviations, pooled scores, threshold trade-offs and errors by group. |
| [08 · Statistical analysis](notebooks/08_Statistical_Analysis.ipynb) | Differences in order groups, uncertainty and [adjusted statistical tests](reports/tests.csv). |
| [09 · Promise engine](notebooks/09_Promise_Engine.ipynb) | The 90% goal requires 3,600 orders on time. The model covered 3,580, a gap of 20 orders. |

## Validation design

The [training script](train.py) uses five shuffled folds stratified by low rating, with seed 42. Each fold trains on 3,200 orders and evaluates 800. The ID and both outcomes stay outside the feature matrix. Imputation, category encoding and scaling are fitted on training rows only. The [model code](src/models.py) tunes eligible models on inner splits.

The comparison includes 18 regression and 10 classification configurations, including baselines and the separate promise model. Lasso led eligible point estimates by pooled R². The model labeled `Risk interactions` led classifiers by pooled ROC-AUC. Reusing these folds for selection can make the local results optimistic.

The file `submissions/submission.csv` contains 1,500 rows in the official test order with the columns `id,delivery_min,low_rating`. The validation checks require unique aligned IDs, finite nonnegative minutes and probabilities between 0 and 1.

## DeliverIQ V3

### Advanced Machine Learning Pipeline

- Nonlinear delivery time regression
- Distance and traffic interactions
- Weather and vehicle interactions
- Cross-fitted delivery time estimation
- Regularized logistic regression
- Repeated five-fold stratified cross-validation

### Model Performance

| Metric | V2 | V3 |
|---|---:|---:|
| R² | 0.9642 | 0.9716 |
| RMSE | 4.5372 | 4.0422 |
| MAE | 3.5814 | 3.2176 |
| ROC-AUC | 0.8184 | 0.8294 |
| Accuracy at 0.50 | 75.63% | 76.65% |
| Local Score | 80.05 | 81.52 |

Exploratory accuracy at threshold 0.46 was 76.775%.
All results represent local validation performance.

### Reproduce V3

    docker compose run --rm --build train python train_v3.py --repeat

### Implementation and Evidence

- [V3 Training](train_v3.py)
- [Validation Report](reports/report_v3.json)
- [All Jupyter Notebooks](notebooks/)
- [Model Comparison](reports/metrics.csv)
- [Feature Importance](reports/importance.csv)

The dashboard continues to use V2 models.
V3 is a separate leaderboard experiment.
