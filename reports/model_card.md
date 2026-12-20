# DeliverIQ · model card 50fe51e9afe6

Trained 2026-12-20T12:11:50.988019+00:00 UTC · seed 42 · Python 3.11.18 · scikit-learn 1.5.2

**Scope.** Estimate checkout-to-door minutes and risk of a rating of at most two stars. Training used 4000 official historical orders from 5 metros. The hidden test labels were never available. Only use rider and prep values if known at checkout. If these are realized after ordering, retrain without those inputs.

**Selection.** Lasso had the highest pooled held-out R² among the point models. Risk interactions ranked highest by pooled ROC-AUC. Check metrics.csv for stability, time and size before deployment. Shared five stratified outer folds use seed 42. Inner splits tune models and select stopping rounds. Features include order context and, for enriched models, rush hours, distance interactions and experience. Preprocessing fits within each training fold. See folds.csv for parameters.

**Duration.** R² 0.9642, MAE 3.58 min, RMSE 4.54 min.

**Risk.** AUC 0.8184, Brier 0.1636, F1 at 0.5 0.615. The exploratory F1 threshold is 0.32. Check the calibration plot before treating probabilities as frequencies. Coupon costs are scenarios.

**Service promise.** The quantile model targets 90% and the displayed deadline is rounded up and never below the point estimate. Held-out coverage 89.5%, buffer 7.0 min, pinball loss 1.01. Coverage can change across groups.

**Limitations and fairness.** Model and threshold selection reused validation results so performance may be optimistic. Compare city, distance, vehicle, peak and weather slices in segments.csv. Sparse groups have high uncertainty. No protected demographic data was supplied. Avoid punitive rider decisions, causal claims or automated compensation. Recheck missingness, coverage and errors as conditions change.

**Reproduce** with `docker compose run --rm train python reproduce.py`. Input and training source fingerprint `50fe51e9afe66a6ce40c151dc142be8408be400f6773bb38e0a7276ea24469e2`.
