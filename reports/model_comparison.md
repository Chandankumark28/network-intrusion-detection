# Model comparison (CICIDS2017, attack-category classification)

Selection criterion: highest **validation** macro-F1. Test split = natural class distribution, never used for training or selection.

| model               | framework        |   val_f1_macro |   test_accuracy |   test_precision_macro |   test_recall_macro |   test_f1_macro |   test_f1_weighted |   test_roc_auc_ovr |   binary_detection_rate |   binary_fpr |   binary_roc_auc |   train_s |   infer_ms_per_1k |
|:--------------------|:-----------------|---------------:|----------------:|-----------------------:|--------------------:|----------------:|-------------------:|-------------------:|------------------------:|-------------:|-----------------:|----------:|------------------:|
| random_forest       | scikit-learn     |         0.9447 |          0.9990 |                 0.9505 |              0.9406 |          0.9342 |             0.9991 |             0.9999 |                  0.9992 |       0.0010 |           1.0000 |  107.0000 |           13.4760 |
| decision_tree       | scikit-learn     |         0.8810 |          0.9986 |                 0.8699 |              0.9400 |          0.8994 |             0.9987 |             0.9700 |                  0.9995 |       0.0015 |           0.9994 |   28.1000 |            0.4610 |
| tf_dnn              | tensorflow/keras |         0.8073 |          0.9935 |                 0.7538 |              0.9110 |          0.7904 |             0.9951 |             0.9993 |                  0.9972 |       0.0072 |           0.9999 |   41.8000 |            1.6310 |
| logistic_regression | scikit-learn     |         0.7845 |          0.9875 |                 0.7253 |              0.9339 |          0.7716 |             0.9912 |             0.9994 |                  0.9981 |       0.0145 |           0.9997 |   40.8000 |            0.3600 |

## Threat risk-score regression (0-100)

| model | val MAE | val RMSE | test MAE | test RMSE | test R2 |
|---|---|---|---|---|---|
| risk_hgb_regressor | 0.2351 | 1.7327 | 0.2344 | 1.7497 | 0.9946 |
| risk_ridge_regressor | 6.5023 | 10.4623 | 6.4814 | 10.4184 | 0.8096 |

## K-Means clustering

k = 12 (best silhouette); adjusted_rand_index = 0.1303, normalized_mutual_info = 0.3043, anomaly_threshold_distance = 13.8815, anomaly_flag_rate_on_attacks = 0.0009, anomaly_flag_rate_on_normal = 0.0051, attacks_in_unusual_clusters = 0.9001

**Best model: `random_forest`**