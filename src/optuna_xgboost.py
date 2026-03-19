import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import optuna.visualization as vis

print("1. Loading Data...")
train_df = pd.read_csv('/home/kantas/koa_scratch/Higgs_Boston_Detection_Kaggle_Competition/data/higgs-boson-detection-2026/train.csv')
test_df = pd.read_csv('/home/kantas/koa_scratch/Higgs_Boston_Detection_Kaggle_Competition/data/higgs-boson-detection-2026/test.csv')

# Split features and labels
y = train_df.iloc[:, 0].values.astype(int)
X = train_df.iloc[:, 1:].values
X_test = test_df.values

# Create a clean 80/20 split for validation
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

def objective(trial):
    # Define the hyperparameter search space
    param = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'tree_method': 'hist',
        'device': 'cuda',
        'lambda': trial.suggest_float('lambda', 1e-3, 10.0, log=True),
        'alpha': trial.suggest_float('alpha', 1e-3, 10.0, log=True),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.05),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'n_estimators': 2000 # Max trees (we will use early stopping to halt it)
    }

    # Train the XGBoost model with the current hyperparameters
    model = xgb.XGBClassifier(**param, early_stopping_rounds=50)
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False # Keep the logs clean
    )

    # Evaluate and return the AUC score to Optuna
    preds = model.predict_proba(X_val)[:, 1]
    auc_score = roc_auc_score(y_val, preds)
    return auc_score

print("\nLaunching Optuna Hyperparameter Hunt...")
study = optuna.create_study(direction='maximize')

study.optimize(objective, n_trials=300, timeout=28800)

fig_importance = vis.plot_param_importances(study)
fig_importance.write_html("optuna_importance.html")

fig_contour = vis.plot_contour(study, params=['max_depth', 'learning_rate'])
fig_contour.write_html("optuna_contour.html")

fig_history = vis.plot_optimization_history(study)
fig_history.write_html("optuna_history.html")

print("\nHunt Complete. Best Hyperparameters Found:")
print(study.best_trial.params)
print(f"Best Validation AUC: {study.best_trial.value:.4f}")

print("\nTraining Final Master Model...")
# Take the absolute best settings Optuna found and train one final model
best_params = study.best_trial.params
best_params['objective'] = 'binary:logistic'
best_params['eval_metric'] = 'auc'
best_params['tree_method'] = 'hist'
best_params['device'] = 'cuda'
best_params['n_estimators'] = 2000

final_model = xgb.XGBClassifier(**best_params, early_stopping_rounds=50)
final_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=100
)

print("\nGenerating Kaggle Submission...")
test_probabilities = final_model.predict_proba(X_test)[:, 1]

submission_df = pd.DataFrame({
    'Id': test_df.index.astype(str),
    'Predicted': test_probabilities
})

output_path = "xgboost_optuna_submission.csv"
submission_df.to_csv(output_path, index=False)
print(f"Success. Predictions saved to {output_path}")