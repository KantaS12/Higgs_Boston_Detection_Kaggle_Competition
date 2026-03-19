import pandas as pd
from autogluon.tabular import TabularPredictor

print("1. Loading Data...")
# Load the datasets directly. AutoGluon doesn't need you to split X and y!
train_df = pd.read_csv('/home/kantas/koa_scratch/Higgs_Boston_Detection_Kaggle_Competition/data/higgs-boson-detection-2026/train.csv')
test_df = pd.read_csv('/home/kantas/koa_scratch/Higgs_Boston_Detection_Kaggle_Competition/data/higgs-boson-detection-2026/test.csv')

# Identify the target column (Column 0)
target_column = train_df.columns[0]

print("\n2. Launching AutoGluon (Best Quality Preset)...")
# time_limit=43200 is 12 hours in seconds.
predictor = TabularPredictor(label=target_column, eval_metric='roc_auc').fit(
    train_data=train_df, 
    time_limit=64800, 
    presets='best_quality',
    verbosity=2
)

print("\n3. Training Complete. Here is the AutoGluon Leaderboard:")
leaderboard = predictor.leaderboard()
print(leaderboard)

print("\n4. Generating Kaggle Submission...")
# AutoGluon's predict_proba returns a DataFrame of probabilities for both Class 0 and Class 1.
positive_class = predictor.positive_class
test_probabilities = predictor.predict_proba(test_df)[positive_class]

submission_df = pd.DataFrame({
    'Id': test_df.index.astype(str),
    'Predicted': test_probabilities
})

output_path = "autogluon_18hrs_max_submission.csv"
submission_df.to_csv(output_path, index=False)
print(f"Success. Predictions saved to {output_path}.")