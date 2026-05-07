# --------------------------------
# MODEL MAE VALUES
# --------------------------------

results = {
    "XGBoost": 7945687.453200882,
    "Prophet": 720430210.8020198,
    "SARIMA": 1843811354.900501,
    "LSTM": 422097507.9378377
}

# --------------------------------
# FIND BEST MODEL
# --------------------------------

best_model = min(results, key=results.get)

best_mae = results[best_model]

# --------------------------------
# DISPLAY RESULTS
# --------------------------------

print("\nMODEL COMPARISON")

print("\nMAE Scores:")

for model, mae in results.items():
    print(f"{model}: {mae}")

print("\nBEST MODEL:")

print(f"{best_model}")

print(f"\nBest MAE: {best_mae}")