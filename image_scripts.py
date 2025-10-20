import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Config ---
csv_path = r"C:\XXXX\thesis\production_output\xgb_grid_results.csv"   # path to your results file
out_path = r"C:\XXXX\thesis\production_output\xgb_grid_heatmap.png"   # output image filename

# --- Load results ---
df_results = pd.read_csv(csv_path)

# --- Pivot table for heatmap (accuracy vs max_depth and n_estimators) ---
pivot_table = df_results.pivot_table(
    values="accuracy",
    index="max_depth",
    columns="n_estimators"
)

# --- Create heatmap ---
plt.figure(figsize=(6, 4))
sns.heatmap(pivot_table, annot=True, fmt=".3f", cmap="viridis", cbar_kws={'label': 'Accuracy'})
plt.title("XGBoost Accuracy across max_depth and n_estimators")
plt.ylabel("Max Depth")
plt.xlabel("Number of Estimators")
plt.tight_layout()

# --- Save image ---
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Heatmap saved as {os.path.abspath(out_path)}")
