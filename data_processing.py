import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('diabetes_binary_5050split_health_indicators_BRFSS2015.csv')
#print(df.head(10))
# # Check class distribution
# print("Class distribution:")
# print(df['Diabetes_binary'].value_counts())
#
# plt.figure(figsize=(6,6))
# df['Diabetes_binary'].value_counts().plot.pie(
#     autopct='%.1f%%',
#     colors=['#66b3ff','#99ff99','#ffcc99'],
#     labels=['No Diabetes', 'Prediabetes', 'Diabetes']
# )
# plt.title("Perfectly Balanced Class Distribution")
# plt.ylabel("")
# plt.savefig('class_balance.png', dpi=300, bbox_inches='tight')

# plt.figure(figsize=(8, 5))
# ax = sns.countplot(data=df, x='Diabetes_binary', palette='Set2')
#
# # Customize plot
# plt.title("Class Distribution", pad=20, fontsize=14)
# plt.xlabel("Diabetes Status", fontsize=12)
# plt.ylabel("Number of Cases", fontsize=12)
# plt.xticks([0, 1, ], ['No Diabetes', 'Diabetes'])
#
# # Add exact counts on top of bars
# for p in ax.patches:
#     ax.annotate(f'{p.get_height():,}',
#                 (p.get_x() + p.get_width()/2., p.get_height()),
#                 ha='center', va='center',
#                 xytext=(0, 5),
#                 textcoords='offset points')
#
# plt.grid(axis='y', alpha=0.3)
# plt.tight_layout()
# plt.savefig('balanced_class_distribution.png', dpi=300, bbox_inches='tight')
# plt.close()

# Load your dataset
#df = pd.read_csv('diabetes_012_health_indicators_BRFSS2015.csv')
# --- Dataset Size Info ---
num_data_points = len(df)
num_features = len(df.columns)
file_size_mb = round(df.memory_usage(deep=True).sum() / (1024*1024), 2)

summary = pd.DataFrame({
    "Metric": ["Number of data points",
               "Number of features",
               "Approximate file size"],
    "Value": [f"{num_data_points:,}",
              num_features,
              f"{file_size_mb} MB"]
})

# --- Class Distribution Info ---
diabetes_counts = df["Diabetes_binary"].value_counts().sort_index()
diabetes_labels = {0: "No diabetes", 1: "Diabetes"}

class_dist = pd.DataFrame({
    "Metric": [diabetes_labels[i] for i in diabetes_counts.index],
    "Value": [f"{count:,} ({count/num_data_points*100:.2f}\\%)"
              for count in diabetes_counts.values]
})

# --- Combine into one table with clean section headers ---
header1 = pd.DataFrame({"Metric": [r"\multicolumn{2}{l}{\textbf{Dataset Information}} \\"], "Value": [""]})
header2 = pd.DataFrame({"Metric": [r"\multicolumn{2}{l}{\textbf{Class Distribution}} \\"], "Value": [""]})

combined = pd.concat([header1, summary, header2, class_dist], ignore_index=True)

# Export to LaTeX
latex_combined = combined.to_latex(
    index=False,
    escape=False,  # allow \multicolumn to pass through
    caption="Dataset Overview: Size and Class Distribution",
    label="tab:dataset_overview",
    position="h"
)

print(latex_combined)
