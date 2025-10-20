import pandas as pd
import xgboost as xgb
from xgboost import plot_importance
import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import classification_report, roc_auc_score, ConfusionMatrixDisplay, precision_score, recall_score, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
import os
########
# Load Data
def load_data(path):
    df = pd.read_csv(path)
    X = df.drop(columns=['Diabetes_binary'])
    y = df['Diabetes_binary']
    return X, y

#print(df.head())

#####

def train_xgboost(X,y):
    model = xgb.XGBClassifier(
        use_label_encoder=False,
        eval_metric='logloss',
        scale_pos_weight=1,
        n_estimators=150,
        random_state=42,
        n_jobs=-1,
        tree_method='hist',
        predictor='cpu_predictor'
    )
    model.fit(X, y)
    return model
def plot_xgboost_gain(model, out_path):
    plot_importance(model, importance_type='gain', max_num_features=15, title='XGBoost Gain')
    plt.tight_layout()
    plt.savefig(os.path.join(out_path, 'XGBoost_Gain.png'), dpi=300)
    plt.close()

def calculate_cumulative_gain(model, out_path):
    booster = model.get_booster()
    importance_dict = booster.get_score(importance_type='gain')
    importance_df = pd.DataFrame({
        'Feature': list(importance_dict.keys()),
        'Gain': list(importance_dict.values())
    }).sort_values(by='Gain', ascending=False)

    importance_df['Cumulative_Gain'] = importance_df['Gain'].cumsum()
    importance_df['Percentage_Gain'] = 100 * importance_df['Cumulative_Gain'] / importance_df['Gain'].sum()
    importance_df = importance_df.round(2)

    plt.figure(figsize=(12, 7))
    plt.step(range(1, len(importance_df)+1), importance_df['Percentage_Gain'], where='post', linewidth=2.5, color='royalblue')
    plt.scatter(range(1, len(importance_df)+1), importance_df['Percentage_Gain'], color='red', s=60, zorder=3)

    for i, (n, gain) in enumerate(zip(range(1, len(importance_df)+1), importance_df['Percentage_Gain'])):
        if i % 3 == 0 or i == len(importance_df)-1:
            plt.annotate(f'{gain:.1f}%', (n, gain), textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)

    plt.xticks(range(1, len(importance_df)+1))
    plt.yticks(range(0, 101, 10))
    plt.xlabel('Number of Top Features Used', fontsize=12)
    plt.ylabel('Cumulative Gain (%)', fontsize=12)
    plt.title('Feature Importance: Cumulative Gain Analysis', pad=20, fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.axhline(y=80, color='gray', linestyle=':', alpha=0.5)
    plt.axhline(y=90, color='gray', linestyle=':', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_path, 'cumulative_gain_curve_enhanced.png'), dpi=300)
    plt.close()

    return importance_df

def evaluate_decision_trees(X_train, X_test, y_train, y_test, depths, out_path):
    metrics_summary = []

    for depth in depths:
        dt_model = DecisionTreeClassifier(max_depth=depth, criterion='entropy', min_samples_split=50, random_state=42)
        dt_model.fit(X_train, y_train)

        y_pred = dt_model.predict(X_test)
        y_proba = dt_model.predict_proba(X_test)[:, 1]

        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)

        metrics_summary.append({
            "Depth": depth,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": roc_auc
        })

        print(f'\n=== Depth: {depth} Evaluation ===')
        print(classification_report(y_test, y_pred))
        print(f"ROC AUC: {roc_auc:.3f}")

        ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
        plt.title(f'Depth: {depth} Confusion Matrix')
        plt.savefig(os.path.join(out_path, f'confusion_matrix_depth_{depth}.png'), dpi=300)
        plt.close()

        fig_width = max(30, depth * 6)
        fig_height = max(15, depth * 3)
        plt.figure(figsize=(fig_width, fig_height))
        plot_tree(dt_model, feature_names=X_train.columns, max_depth=depth, filled=True,
                  fontsize=8 if depth <= 5 else 6, rounded=True, precision=2, proportion=True)
        plt.title(f'Decision Tree (Depth={depth})')
        plt.savefig(os.path.join(out_path, f'decision_tree_depth_{depth}.png'), dpi=300)
        plt.close()

        used_features = X_train.columns[dt_model.feature_importances_ > 0]
        print(f"Used features for depth {depth}: {list(used_features)}\n")

        # Save tree rules to file
        rules = export_text(dt_model, feature_names=list(X_train.columns))
        with open(os.path.join(out_path, f'tree_rules_depth_{depth}.txt'), 'w') as f:
            f.write(rules)

    metrics_df = pd.DataFrame(metrics_summary)
    metrics_df.to_csv(os.path.join(out_path, "decision_tree_metrics.csv"), index=False)
    print("\nSaved all decision tree metrics to 'decision_tree_metrics.csv'")
    
def main():
    data_path = 'diabetes_binary_5050split_health_indicators_BRFSS2015.csv'
    out_path = 'output'
    os.makedirs(out_path, exist_ok=True)

    X, y = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = train_xgboost(X, y)
    plot_xgboost_gain(model, out_path)
    gain_df = calculate_cumulative_gain(model, out_path)
    print(gain_df)

    evaluate_decision_trees(X_train, X_test, y_train, y_test, depths=[3,4, 5, 6, 7, 8, 9, 10], out_path=out_path)

if __name__ == "__main__":
    main()