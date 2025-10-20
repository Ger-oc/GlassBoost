import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import numpy as np
import pickle
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score, ConfusionMatrixDisplay, precision_score, recall_score, f1_score, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
import os, shap


def set_visual_defaults():
    """Set universal matplotlib/seaborn styles for all plots"""
    sns.set_theme(style='white', palette='colorblind')
    plt.rcParams.update({
        "figure.figsize": (6, 6),
        "figure.constrained_layout.use": True,
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.prop_cycle": plt.cycler(color=sns.color_palette('colorblind')),
        "font.family": "sans-serif",
        "font.weight": "normal",
        "font.size": 14
    })
    pd.plotting.register_matplotlib_converters()


def load_data(path):
    df = pd.read_csv(path)
    X = df.drop(columns=['Diabetes_binary'])
    y = df['Diabetes_binary']
    return df, X, y


def run_xgboost_grid(X, y, param_grid, out_path):
    best_model = None
    best_score = 0
    results = []

    kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    for depth in param_grid['max_depth']:
        for n_est in param_grid['n_estimators']:
            for lr in param_grid['learning_rate']:
                model = xgb.XGBClassifier(
                    eval_metric='logloss',
                    max_depth=depth,
                    n_estimators=n_est,
                    learning_rate=lr,
                    random_state=42,
                    n_jobs=-1,
                    tree_method='hist'
                )

                # Perform cross-validation
                scores = cross_val_score(model, X, y, scoring='accuracy', cv=kfold)
                avg_score = scores.mean()

                results.append({
                    'max_depth': depth,
                    'n_estimators': n_est,
                    'learning_rate': lr,
                    'accuracy': avg_score
                })

                if avg_score > best_score:
                    best_score = avg_score
                    best_model = model

    pd.DataFrame(results).to_csv(os.path.join(out_path, 'xgb_grid_results.csv'), index=False)

    # Refit best model on full training data
    best_model.fit(X, y)
    return best_model


def get_top_features(model, top_n):
    booster = model.get_booster()
    importance_dict = booster.get_score(importance_type='gain')
    importance_df = pd.DataFrame({
        'Feature': list(importance_dict.keys()),
        'Gain': list(importance_dict.values())
    }).sort_values(by='Gain', ascending=False).reset_index(drop=True)
    importance_df['Percentage_Gain'] = 100 * importance_df['Gain'] / importance_df['Gain'].sum()
    importance_df['Cumulative_Gain'] = importance_df['Percentage_Gain'].cumsum()
    top_features = importance_df.head(top_n)['Feature'].tolist()
    importance_df.to_csv('top_features.csv', index=False)
    print(importance_df[['Feature', 'Percentage_Gain', 'Cumulative_Gain']].sort_values(by='Percentage_Gain', ascending=False))
    return importance_df, top_features




def train_cart_models(X, y, feature_list, depth_list, out_path):
    metrics = []
    for n in feature_list:
        top_feats = n["features"]
        X_top = X[top_feats]
        for depth in depth_list:
            X_train, X_test, y_train, y_test = train_test_split(X_top, y, test_size=0.3, stratify=y, random_state=42)
            cart = DecisionTreeClassifier(max_depth=depth, criterion='gini', min_samples_split=50, random_state=42)
            cart.fit(X_train, y_train)
            y_pred = cart.predict(X_test)
            y_proba = cart.predict_proba(X_test)[:, 1]
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc = roc_auc_score(y_test, y_proba)
            cm = confusion_matrix(y_test, y_pred)
            specificity = (cm[0, 0] / (cm[0, 0] + cm[0, 1])) if cm.shape == (2, 2) else np.nan

            metrics.append({
                'top_n': len(top_feats),
                'depth': depth,
                'accuracy': acc,
                'precision': prec,
                'recall': rec,
                'f1': f1,
                'roc_auc': roc,
                'specificity': specificity

            })

            model_name = f'cart_top{len(top_feats)}_depth{depth}.pkl'
            with open(os.path.join(out_path, model_name), 'wb') as f:
                pickle.dump(cart, f)

            fig, ax = plt.subplots(figsize=(20, 10))
            plot_tree(cart, feature_names=top_feats, filled=True, max_depth=depth, proportion=True)
            plt.title(f'CART Tree - Top {len(top_feats)} Features - Depth {depth}')
            plt.savefig(os.path.join(out_path, model_name.replace('.pkl', '.png')), dpi=300, bbox_inches='tight')
            plt.close()

            # Save rules to text file
            rules = export_text(cart, feature_names=top_feats)
            with open(os.path.join(out_path, model_name.replace('.pkl', '_rules.txt')), 'w') as f:
                f.write(rules)

    df_metrics = pd.DataFrame(metrics)
    df_metrics.to_csv(os.path.join(out_path, 'cart_model_metrics.csv'), index=False)
    return df_metrics

import time

def main():
    start_time = time.time()
    data_path = 'diabetes_binary_5050split_health_indicators_BRFSS2015.csv'
    out_path = 'production_output'
    os.makedirs(out_path, exist_ok=True)

    df, X, y = load_data(data_path)
    param_grid = {'max_depth': [ 3,4,5,6,7,8], 'n_estimators': [50, 60, 70, 80, 90, 100], 'learning_rate': [0.2]}
    best_model = run_xgboost_grid(X, y, param_grid, out_path)


    importance_df, top_features_all = get_top_features(best_model, top_n=10)
    importance_df.to_csv(os.path.join(out_path, 'xgb_feature_importance.csv'), index=False)
    # Plot Cumulative Gain of Feature Importances
    plt.figure(figsize=(8, 5))
    sns.lineplot(x=range(1, len(importance_df) + 1), y=importance_df['Percentage_Gain'], marker='o')
    plt.title('Cumulative Gain of XGBoost Feature Importances')
    plt.xlabel('Top N Features')
    plt.ylabel('Cumulative Gain (%)')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_path, 'cumulative_gain_plot.png'))
    plt.close()

    top_n = 5
    top_features_to_plot = importance_df.head(top_n)['Feature'].tolist()

    means = df.groupby('Diabetes_binary')[top_features_to_plot].mean().T
    means.columns = ['No Diabetes', 'Yes Diabetes']
    means.plot(kind='bar', figsize=(10, 6))
    plt.title('Mean Feature Values by Diabetes Status')
    plt.ylabel('Mean Value')
    plt.tight_layout()
    plt.savefig(os.path.join(out_path, 'barplot_feature_means_vs_diabetes.png'))
    plt.close()


    plt.figure(figsize=(10, 6))
    sns.barplot(x='Gain', y='Feature', data=importance_df.head(10))  # Adjust `.head(n)` if needed
    plt.title('Top XGBoost Feature Importances (by Gain)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_path, 'xgb_feature_importance.png'))
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.boxplot(x='Diabetes_binary', y='BMI', data=df)
    plt.ylim(10, 50)  # Focus on typical BMI range
    plt.title('BMI by Diabetes Status')
    plt.xticks([0, 1], ['No', 'Yes'])
    plt.tight_layout()
    plt.savefig(os.path.join(out_path, 'boxplot_bmi_vs_diabetes_trimmed.png'))
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.violinplot(x='Diabetes_binary', y='BMI', data=df, inner='quartile')
    plt.title('BMI by Diabetes Status')
    plt.xticks([0, 1], ['No', 'Yes'])
    plt.tight_layout()
    plt.savefig(os.path.join(out_path, 'violinplot_bmi_vs_diabetes.png'))
    plt.close()


    #features amount to edit
    feature_sets = [{'features':top_features_all[:n]} for n in [2,3,4,5, 6,7,8]]    #  top_features_all[:8]}]
    depth_list = [3, 4, 5, 6]
    metrics_df = train_cart_models(X, y, feature_sets, depth_list, out_path)

    best_row = metrics_df.sort_values(by=['accuracy', 'top_n', 'depth'], ascending=[False, True, True]).iloc[0]
    best_feat = top_features_all[:int(best_row['top_n'])]
    print("Top features used in best model: ", best_feat)
    print("Count:", len(best_feat))
    model_file = f"cart_top{int(best_row['top_n'])}_depth{int(best_row['depth'])}.pkl"
    with open(os.path.join(out_path, model_file), 'rb') as f:
        best_cart = pickle.load(f)

    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(best_cart, feature_names=best_feat, filled=True, proportion=True, max_depth=int(best_row['depth']))
    plt.title('Best CART Decision Tree')
    plt.savefig(os.path.join(out_path, 'best_tree.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Save tree rules as best_tree_rules.txt
    rules = export_text(best_cart, feature_names=best_feat)
    with open(os.path.join(out_path, 'best_tree_rules.txt'), 'w') as f:
        f.write(rules)


    # Evaluate and display confusion matrix and classification report
    X_train, X_test, y_train, y_test = train_test_split(X[best_feat], y, test_size=0.2, stratify=y, random_state=42)
    y_pred = best_cart.predict(X_test)
    ConfusionMatrixDisplay.from_estimator(best_cart, X_test, y_test)
    plt.title("Confusion Matrix - Best CART Model")
    plt.savefig(os.path.join(out_path, 'best_model_confusion_matrix.png'), dpi=300, bbox_inches='tight')
    #plt.show()
    print("Best Model Classification Report:")
    print(classification_report(y_test, y_pred))

    # Calculate and print specificity
    cm = confusion_matrix(y_test, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp)
        print(f"Specificity (True Negative Rate): {specificity:.4f}")
    else:
        print("Specificity cannot be computed: not a binary classification.")

    # Explain predictions of the best model
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X)

    # Summary plot (shows global feature importance and direction)
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_path, "shap_summary_bar.png"), dpi=300, bbox_inches='tight')
    plt.close()
    #
    # # Detailed beeswarm plot
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_path, "shap_summary_beeswarm.png"), dpi=300, bbox_inches='tight')
    plt.close()

    pivot_table = df_results.pivot_table(
        values="accuracy", index="max_depth", columns="n_estimators"
    )

    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot_table, annot=True, fmt=".3f", cmap="viridis", cbar_kws={'label': 'Accuracy'})
    plt.title("XGBoost Accuracy across max_depth and n_estimators")
    plt.ylabel("Max Depth")
    plt.xlabel("Number of Estimators")
    plt.tight_layout()
    plt.savefig(os.path.join(out_path, "xgb_grid_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()
    # Explanation for a single prediction
    # shap.force_plot(explainer.expected_value, shap_values[0,:], X.iloc[0,:])

    # Save best decision rules
    rules = export_text(best_cart, feature_names=best_feat)
    with open(os.path.join(out_path, 'best_tree_rules.txt'), 'w') as f:
        f.write(rules)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Production pipeline run complete. All results saved.")
    print(f"Total runtime: {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    main()
