import pandas as pd


def check_nan_values(file_path):
    # Load the dataset
    df = pd.read_csv(file_path)

    # Calculate NaN statistics
    total_nan = df.isna().sum().sum()
    nan_percentage = (total_nan / (df.shape[0] * df.shape[1])) * 100
    nan_by_column = df.isna().sum()
    columns_with_nan = nan_by_column[nan_by_column > 0]

    # Generate report
    report = {
        "Dataset": file_path,
        "Total NaN values": total_nan,
        "Percentage of NaN values": f"{nan_percentage:.2f}%",
        "Columns with NaN": len(columns_with_nan),
        "NaN count by column": nan_by_column.to_dict(),
        "Columns missing data": columns_with_nan.index.tolist()
    }

    return report


# Usage example
if __name__ == "__main__":
    file_path = "diabetes_012_health_indicators_BRFSS2015.csv"
    nan_report = check_nan_values(file_path)

    # Print the report
    print("\nNaN Values Analysis Report")
    print("=" * 40)
    print(f"Dataset: {nan_report['Dataset']}")
    print(f"Total NaN values: {nan_report['Total NaN values']}")
    print(f"Percentage of NaN values: {nan_report['Percentage of NaN values']}")
    print(f"Number of columns with NaN: {nan_report['Columns with NaN']}")

    if nan_report['Columns with NaN'] > 0:
        print("\nColumns containing NaN values:")
        for col, count in nan_report['NaN count by column'].items():
            if count > 0:
                print(f"- {col}: {count} NaN values")
    else:
        print("\nNo NaN values found in any column!")


        def generate_latex_nan_report(nan_report):
            # Escape LaTeX special characters in the dataset name
            dataset_name = nan_report['Dataset'].replace('_', r'\_')

            latex_code = f"""\\begin{{table}}[h]
        \\centering
        \\caption{{NaN Values Analysis Report}}
        \\label{{tab:nan_analysis}}
        \\begin{{tabular}}{{lp{{8cm}}}}
        \\toprule
        \\textbf{{Metric}} & \\textbf{{Value}} \\\\
        \\midrule
        Dataset & {dataset_name} \\\\
        Total NaN values & {nan_report['Total NaN values']:,} \\\\
        Percentage of NaN values & {nan_report['Percentage of NaN values']} \\\\
        Columns with NaN & {nan_report['Columns with NaN']} \\\\
        \\midrule
        """

            if nan_report['Total NaN values'] > 0:
                latex_code += """\\multicolumn{2}{l}{\\textbf{Detailed NaN Counts}} \\\\\n"""
                for col, count in nan_report['NaN count by column'].items():
                    if count > 0:
                        # Escape column names with underscores
                        escaped_col = col.replace('_', r'\_')
                        latex_code += f"{escaped_col} & {count:,} \\\\\n"
            else:
                latex_code += """\\multicolumn{2}{l}{No NaN values found in any column} \\\\\n"""

            latex_code += """\\bottomrule
        \\end{tabular}
        \\end{table}"""

            return latex_code