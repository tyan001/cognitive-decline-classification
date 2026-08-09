import numpy as np
import pandas as pd
import data_profiling
import os


if __name__ == "__main__":
    # Load the synthetic data
    df = pd.read_csv("../generated_data/synthetic_data.csv", )

    report_file = 'report.html'

    if not os.path.exists(report_file):
        profile = data_profiling.ProfileReport(df, title="Cognitive Data Report", explorative=True)
        profile.to_file(report_file)
    else:
        print(f"Skipping report generation; {report_file} already exists.")