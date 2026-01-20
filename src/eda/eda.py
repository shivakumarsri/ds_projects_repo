import matplotlib.pyplot as plt
import seaborn as sns

def run_eda(df):
    plt.figure()
    sns.boxplot(
        x="readmitted_30_days",
        y="hospital_stay_days",
        data=df
    )
    plt.title("Hospital Stay vs Readmission")
    plt.savefig("reports/hospital_stay_vs_readmission.png")

    insight = df.groupby("readmitted_30_days")["hospital_stay_days"].mean()

    with open("reports/eda_insights.txt", "w") as f:
        f.write("Longer hospital stays increase readmission risk\n")
        f.write(str(insight))
