import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

# Load dataset
df = pd.read_excel("James Transaction Dataset.xlsx")

# Save summary stats
summary = df.describe(include="all")

# Create PDF report
with PdfPages("james_eda_report.pdf") as pdf:
    # Page 1 - Dataset Info
    plt.figure(figsize=(8, 6))
    plt.text(0.1, 0.9, "James Transaction Dataset - EDA Report", fontsize=16, weight="bold")
    plt.text(0.1, 0.8, f"Rows: {df.shape[0]} | Columns: {df.shape[1]}", fontsize=12)
    plt.text(0.1, 0.7, "Columns:\n" + "\n".join(df.columns), fontsize=10)
    plt.axis("off")
    pdf.savefig()
    plt.close()

    # Page 2 - Price Distribution
    plt.figure(figsize=(8, 6))
    sns.histplot(df["Price"], bins=30, kde=True)
    plt.title("Distribution of Price")
    pdf.savefig()
    plt.close()

    # Page 3 - Discount Distribution
    plt.figure(figsize=(8, 6))
    sns.histplot(df["Discount"], bins=20, kde=True, color="orange")
    plt.title("Distribution of Discount")
    pdf.savefig()
    plt.close()

    # Page 4 - Total Amount Distribution
    plt.figure(figsize=(8, 6))
    sns.histplot(df["Total Amount"], bins=30, kde=True, color="green")
    plt.title("Distribution of Total Amount")
    pdf.savefig()
    plt.close()

    # Page 5 - Top Products by Sales
    plt.figure(figsize=(8, 6))
    df.groupby("Product")["Total Amount"].sum().nlargest(10).plot(kind="bar")
    plt.title("Top 10 Products by Sales")
    plt.ylabel("Total Sales")
    pdf.savefig()
    plt.close()

    # Page 6 - Top Customers by Spend
    plt.figure(figsize=(8, 6))
    df.groupby("Customer Name")["Total Amount"].sum().nlargest(10).plot(kind="bar")
    plt.title("Top 10 Customers by Spend")
    plt.ylabel("Total Spend")
    pdf.savefig()
    plt.close()

    # Page 7 - Discount vs Total Amount
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x="Discount", y="Total Amount", data=df, alpha=0.6)
    plt.title("Discount vs Total Amount")
    pdf.savefig()
    plt.close()

print("EDA report saved as james_eda_report.pdf")
