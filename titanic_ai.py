import pandas as pd

# Load dataset
try:
    df = pd.read_csv("titanic.csv")
except FileNotFoundError:
    print("Error: titanic.csv not found in current directory!")
    exit()

# Normalize column names: lowercase, remove spaces
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]


# Main interactive loop
def main():
    while True:
        print("\nTitanic Offline Interactive Analysis")
        print("1. Show first 5 rows")
        print("2. Show summary statistics")
        print("3. Find oldest passenger")
        print("4. Count passengers by gender")
        print("5. Count survivors")
        print("6. Exit")

        choice = input("Enter your choice (1-6): ").strip()

        if choice == "1":
            print(df.head())
        elif choice == "2":
            print(df.describe(include="all"))
        elif choice == "3":
            if "age" in df.columns:
                oldest = df["age"].max()
                print(f"Oldest passenger age: {oldest}")
            else:
                print("Column 'Age' not found.")
        elif choice == "4":
            if "sex" in df.columns:
                print(df["sex"].value_counts())
            else:
                print("Column 'Sex' not found.")
        elif choice == "5":
            if "survived" in df.columns:
                print(df["survived"].value_counts())
            else:
                print("Column 'Survived' not found.")
        elif choice == "6":
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please select 1-6.")


if __name__ == "__main__":
    main()
