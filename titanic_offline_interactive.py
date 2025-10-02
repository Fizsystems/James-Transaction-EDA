import pandas as pd
import customtkinter as ctk
from tkinter import messagebox

# Load Titanic dataset
df = pd.read_csv("titanic.csv")

# Set theme
ctk.set_appearance_mode("System")  # Modes: System, Dark, Light
ctk.set_default_color_theme("blue")  # Themes: blue, dark-blue, green

# Create main window
root = ctk.CTk()
root.title("Titanic Offline Interactive Analysis")
root.geometry("700x500")

# Output box
output_box = ctk.CTkTextbox(root, width=650, height=300)
output_box.pack(pady=20)


# Functions
def show_first_5_rows():
    output_box.delete("0.0", "end")
    output_box.insert("0.0", df.head().to_string())


def show_summary_statistics():
    output_box.delete("0.0", "end")
    output_box.insert("0.0", df.describe(include="all").to_string())


def find_oldest_passenger():
    output_box.delete("0.0", "end")
    if "Age" in df.columns:
        oldest = df.loc[df["Age"].idxmax()]
        output_box.insert("0.0", oldest.to_string())
    else:
        output_box.insert("0.0", "Column 'Age' not found.")


def count_passengers_by_gender():
    output_box.delete("0.0", "end")
    if "Sex" in df.columns:
        output_box.insert("0.0", df["Sex"].value_counts().to_string())
    else:
        output_box.insert("0.0", "Column 'Sex' not found.")


def count_survivors():
    output_box.delete("0.0", "end")
    if "Survived" in df.columns:
        output_box.insert("0.0", df["Survived"].value_counts().to_string())
    else:
        output_box.insert("0.0", "Column 'Survived' not found.")


def exit_app():
    root.destroy()


# Buttons frame
button_frame = ctk.CTkFrame(root)
button_frame.pack(pady=10)

# Buttons
ctk.CTkButton(
    button_frame, text="Show First 5 Rows", command=show_first_5_rows, width=200
).grid(row=0, column=0, padx=5, pady=5)
ctk.CTkButton(
    button_frame, text="Summary Statistics", command=show_summary_statistics, width=200
).grid(row=0, column=1, padx=5, pady=5)
ctk.CTkButton(
    button_frame, text="Oldest Passenger", command=find_oldest_passenger, width=200
).grid(row=1, column=0, padx=5, pady=5)
ctk.CTkButton(
    button_frame, text="Count by Gender", command=count_passengers_by_gender, width=200
).grid(row=1, column=1, padx=5, pady=5)
ctk.CTkButton(
    button_frame, text="Count Survivors", command=count_survivors, width=200
).grid(row=2, column=0, padx=5, pady=5)
ctk.CTkButton(button_frame, text="Exit", command=exit_app, width=200).grid(
    row=2, column=1, padx=5, pady=5
)

# Run GUI
root.mainloop()
