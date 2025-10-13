import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import joblib
import os

# Load model and scaler
MODEL_PATH = "models/xgb_model.joblib"
SCALER_PATH = "models/scaler.joblib"

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    messagebox.showerror("Error", "Model or scaler not found. Please train the model first.")
    exit()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# ---------------------- GUI ----------------------
root = tk.Tk()
root.title("Credit Card Fraud Detection System")
root.geometry("800x600")
root.config(bg="#f4f4f4")

# Frame for inputs
input_frame = ttk.LabelFrame(root, text="Manual Input (Single Transaction)")
input_frame.pack(padx=10, pady=10, fill="x")

entries = {}
for i in range(5):  # Using first 5 features for simplicity
    label = ttk.Label(input_frame, text=f"Feature {i+1}:")
    label.grid(row=0, column=i, padx=5, pady=5)
    entry = ttk.Entry(input_frame, width=10)
    entry.grid(row=1, column=i, padx=5, pady=5)
    entries[f"V{i+1}"] = entry

# Output label
result_label = ttk.Label(root, text="", font=("Arial", 14, "bold"), foreground="blue", background="#f4f4f4")
result_label.pack(pady=10)

# ------------------ Functions ------------------
def predict_manual():
    try:
        values = [float(e.get()) for e in entries.values()]
        data = pd.DataFrame([values])
        scaled = scaler.transform(data)
        pred = model.predict(scaled)[0]
        result = "🚨 Fraud" if pred == 1 else "✅ Legit"
        result_label.config(text=f"Result: {result}", foreground="red" if pred == 1 else "green")
    except ValueError:
        messagebox.showerror("Error", "Please enter valid numeric values.")

def upload_csv():
    file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    if not file_path:
        return
    try:
        df = pd.read_csv(file_path)
        scaled = scaler.transform(df)
        preds = model.predict(scaled)
        df["Prediction"] = ["Fraud" if p == 1 else "Legit" for p in preds]
        show_table(df)
    except Exception as e:
        messagebox.showerror("Error", str(e))

def show_table(df):
    global table_data
    for widget in table_frame.winfo_children():
        widget.destroy()
    table = ttk.Treeview(table_frame, columns=list(df.columns), show="headings", height=15)
    for col in df.columns:
        table.heading(col, text=col)
        table.column(col, width=100)
    for _, row in df.iterrows():
        table.insert("", "end", values=list(row))
    table.pack(fill="both", expand=True)
    table_data = df

def save_report():
    if 'table_data' not in globals():
        messagebox.showwarning("Warning", "No data to save yet.")
        return
    file_path = filedialog.asksaveasfilename(defaultextension=".csv",
                                             filetypes=[("CSV Files", "*.csv")])
    if file_path:
        table_data.to_csv(file_path, index=False)
        messagebox.showinfo("Success", f"Report saved to:\n{file_path}")

# ------------------ Buttons ------------------
btn_frame = ttk.Frame(root)
btn_frame.pack(pady=10)

ttk.Button(btn_frame, text="Predict Manual Entry", command=predict_manual).grid(row=0, column=0, padx=5)
ttk.Button(btn_frame, text="Upload CSV for Bulk Prediction", command=upload_csv).grid(row=0, column=1, padx=5)
ttk.Button(btn_frame, text="Save Report", command=save_report).grid(row=0, column=2, padx=5)

# Table frame
table_frame = ttk.Frame(root)
table_frame.pack(padx=10, pady=10, fill="both", expand=True)

root.mainloop()
