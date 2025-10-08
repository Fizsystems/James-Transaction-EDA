"""
Exploratory Data Analysis GUI
Author: Olusoji Matthew
Description: GUI to load CSV, explore data, plot charts, and perform basic analyses including sentiment analysis using Naive Bayes.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from reportlab.pdfgen import canvas


class EDAApp:
    def __init__(self, root):
        self.root = root
        self.root.title("📊 Exploratory Data Analysis GUI")
        self.root.geometry("1000x700")
        self.df = None

        self.create_widgets()

    def create_widgets(self):
        # Buttons frame
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Load CSV", command=self.load_csv).grid(
            row=0, column=0, padx=5
        )
        tk.Button(btn_frame, text="Show Data", command=self.show_data).grid(
            row=0, column=1, padx=5
        )
        tk.Button(btn_frame, text="Plot Chart", command=self.plot_chart).grid(
            row=0, column=2, padx=5
        )
        tk.Button(btn_frame, text="Save Chart", command=self.save_chart).grid(
            row=0, column=3, padx=5
        )
        tk.Button(btn_frame, text="Print Chart", command=self.print_chart).grid(
            row=0, column=4, padx=5
        )

        # Analysis dropdown
        self.analysis_options = [
            "Select Analysis",
            "Summary Statistics",
            "Sentiment Analysis (Naive Bayes)",
        ]
        self.analysis_dropdown = ttk.Combobox(btn_frame, values=self.analysis_options)
        self.analysis_dropdown.current(0)
        self.analysis_dropdown.grid(row=1, column=0, padx=5)
        tk.Button(btn_frame, text="Run Analysis", command=self.run_analysis).grid(
            row=1, column=1, padx=5
        )

        # Table frame
        self.table_frame = tk.Frame(self.root)
        self.table_frame.pack(fill="both", expand=True)

        # Chart figure
        self.fig, self.ax = plt.subplots(figsize=(6, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)

    def load_csv(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        try:
            self.df = pd.read_csv(file_path)
            messagebox.showinfo("Success", f"Loaded {file_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV: {e}")

    def show_data(self):
        if self.df is None:
            messagebox.showerror("Error", "No data loaded!")
            return

        for widget in self.table_frame.winfo_children():
            widget.destroy()

        tree = ttk.Treeview(self.table_frame)
        tree["columns"] = list(self.df.columns)
        tree["show"] = "headings"

        for col in self.df.columns:
            tree.heading(col, text=col)

        for _, row in self.df.iterrows():
            tree.insert("", "end", values=list(row))

        tree.pack(fill="both", expand=True)

    def plot_chart(self):
        if self.df is None:
            messagebox.showerror("Error", "No data loaded!")
            return

        self.ax.clear()
        numeric_cols = self.df.select_dtypes(include="number").columns
        if len(numeric_cols) == 0:
            messagebox.showerror("Error", "No numeric columns to plot!")
            return

        self.df[numeric_cols].plot(ax=self.ax)
        self.ax.set_title("Numeric Data Chart")
        self.ax.set_xlabel("Index")
        self.ax.set_ylabel("Values")
        self.canvas.draw()

    def save_chart(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG files", "*.png")]
        )
        if file_path:
            self.fig.savefig(file_path)
            messagebox.showinfo("Saved", f"Chart saved to {file_path}")

    def print_chart(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".pdf", filetypes=[("PDF files", "*.pdf")]
        )
        if file_path:
            c = canvas.Canvas(file_path)
            c.drawString(100, 750, "Chart saved from EDA GUI")
            c.showPage()
            c.save()
            messagebox.showinfo("Printed", f"Chart saved as PDF: {file_path}")

    def run_analysis(self):
        if self.df is None:
            messagebox.showerror("Error", "No data loaded!")
            return

        choice = self.analysis_dropdown.get()
        if choice == "Summary Statistics":
            stats = self.df.describe().to_string()
            messagebox.showinfo("Summary Statistics", stats)
        elif choice == "Sentiment Analysis (Naive Bayes)":
            self.sentiment_analysis()
        else:
            messagebox.showinfo("Info", "Select a valid analysis type")

    def sentiment_analysis(self):
        if "Text" not in self.df.columns or "Label" not in self.df.columns:
            messagebox.showerror(
                "Error",
                "Data must have 'Text' and 'Label' columns for sentiment analysis.",
            )
            return

        X = self.df["Text"]
        y = self.df["Label"]
        vectorizer = CountVectorizer()
        X_vec = vectorizer.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_vec, y, test_size=0.2, random_state=42
        )
        model = MultinomialNB()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        messagebox.showinfo(
            "Sentiment Analysis Result", f"Naive Bayes Accuracy: {acc:.2f}"
        )


if __name__ == "__main__":
    root = tk.Tk()
    app = EDAApp(root)
    root.mainloop()
