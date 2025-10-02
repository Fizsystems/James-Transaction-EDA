import os
import pandas as pd
from pandasai import SmartDataframe
from pandasai.llm.openai import OpenAI

# Load API key
api_key = os.getenv("OPENAI_API_KEY")

# Load Titanic dataset
df = pd.read_csv("titanic.csv")

print("Dataset loaded with", df.shape[0], "rows and", df.shape[1], "columns")

# Wrap with PandasAI
sdf = SmartDataframe(df, config={"llm": OpenAI(api_token=api_key)})

# Ask questions in natural language
print("\n🔹 Question 1: How many passengers survived?")
print(sdf.chat("How many passengers survived?"))

print("\n🔹 Question 2: What was the average age of survivors?")
print(sdf.chat("What was the average age of survivors?"))

print("\n🔹 Question 3: Show survival rate by passenger class.")
print(sdf.chat("Show me survival rate by Pclass."))

print("\n🔹 Question 4: Give me a bar chart of survival by gender.")
print(sdf.chat("Plot a bar chart of survival count by Sex."))

print("\n🔹 Question 5: Who was the oldest passenger?")
print(sdf.chat("Who was the oldest passenger on board?"))
