import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Unemployment in India.csv")

# Display basic information
print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Clean column names
df.columns = df.columns.str.strip()

# Remove missing values
df = df.dropna()

# Convert date column
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

print("\nCleaned Dataset Shape:", df.shape)

# Summary statistics
print("\nSummary Statistics:")
print(df.describe())

# -----------------------------
# Average Unemployment by State
# -----------------------------
state_unemployment = df.groupby('Region')['Estimated Unemployment Rate (%)'].mean()

plt.figure(figsize=(12,6))
state_unemployment.sort_values().plot(kind='bar')
plt.title('Average Unemployment Rate by State')
plt.ylabel('Unemployment Rate (%)')
plt.tight_layout()
plt.show()

# -----------------------------
# Monthly Trend Analysis
# -----------------------------
monthly = df.groupby('Date')['Estimated Unemployment Rate (%)'].mean()

plt.figure(figsize=(12,6))
plt.plot(monthly.index, monthly.values, marker='o')
plt.title('Monthly Unemployment Trend in India')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.grid(True)
plt.show()

# -----------------------------
# Covid-19 Impact Analysis
# -----------------------------
covid_period = df[df['Date'] >= '2020-03-01']
pre_covid = df[df['Date'] < '2020-03-01']

print("\nAverage Unemployment Before Covid:",
      pre_covid['Estimated Unemployment Rate (%)'].mean())

print("Average Unemployment During Covid:",
      covid_period['Estimated Unemployment Rate (%)'].mean())

covid_compare = pd.DataFrame({
    'Period': ['Before Covid', 'During Covid'],
    'Unemployment Rate': [
        pre_covid['Estimated Unemployment Rate (%)'].mean(),
        covid_period['Estimated Unemployment Rate (%)'].mean()
    ]
})

plt.figure(figsize=(6,4))
sns.barplot(data=covid_compare,
            x='Period',
            y='Unemployment Rate')
plt.title('Impact of Covid-19 on Unemployment')
plt.show()

# -----------------------------
# Labour Participation Analysis
# -----------------------------
plt.figure(figsize=(10,6))
sns.scatterplot(
    data=df,
    x='Estimated Labour Participation Rate (%)',
    y='Estimated Unemployment Rate (%)',
    hue='Region',
    legend=False
)
plt.title('Labour Participation vs Unemployment')
plt.show()

# -----------------------------
# Heatmap Correlation
# -----------------------------
plt.figure(figsize=(8,5))

numeric_cols = [
    'Estimated Unemployment Rate (%)',
    'Estimated Employed',
    'Estimated Labour Participation Rate (%)'
]

sns.heatmap(
    df[numeric_cols].corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title('Correlation Heatmap')
plt.show()

print("\nAnalysis Completed Successfully.")