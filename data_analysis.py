# Import necessary libraries for data manipulation and visualization
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns

# Task 1: Load and Explore the Dataset
try:
    # Load dataset (example: Iris dataset CSV from URL or local file)
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
    col_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
    df = pd.read_csv(url, header=None, names=col_names)

    # Display first few rows
    print("First 5 rows of the dataset:")
    print(df.head())

    # Explore dataset structure: data types and missing values
    print("\nData types and non-null count:")
    print(df.info())

    print("\nCount of missing values in each column:")
    print(df.isnull().sum())

    # Clean dataset: no missing values here, but demonstration of dropping or filling missing values
    # df.dropna(inplace=True)  # or df.fillna(method='ffill', inplace=True)

except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print(f"An error occurred during file loading or cleaning: {e}")

# Task 2: Basic Data Analysis
print("\nBasic statistics of numerical columns:")
print(df.describe())

# Group by species and compute mean petal length per species
grouped = df.groupby('species')['petal_length'].mean()
print("\nMean petal length per species:")
print(grouped)

# Observations: e.g., differences in petal length between species may be noted here

# Task 3: Data Visualization

# Set seaborn style for better aesthetics
sns.set(style='whitegrid')

# 1. Line chart: Example - average petal length by species (not time series but categorical trend)
plt.figure(figsize=(8, 5))
grouped.plot(kind='line', marker='o', linestyle='-')
plt.title('Average Petal Length by Species (Line Chart)')
plt.xlabel('Species')
plt.ylabel('Average Petal Length')
plt.xticks(rotation=45)
plt.grid(True)
plt.show()

# 2. Bar chart: Average sepal width per species
plt.figure(figsize=(8, 5))
df.groupby('species')['sepal_width'].mean().plot(kind='bar', color='skyblue')
plt.title('Average Sepal Width per Species (Bar Chart)')
plt.xlabel('Species')
plt.ylabel('Average Sepal Width')
plt.show()

# 3. Histogram: Distribution of sepal length
plt.figure(figsize=(8, 5))
df['sepal_length'].plot(kind='hist', bins=15, color='lightgreen')
plt.title('Distribution of Sepal Length (Histogram)')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Frequency')
plt.show()

# 4. Scatter plot: Sepal length vs Petal length to show relationship
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x='sepal_length', y='petal_length', hue='species', palette='deep')
plt.title('Sepal Length vs Petal Length (Scatter Plot)')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()

# Findings:
# - There are clear species-based differences in petal and sepal measurements.
# - Petal length varies significantly between species, useful for classification.
# - Scatter plot shows clusters indicating the relationship between sepal and petal lengths for each species.
