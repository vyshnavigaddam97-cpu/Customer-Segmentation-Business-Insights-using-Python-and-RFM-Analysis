import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
file_path = r"C:\Users\user\Desktop\task3\marketing_campaign.csv"
df = pd.read_csv(file_path, sep='\t')
print("✅ Data Loaded Successfully!")
print(df.head())
df = df.dropna()
df['Dt_Customer'] = pd.to_datetime(
    df['Dt_Customer'],
    dayfirst=True,
    errors='coerce'
)
df = df.dropna(subset=['Dt_Customer'])
df['Age'] = 2024 - df['Year_Birth']

df['Total_Spending'] = (
    df['MntWines'] + df['MntFruits'] + df['MntMeatProducts'] +
    df['MntFishProducts'] + df['MntSweetProducts'] + df['MntGoldProds']
)
print("Cleaned Data Shape:", df.shape)
total_customers = df.shape[0]
avg_income = df['Income'].mean()
total_spending = df['Total_Spending'].sum()

print("\n===== KPIs =====")
print("Total Customers:", total_customers)
print("Average Income:", round(avg_income, 2))
print("Total Spending:", round(total_spending, 2))
spending_cols = [
    'MntWines','MntFruits','MntMeatProducts',
    'MntFishProducts','MntSweetProducts','MntGoldProds'
]
plt.figure()
df[spending_cols].sum().plot(kind='bar', title="Product Spending")
plt.xlabel("Product Category")
plt.ylabel("Total Spending")
plt.show()
rfm = df[['Recency','NumWebPurchases','Total_Spending']].copy()
rfm.columns = ['Recency','Frequency','Monetary']
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(rfm_scaled)
df['Cluster'] = clusters
rfm['Cluster'] = clusters
print("\n===== CLUSTER SUMMARY =====")
print(rfm.groupby('Cluster').mean())
plt.figure()
plt.scatter(rfm['Recency'], rfm['Monetary'], c=rfm['Cluster'])
plt.xlabel("Recency")
plt.ylabel("Monetary")
plt.title("Customer Segmentation")
plt.show()
plt.figure()
df['Age'].hist(bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()
plt.figure()
df['Marital_Status'].value_counts().plot(kind='bar')
plt.title("Marital Status Distribution")
plt.xlabel("Marital Status")
plt.ylabel("Count")
plt.show()
plt.figure()
plt.scatter(df['Income'], df['Total_Spending'])
plt.xlabel("Income")
plt.ylabel("Total Spending")
plt.title("Income vs Spending")
plt.show()
output_path = r"C:\Users\user\Desktop\task3\cleaned_marketing_data.csv"
df.to_csv(output_path, index=False)
print("\n✅ File exported successfully!")
print("Saved at:", output_path)