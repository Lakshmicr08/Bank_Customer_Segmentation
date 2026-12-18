# Bank Customer Segmentation using Autoencoder

import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

print("Libraries imported successfully!")
# Load Dataset

# Load Dataset

file_path = "dataset/CC GENERAL.csv"

df = pd.read_csv(file_path)

print("\nDataset loaded successfully!")
print("Dataset Shape:", df.shape)

print("\nFirst 5 Customer Records:")
print(df.head())
# Data Inspection

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())
# Handle Missing Values

df['CREDIT_LIMIT'] = df['CREDIT_LIMIT'].fillna(
    df['CREDIT_LIMIT'].median()
)

df['MINIMUM_PAYMENTS'] = df['MINIMUM_PAYMENTS'].fillna(
    df['MINIMUM_PAYMENTS'].median()
)

print("\nMissing Values After Treatment:")
print(df.isnull().sum())

print("\nMissing values handled successfully!")
# Data Cleaning

df = df.drop_duplicates()

df = df.drop(columns=['CUST_ID'])

df['MINIMUM_PAYMENTS'] = df['MINIMUM_PAYMENTS'].fillna(
    df['MINIMUM_PAYMENTS'].median()
)

df['CREDIT_LIMIT'] = df['CREDIT_LIMIT'].fillna(
    df['CREDIT_LIMIT'].median()
)

print("\nData cleaning completed successfully!")
print("New Dataset Shape:", df.shape)
print("Remaining Missing Values:", df.isnull().sum().sum())
# Feature Normalization

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_scaled = scaler.fit_transform(df)

print("\nFeature Normalization Completed!")
print("Original Data Shape:", df.shape)
print("Normalized Data Shape:", X_scaled.shape)

print("\nFirst 5 Normalized Records:")
print(X_scaled[:5])
# Build Autoencoder Model

class Autoencoder(nn.Module):

    def __init__(self, input_dim):
        super(Autoencoder, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 12),
            nn.ReLU(),
            nn.Linear(12, 8),
            nn.ReLU(),
            nn.Linear(8, 5)
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(5, 8),
            nn.ReLU(),
            nn.Linear(8, 12),
            nn.ReLU(),
            nn.Linear(12, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# Initialize Model

input_dim = X_scaled.shape[1]

model = Autoencoder(input_dim)

print("\nAutoencoder Model Created Successfully!")
print(model)
# Train Autoencoder

X_tensor = torch.FloatTensor(X_scaled)

criterion = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 100
loss_values = []

for epoch in range(epochs):

    output = model(X_tensor)

    loss = criterion(output, X_tensor)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    loss_values.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}")

print("\nAutoencoder Training Completed!")
# Extract Compressed Features

with torch.no_grad():

    encoded_features = model.encoder(X_tensor)

    encoded_features = encoded_features.numpy()

print("\nFeature Extraction Completed Successfully!")

print("Original Features Shape:", X_scaled.shape)

print("Extracted Features Shape:", encoded_features.shape)

print("\nFirst 5 Extracted Customer Features:")

print(encoded_features[:5])
# Customer Segmentation using K-Means

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(encoded_features)

df['Customer_Segment'] = clusters

print("\nCustomer Segmentation Completed!")

print("\nNumber of Customers in Each Segment:")
print(df['Customer_Segment'].value_counts().sort_index())
# Evaluate Clustering Quality

sil_score = silhouette_score(encoded_features, clusters)

db_score = davies_bouldin_score(encoded_features, clusters)

print("\nClustering Evaluation Results:")

print("Silhouette Score:", round(sil_score, 4))

print("Davies-Bouldin Score:", round(db_score, 4))
# Autoencoder Training Loss Graph

os.makedirs("outputs", exist_ok=True)

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=list(range(1, epochs + 1)),
    y=loss_values,
    mode='lines',
    name='Training Loss'
))

fig.update_layout(
    title='Autoencoder Training Loss',
    xaxis_title='Epochs',
    yaxis_title='Reconstruction Loss',
    template='plotly_white'
)

fig.write_html("outputs/training_loss.html")

fig.show()

print("\nTraining Loss Graph Saved Successfully!")
# Customer Segmentation Visualization

fig = px.scatter(
    x=encoded_features[:, 0],
    y=encoded_features[:, 1],
    color=clusters.astype(str),
    title="Bank Customer Segmentation",
    labels={
        "x": "Extracted Feature 1",
        "y": "Extracted Feature 2",
        "color": "Customer Segment"
    },
    template="plotly_white"
)

fig.write_html("outputs/customer_segmentation.html")

fig.show()

print("\nCustomer Segmentation Graph Saved Successfully!")
# Customer Segment Distribution

segment_counts = df['Customer_Segment'].value_counts().sort_index()

fig = px.bar(
    x=segment_counts.index.astype(str),
    y=segment_counts.values,
    text=segment_counts.values,
    title="Customer Distribution Across Segments",
    labels={
        "x": "Customer Segment",
        "y": "Number of Customers"
    },
    template="plotly_white"
)

fig.update_traces(textposition="outside")

fig.write_html("outputs/segment_distribution.html")

fig.show()

print("\nSegment Distribution Graph Saved Successfully!")
# Customer Purchasing Behaviour Analysis

purchase_data = df.groupby('Customer_Segment')['PURCHASES'].mean().reset_index()

fig = px.bar(
    purchase_data,
    x='Customer_Segment',
    y='PURCHASES',
    color='Customer_Segment',
    text_auto='.2f',
    title='Average Purchases by Customer Segment',
    labels={
        'Customer_Segment': 'Customer Segment',
        'PURCHASES': 'Average Purchase Amount'
    },
    template='plotly_white'
)

fig.write_html("outputs/purchase_analysis.html")

fig.show()

print("\nPurchase Behaviour Graph Saved Successfully!")
# Customer Balance Analysis

balance_data = df.groupby('Customer_Segment')['BALANCE'].mean().reset_index()

fig = px.bar(
    balance_data,
    x='Customer_Segment',
    y='BALANCE',
    color='Customer_Segment',
    text_auto='.2f',
    title='Average Balance by Customer Segment',
    labels={
        'Customer_Segment': 'Customer Segment',
        'BALANCE': 'Average Customer Balance'
    },
    template='plotly_white'
)

fig.write_html("outputs/balance_analysis.html")

fig.show()

print("\nBalance Analysis Graph Saved Successfully!")
# Save Trained Autoencoder Model

os.makedirs("models", exist_ok=True)

torch.save(model.state_dict(), "models/autoencoder.pth")

print("\nAutoencoder Model Saved Successfully!")
# Save Customer Segmentation Results

df.to_csv("outputs/customer_segments.csv", index=False)

print("\nCustomer Segmentation Results Saved Successfully!")
# Customer Segment Analysis

segment_analysis = df.groupby('Customer_Segment')[
    ['BALANCE', 'PURCHASES', 'CASH_ADVANCE',
     'CREDIT_LIMIT', 'PAYMENTS']
].mean().round(2)

print("\nCustomer Segment Analysis:")
print(segment_analysis)

segment_analysis.to_csv("outputs/segment_analysis.csv")

print("\nSegment Analysis Saved Successfully!")
# Save Scaler and K-Means Model

import pickle

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("models/kmeans.pkl", "wb") as f:
    pickle.dump(kmeans, f)

print("\nScaler and K-Means Model Saved Successfully!")
# Final Model Evaluation Report

final_loss = loss_values[-1]

with open("outputs/model_evaluation.txt", "w") as file:

    file.write("BANK CUSTOMER SEGMENTATION REPORT\n")
    file.write("---------------------------------\n")

    file.write(f"Total Customers: {len(df)}\n")
    file.write(f"Number of Features: {X_scaled.shape[1]}\n")
    file.write(f"Autoencoder Epochs: {epochs}\n")
    file.write(f"Final Reconstruction Loss: {final_loss:.6f}\n")
    file.write(f"Number of Clusters: {len(np.unique(clusters))}\n")
    file.write(f"Silhouette Score: {sil_score:.4f}\n")
    file.write(f"Davies-Bouldin Score: {db_score:.4f}\n")

print("\nFinal Model Evaluation Report Saved Successfully!")