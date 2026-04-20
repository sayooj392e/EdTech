import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(
    r"C:\Users\LENOVO\Documents\edtech(Sayooj)\dataset\Digital_Payments_Synthetic_Dataset.csv"
)

# --- Anomaly detection for Customer Transaction Value ---
df['z_score_customer'] = (df['CustomerTxValue (Cr)'] - df['CustomerTxValue (Cr)'].mean()) / df['CustomerTxValue (Cr)'].std()
anomalies_customer = df[df['z_score_customer'].abs() > 3]

# --- Anomaly detection for Total Transaction Value ---
df['z_score_total'] = (df['TotalTxValue (Cr)'] - df['TotalTxValue (Cr)'].mean()) / df['TotalTxValue (Cr)'].std()
anomalies_total = df[df['z_score_total'].abs() > 3]

# Save anomalies to results folder
anomalies_customer.to_csv(
    r"C:\Users\LENOVO\Documents\edtech(Sayooj)\results\anomalies_customer.csv",
    index=False
)
anomalies_total.to_csv(
    r"C:\Users\LENOVO\Documents\edtech(Sayooj)\results\anomalies_total.csv",
    index=False
)

# Print anomalies with context
print("Anomalous Transactions based on CustomerTxValue:")
print(anomalies_customer[['PaymentApps', 'CustomerTxValue (Cr)', 'Period', 'Yr', 'z_score_customer']])

print("\nAnomalous Transactions based on TotalTxValue:")
print(anomalies_total[['PaymentApps', 'TotalTxValue (Cr)', 'Period', 'Yr', 'z_score_total']])

# Plot anomalies for CustomerTxValue
plt.figure(figsize=(10,6))
plt.plot(df['Period'], df['CustomerTxValue (Cr)'], 'o', label='Normal', alpha=0.6)
plt.plot(anomalies_customer['Period'], anomalies_customer['CustomerTxValue (Cr)'], 'ro', label='Anomalies')
plt.title("Customer Transaction Value Anomalies (2025)")
plt.xlabel("Period (Month)")
plt.ylabel("CustomerTxValue (Cr)")
plt.legend()
plt.show()

# Plot anomalies for TotalTxValue
plt.figure(figsize=(10,6))
plt.plot(df['Period'], df['TotalTxValue (Cr)'], 'o', label='Normal', alpha=0.6)
plt.plot(anomalies_total['Period'], anomalies_total['TotalTxValue (Cr)'], 'ro', label='Anomalies')
plt.title("Total Transaction Value Anomalies (2025)")
plt.xlabel("Period (Month)")
plt.ylabel("TotalTxValue (Cr)")
plt.legend()
plt.show()
