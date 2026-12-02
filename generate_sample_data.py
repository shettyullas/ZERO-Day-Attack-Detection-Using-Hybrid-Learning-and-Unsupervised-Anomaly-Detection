"""
Sample Data Generator
Generates a realistic network traffic dataset with injected anomalies
for testing the Zero-Day Attack Detection System.
"""
import pandas as pd
import numpy as np
import json
import os

np.random.seed(42)
n_normal = 900
n_anomalies = 100

# Normal traffic
normal = pd.DataFrame({
    'src_port': np.random.randint(1024, 65535, n_normal),
    'dst_port': np.random.choice([80, 443, 8080, 22, 53], n_normal),
    'packet_size': np.random.normal(500, 100, n_normal).clip(64, 1500).astype(int),
    'duration': np.random.exponential(2, n_normal).round(2),
    'bytes_sent': np.random.normal(5000, 1500, n_normal).clip(100).astype(int),
    'bytes_received': np.random.normal(15000, 5000, n_normal).clip(100).astype(int),
    'packets_sent': np.random.poisson(10, n_normal),
    'packets_received': np.random.poisson(25, n_normal),
    'protocol': np.random.choice(['TCP', 'UDP', 'HTTP', 'HTTPS', 'DNS'], n_normal, p=[0.3, 0.15, 0.25, 0.25, 0.05]),
    'flag': np.random.choice(['SYN', 'ACK', 'FIN', 'PSH'], n_normal),
    'error_rate': np.random.uniform(0, 0.05, n_normal).round(4),
    'connection_count': np.random.poisson(3, n_normal),
})

# Anomalous traffic (potential attacks)
anomalies = pd.DataFrame({
    'src_port': np.random.randint(1, 1024, n_anomalies),
    'dst_port': np.random.choice([4444, 31337, 6667, 1337, 9999], n_anomalies),
    'packet_size': np.random.choice([64, 1500], n_anomalies),  # Unusual sizes
    'duration': np.random.uniform(0, 0.1, n_anomalies).round(2),  # Very short
    'bytes_sent': np.random.normal(50000, 20000, n_anomalies).clip(100).astype(int),  # High volume
    'bytes_received': np.random.normal(500, 200, n_anomalies).clip(100).astype(int),  # Low response
    'packets_sent': np.random.poisson(100, n_anomalies),  # High packet count
    'packets_received': np.random.poisson(2, n_anomalies),  # Low response packets
    'protocol': np.random.choice(['TCP', 'UDP', 'ICMP', 'RAW'], n_anomalies),
    'flag': np.random.choice(['SYN', 'RST', 'URG', 'ECE'], n_anomalies),
    'error_rate': np.random.uniform(0.3, 1.0, n_anomalies).round(4),  # High errors
    'connection_count': np.random.poisson(50, n_anomalies),  # Many connections
})

df = pd.concat([normal, anomalies], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

os.makedirs('sample_data', exist_ok=True)
df.to_csv('sample_data/network_traffic.csv', index=False)
df.to_json('sample_data/network_traffic.json', orient='records', indent=2)

print(f"Generated sample_data/network_traffic.csv ({len(df)} rows)")
print(f"Generated sample_data/network_traffic.json ({len(df)} rows)")
print(f"Normal: {n_normal}, Anomalies: {n_anomalies}")
