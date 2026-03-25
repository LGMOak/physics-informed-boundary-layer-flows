import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Load data with the header fix
headers = ['run_name', 'b_layers', 'b_width', 't_layers', 't_width',
           'p_dim', 'total_loss', 'pde_loss', 'bc_loss', 'time']
df = pd.read_csv('data/experiment_log.csv', skiprows=1, names=headers)
df['run_name'] = df['run_name'].astype(str).str.strip()

# 1. ANALYTICAL PLOT: p-Dimension Sweep
plt.figure(figsize=(8, 5))
# Filter only the consistent architecture (2x32 Branch, 6x128 Trunk)
p_sweep = df[df['run_name'].str.contains('asym_b2x32_t6x128')].sort_values('p_dim')

plt.plot(p_sweep['p_dim'], p_sweep['total_loss'], 'o-', color='red', label='Asymmetric Sweep')

# Baseline as a reference point
sym_val = df[df['run_name'].str.contains('sym')]['total_loss'].iloc[0]
plt.axhline(y=sym_val, color='blue', linestyle='--', label='Symmetric Baseline (p=40)')

plt.yscale('log')
plt.xlabel('Latent Dimension (p)')
plt.ylabel('MSE Loss')
plt.title('Effect of Latent Dimension on Convergence')
plt.grid(True, which="both", ls="--", alpha=0.3)
plt.legend()
plt.savefig('figures/analysis_p_dim.png')

# 2. ANALYTICAL PLOT: Cost vs. Accuracy
plt.figure(figsize=(8, 5))
for i, row in df.iterrows():
    # Color code by p_dim to see the 'vanishing gradient' cluster
    color = 'red' if row['p_dim'] == 100 else 'blue' if 'sym' in row['run_name'] else 'green'
    plt.scatter(row['time'], row['total_loss'], s=100, edgecolors='black', label=row['run_name'])

plt.yscale('log')
plt.xlabel('Training Time (seconds)')
plt.ylabel('MSE Loss')
plt.title('Computational Cost vs. Predictive Accuracy')
plt.grid(True, which="both", ls="--", alpha=0.3)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
plt.tight_layout()
plt.savefig('figures/analysis_efficiency.png')