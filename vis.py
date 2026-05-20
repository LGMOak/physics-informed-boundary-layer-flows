import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

headers = ['run_name', 'b_layers', 'b_width', 't_layers', 't_width',
           'p_dim', 'final_total_loss', 'final_pde_loss', 'final_bc_loss', 'compute_time_sec']
df = pd.read_csv('data/experiment_log.csv', skiprows=1, names=headers)
df['run_name'] = df['run_name'].astype(str).str.strip()

# 1. ANALYTICAL PLOT: p-Dimension Sweep
plt.figure(figsize=(8, 5))
p_sweep = df[df['run_name'].str.startswith(('p_sweep', 'asym_'))].sort_values('p_dim')

plt.plot(p_sweep['p_dim'], p_sweep['final_total_loss'], 'o-', color='red', label='Latent Dimension Sweep')

plt.yscale('log')
plt.xlabel('Latent Dimension (p)')
plt.ylabel('MSE Loss')
plt.title('Effect of Latent Dimension on Convergence')
plt.grid(True, which="both", ls="--", alpha=0.3)
plt.legend()
plt.savefig('figures/analysis_p_dim.png')

# 2. ANALYTICAL PLOT: Cost vs. Accuracy
plt.figure(figsize=(8, 5))
asym_df = df[df['run_name'].str.startswith(('sym_', 'asym_'))]
for i, row in asym_df.iterrows():
    plt.scatter(row['compute_time_sec'], row['final_total_loss'], s=100, edgecolors='black',
                label=row['run_name'])

# plt.yscale('log')
plt.xlabel('Training Time (seconds)')
plt.ylabel('MSE Loss')
plt.title('Computational Cost vs. Predictive Accuracy')
plt.grid(True, which="both", ls="--", alpha=0.3)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
plt.tight_layout()
plt.savefig('figures/analysis_efficiency.png')