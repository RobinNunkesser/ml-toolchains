#!/usr/bin/env python3
"""
Generate educational graphics for Iris dataset visualization.
Creates:
1. Feature distribution boxplots (4 features × 3 classes)
2. 2D scatter plot (sepal_length vs petal_length)
3. Feature correlation heatmap
All saved as SVG for slide integration.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load Iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target_names[iris.target]

# Set style for dark slides
plt.style.use('dark_background')
sns.set_theme(style='darkgrid')
sns.set_palette(["#ff6b6b", "#4ecdc4", "#45b7d1"])
plt.rcParams.update({
    'figure.facecolor': '#111111',
    'axes.facecolor': '#111111',
    'savefig.facecolor': '#111111',
    'text.color': 'white',
    'axes.labelcolor': 'white',
    'xtick.color': 'white',
    'ytick.color': 'white',
    'axes.edgecolor': 'white',
    'font.size': 11,
})


def style_axes(ax):
    ax.set_facecolor('#111111')
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.title.set_color('white')
    for spine in ax.spines.values():
        spine.set_color('white')


def save_fig(path):
    plt.savefig(path, format='svg', dpi=150, bbox_inches='tight', facecolor='#111111')

# ============================================================================
# 1. Feature Distribution: Box plots (4 features × 3 species)
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Iris Features by Species', fontsize=16, fontweight='bold', y=0.995)
fig.patch.set_facecolor('#111111')

features = iris.feature_names
for idx, feature in enumerate(features):
    ax = axes[idx // 2, idx % 2]
    
    # Box plot with individual points
    sns.boxplot(data=df, x='species', y=feature, ax=ax, palette='Set2', width=0.6)
    sns.stripplot(data=df, x='species', y=feature, ax=ax, size=5, alpha=0.55, color='white')
    
    ax.set_title(feature, fontweight='bold', fontsize=12)
    ax.set_xlabel('Species', fontweight='bold')
    ax.set_ylabel('Measurement (cm)', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    style_axes(ax)

plt.tight_layout()
save_fig('/Users/nunkesser/repos/work/images/isd/iris_features_boxplot.svg')
print("✓ Saved: iris_features_boxplot.svg")
plt.close()

# ============================================================================
# 2. 2D Scatter: Sepal Length vs Petal Length (most discriminative)
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor('#111111')

colors = {'setosa': '#FF6B6B', 'versicolor': '#4ECDC4', 'virginica': '#45B7D1'}
for species in iris.target_names:
    mask = df['species'] == species
    ax.scatter(df[mask]['sepal length (cm)'], 
               df[mask]['petal length (cm)'],
               label=species, s=100, alpha=0.7, 
               color=colors[species], edgecolors='black', linewidth=0.5)

ax.set_xlabel('Sepal Length (cm)', fontweight='bold', fontsize=12)
ax.set_ylabel('Petal Length (cm)', fontweight='bold', fontsize=12)
ax.set_title('Iris Species: Most Discriminative Feature Pair', 
             fontsize=14, fontweight='bold', pad=20)
ax.legend(title='Species', fontsize=11, title_fontsize=12, loc='best')
ax.grid(alpha=0.3)
style_axes(ax)

plt.tight_layout()
save_fig('/Users/nunkesser/repos/work/images/isd/iris_scatter_sepal_petal.svg')
print("✓ Saved: iris_scatter_sepal_petal.svg")
plt.close()

# ============================================================================
# 3. All 4 Features Pairplot (compact version for slides)
# ============================================================================
# Create a 4x4 grid of all pairwise combinations
g = sns.pairplot(df, hue='species', diag_kind='kde', 
                 plot_kws=dict(s=60, alpha=0.6, edgecolor='black', linewidth=0.5),
                 diag_kws=dict(fill=True, alpha=0.6),
                 palette={'setosa': '#FF6B6B', 'versicolor': '#4ECDC4', 'virginica': '#45B7D1'})

g.fig.suptitle('Iris Dataset: All Feature Relationships', 
               fontsize=14, fontweight='bold', y=0.995)
g.fig.patch.set_facecolor('#111111')
for ax in g.axes.flatten():
    if ax is not None:
        style_axes(ax)

plt.tight_layout()
save_fig('/Users/nunkesser/repos/work/images/isd/iris_pairplot.svg')
print("✓ Saved: iris_pairplot.svg")
plt.close()

# ============================================================================
# 4. Feature Correlation Heatmap
# ============================================================================
fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor('#111111')

corr = df[iris.feature_names].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax,
            xticklabels=[f.replace(' (cm)', '') for f in iris.feature_names],
            yticklabels=[f.replace(' (cm)', '') for f in iris.feature_names])

ax.set_title('Iris Feature Correlations', fontsize=14, fontweight='bold', pad=20)
style_axes(ax)
plt.tight_layout()
save_fig('/Users/nunkesser/repos/work/images/isd/iris_correlation_heatmap.svg')
print("✓ Saved: iris_correlation_heatmap.svg")
plt.close()

# ============================================================================
# 5. Class Distribution & Data Summary
# ============================================================================
fig = plt.figure(figsize=(12, 5))
fig.patch.set_facecolor('#111111')

# Left: Class distribution
ax1 = plt.subplot(1, 2, 1)
species_counts = df['species'].value_counts()
colors_list = [colors[s] for s in species_counts.index]
bars = ax1.bar(species_counts.index, species_counts.values, color=colors_list, 
               edgecolor='black', linewidth=1.5, alpha=0.8)
ax1.set_ylabel('Count', fontweight='bold', fontsize=11)
ax1.set_title('Class Distribution (Total: 150 samples)', fontweight='bold', fontsize=12)
ax1.set_ylim(0, 60)
style_axes(ax1)
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height)}', ha='center', va='bottom', fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

# Right: Data summary table
ax2 = plt.subplot(1, 2, 2)
ax2.axis('off')

summary_text = "Dataset Summary\n" + "="*30 + "\n\n"
summary_text += f"Total Samples: 150\n"
summary_text += f"Features: 4 (numeric)\n"
summary_text += f"Classes: 3\n\n"
summary_text += "Feature Names:\n"
summary_text += "  • Sepal Length (cm)\n"
summary_text += "  • Sepal Width (cm)\n"
summary_text += "  • Petal Length (cm)\n"
summary_text += "  • Petal Width (cm)\n\n"
summary_text += "Class Names:\n"
summary_text += "  • Iris setosa (50)\n"
summary_text += "  • Iris versicolor (50)\n"
summary_text += "  • Iris virginica (50)\n"

ax2.text(0.1, 0.95, summary_text, transform=ax2.transAxes, 
         fontsize=10, verticalalignment='top', family='monospace',
         bbox=dict(boxstyle='round', facecolor='#1f1f1f', edgecolor='#666666', alpha=0.95),
         color='white')
style_axes(ax2)

plt.tight_layout()
save_fig('/Users/nunkesser/repos/work/images/isd/iris_dataset_summary.svg')
print("✓ Saved: iris_dataset_summary.svg")
plt.close()

print("\n✨ All graphics generated successfully!")
print("Files saved to: /Users/nunkesser/repos/work/images/isd/")
