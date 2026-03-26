import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

def plot_stress_over_time(results_dict, save_path=None):
    """
    Plot average stress over time for multiple policies.
    """
    plt.figure(figsize=(10, 6))
    
    for policy_name, runs in results_dict.items():
        # Average across runs
        stress_histories = [r['stress_history'] for r in runs['all_runs']]
        mean_stress = np.mean([np.mean(sh, axis=1) for sh in stress_histories], axis=0)
        std_stress = np.std([np.mean(sh, axis=1) for sh in stress_histories], axis=0)
        
        timesteps = range(len(mean_stress))
        plt.plot(timesteps, mean_stress, label=policy_name, linewidth=2)
        plt.fill_between(timesteps, mean_stress - std_stress, mean_stress + std_stress, alpha=0.2)
    
    plt.xlabel('Timestep', fontsize=12)
    plt.ylabel('Average Stress Level', fontsize=12)
    plt.title('Stress Evolution Under Different Policies', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_stress_distribution(results_dict, save_path=None):
    """
    Plot final stress distribution for each policy.
    """
    n_policies = len(results_dict)
    fig, axes = plt.subplots(1, n_policies, figsize=(5*n_policies, 4))
    
    if n_policies == 1:
        axes = [axes]
    
    for ax, (policy_name, runs) in zip(axes, results_dict.items()):
        # Get final stress from all runs
        final_stress = []
        for run in runs['all_runs']:
            final_stress.extend(run['stress_history'][-1])
        
        ax.hist(final_stress, bins=30, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Final Stress Level', fontsize=11)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_title(f'{policy_name}\nMean: {np.mean(final_stress):.3f}', fontsize=12)
        ax.axvline(np.mean(final_stress), color='red', linestyle='--', linewidth=2, label='Mean')
        ax.legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_support_distribution(results, save_path=None):
    """
    Plot how support is distributed across students (from one simulation run).
    """
    students = results['students']
    support_counts = [s.get_num_supports() for s in students]
    
    plt.figure(figsize=(10, 6))
    
    # Histogram
    plt.subplot(1, 2, 1)
    plt.hist(support_counts, bins=range(max(support_counts)+2), alpha=0.7, edgecolor='black')
    plt.xlabel('Number of Support Sessions Received', fontsize=11)
    plt.ylabel('Number of Students', fontsize=11)
    plt.title('Distribution of Support Allocation', fontsize=12, fontweight='bold')
    plt.axvline(np.mean(support_counts), color='red', linestyle='--', linewidth=2, label='Mean')
    plt.legend()
    
    # Lorenz curve (inequality)
    plt.subplot(1, 2, 2)
    sorted_counts = np.sort(support_counts)
    cumsum = np.cumsum(sorted_counts)
    cumsum_pct = cumsum / cumsum[-1] if cumsum[-1] > 0 else cumsum
    students_pct = np.arange(1, len(sorted_counts)+1) / len(sorted_counts)
    
    plt.plot(students_pct, cumsum_pct, linewidth=2, label='Actual')
    plt.plot([0, 1], [0, 1], 'k--', label='Perfect Equality')
    plt.xlabel('Cumulative % of Students', fontsize=11)
    plt.ylabel('Cumulative % of Support', fontsize=11)
    plt.title('Support Inequality (Lorenz Curve)', fontsize=12, fontweight='bold')
    plt.legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_feedback_loop_effect(naive_result, improved_result, save_path=None):
    """
    Visualize the feedback loop problem by comparing naive ML to improved policy.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Stress over time comparison
    ax = axes[0, 0]
    naive_stress = np.mean(naive_result['stress_history'], axis=1)
    improved_stress = np.mean(improved_result['stress_history'], axis=1)
    
    ax.plot(naive_stress, label='Naive ML Policy', linewidth=2, color='red')
    ax.plot(improved_stress, label='Improved Policy', linewidth=2, color='green')
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Average Stress')
    ax.set_title('Feedback Loop: Stress Trajectory', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Support concentration
    ax = axes[0, 1]
    naive_supports = [s.get_num_supports() for s in naive_result['students']]
    improved_supports = [s.get_num_supports() for s in improved_result['students']]
    
    ax.hist(naive_supports, bins=20, alpha=0.5, label='Naive ML', color='red', edgecolor='black')
    ax.hist(improved_supports, bins=20, alpha=0.5, label='Improved', color='green', edgecolor='black')
    ax.set_xlabel('Support Sessions per Student')
    ax.set_ylabel('Count')
    ax.set_title('Support Distribution', fontweight='bold')
    ax.legend()
    
    # 3. Students never supported
    ax = axes[1, 0]
    policies = ['Naive ML', 'Improved']
    never_supported = [
        naive_result['final_metrics']['pct_never_supported'],
        improved_result['final_metrics']['pct_never_supported']
    ]
    colors = ['red', 'green']
    ax.bar(policies, never_supported, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('% Students Never Supported')
    ax.set_title('Coverage Gap', fontweight='bold')
    ax.set_ylim([0, max(never_supported) * 1.2])
    
    # 4. Final stress distribution
    ax = axes[1, 1]
    ax.boxplot([naive_result['stress_history'][-1], improved_result['stress_history'][-1]],
                labels=['Naive ML', 'Improved'])
    ax.set_ylabel('Final Stress Level')
    ax.set_title('Final Stress Distribution', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_policy_comparison_table(comparison_results):
    """
    Create a comparison table of policy performance.
    """
    policies = list(comparison_results.keys())
    metrics = ['mean_final_stress', 'mean_inequality', 'mean_pct_never_supported']
    metric_names = ['Final Stress', 'Support Inequality (Gini)', '% Never Supported']
    
    data = []
    for policy in policies:
        row = [comparison_results[policy][m] for m in metrics]
        data.append(row)
    
    fig, ax = plt.subplots(figsize=(10, len(policies)*0.5 + 1))
    ax.axis('tight')
    ax.axis('off')
    
    table = ax.table(cellText=[[f'{v:.3f}' for v in row] for row in data],
                     rowLabels=policies,
                     colLabels=metric_names,
                     cellLoc='center',
                     loc='center')
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Color code best values
    for i, metric in enumerate(metrics):
        values = [comparison_results[p][metric] for p in policies]
        best_idx = np.argmin(values)
        table[(best_idx + 1, i)].set_facecolor('#90EE90')
    
    plt.title('Policy Performance Comparison', fontsize=14, fontweight='bold', pad=20)
    plt.show()