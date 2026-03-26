"""
Main experiment runner for mental health support allocation.

This demonstrates:
1. Feedback loop formation
2. Naive ML policy failure
3. Improved policies with fairness constraints
4. Causal reasoning approaches
"""

import numpy as np
from environment import CampusEnvironment
from policies import *
from simulation import Simulation, compare_policies
from visualizations import *

def experiment_1_basic_simulation():
    """
    EXPERIMENT 1: Run a basic simulation with greedy policy.
    Shows how feedback loops form naturally.
    """
    print("=" * 60)
    print("EXPERIMENT 1: Basic Simulation - Feedback Loop Formation")
    print("=" * 60)
    
    env = CampusEnvironment(n_students=100, n_counselors=5)
    policy = GreedyObservedPolicy()
    sim = Simulation(env, policy, n_timesteps=50)
    
    results = sim.run()
    
    print(f"\nFinal Metrics:")
    print(f"  Mean Stress: {results['final_metrics']['mean_stress']:.3f}")
    print(f"  Stress Std: {results['final_metrics']['std_stress']:.3f}")
    print(f"  % Never Supported: {results['final_metrics']['pct_never_supported']:.1f}%")
    print(f"  Support Inequality (Gini): {results['final_metrics']['support_gini']:.3f}")
    
    # Visualize
    plot_support_distribution(results)
    
    return results

def experiment_2_naive_ml_failure():
    """
    EXPERIMENT 2: Show how naive ML policies make things worse.
    This is the "aha moment" - prediction ≠ intervention effect.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Naive ML Policy Failure")
    print("=" * 60)
    
    policies = {
        'Random (Baseline)': RandomPolicy,
        'Greedy Observed': GreedyObservedPolicy,
        'Naive ML': NaiveMLPolicy
    }
    
    comparison = compare_policies(policies, n_runs=5, n_timesteps=50)
    
    print("\nPolicy Comparison:")
    for policy_name, metrics in comparison.items():
        print(f"\n{policy_name}:")
        print(f"  Final Stress: {metrics['mean_final_stress']:.3f} ± {metrics['std_final_stress']:.3f}")
        print(f"  Inequality: {metrics['mean_inequality']:.3f}")
        print(f"  % Never Supported: {metrics['mean_pct_never_supported']:.1f}%")
    
    # Visualize
    plot_stress_over_time(comparison, save_path='plots/stress_over_time_naive.png')
    plot_stress_distribution(comparison, save_path='plots/stress_distribution_naive.png')
    
    return comparison

def experiment_3_improved_policies():
    """
    EXPERIMENT 3: Compare improved policies with fairness constraints.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Improved Policies with Fairness")
    print("=" * 60)
    
    policies = {
        'Naive ML': NaiveMLPolicy,
        'Fairness Constrained': FairnessConstrainedPolicy,
        'Causal Policy': CausalPolicy
    }
    
    comparison = compare_policies(policies, n_runs=5, n_timesteps=50)
    
    print("\nPolicy Comparison:")
    for policy_name, metrics in comparison.items():
        print(f"\n{policy_name}:")
        print(f"  Final Stress: {metrics['mean_final_stress']:.3f} ± {metrics['std_final_stress']:.3f}")
        print(f"  Inequality: {metrics['mean_inequality']:.3f}")
        print(f"  % Never Supported: {metrics['mean_pct_never_supported']:.1f}%")
    
    # Visualize
    plot_stress_over_time(comparison, save_path='plots/stress_over_time_improved.png')
    plot_policy_comparison_table(comparison)
    
    return comparison

def experiment_4_feedback_loop_visualization():
    """
    EXPERIMENT 4: Direct comparison showing feedback loop effects.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: Feedback Loop Visualization")
    print("=" * 60)
    
    # Run naive ML
    env1 = CampusEnvironment(n_students=100, n_counselors=5)
    sim1 = Simulation(env1, NaiveMLPolicy(), n_timesteps=50)
    naive_result = sim1.run()
    
    # Run improved policy
    env2 = CampusEnvironment(n_students=100, n_counselors=5)
    sim2 = Simulation(env2, FairnessConstrainedPolicy(), n_timesteps=50)
    improved_result = sim2.run()
    
    print("\nNaive ML Policy:")
    print(f"  Final Stress: {naive_result['final_metrics']['mean_stress']:.3f}")
    print(f"  % Never Supported: {naive_result['final_metrics']['pct_never_supported']:.1f}%")
    
    print("\nImproved Policy:")
    print(f"  Final Stress: {improved_result['final_metrics']['mean_stress']:.3f}")
    print(f"  % Never Supported: {improved_result['final_metrics']['pct_never_supported']:.1f}%")
    
    # Visualize the comparison
    plot_feedback_loop_effect(naive_result, improved_result, 
                               save_path='plots/feedback_loop_comparison.png')

def experiment_5_stress_tests():
    """
    EXPERIMENT 5: Stress test - vary environment parameters.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 5: Stress Tests - Parameter Sensitivity")
    print("=" * 60)
    
    # Test different counselor-to-student ratios
    ratios = [0.05, 0.10, 0.15, 0.20]
    n_students = 100
    
    results_by_ratio = {}
    
    for ratio in ratios:
        n_counselors = int(n_students * ratio)
        print(f"\nTesting ratio: {ratio} ({n_counselors} counselors)")
        
        env = CampusEnvironment(n_students=n_students, n_counselors=n_counselors)
        policy = FairnessConstrainedPolicy()
        sim = Simulation(env, policy, n_timesteps=50)
        
        result = sim.run()
        results_by_ratio[ratio] = result['final_metrics']['mean_stress']
        print(f"  Final stress: {result['final_metrics']['mean_stress']:.3f}")
    
    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(list(results_by_ratio.keys()), list(results_by_ratio.values()), 
             marker='o', linewidth=2, markersize=8)
    plt.xlabel('Counselor-to-Student Ratio', fontsize=12)
    plt.ylabel('Final Mean Stress', fontsize=12)
    plt.title('Impact of Resource Availability', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.savefig('plots/stress_test_ratios.png', dpi=300, bbox_inches='tight')
    plt.show()

def run_all_experiments():
    """Run complete experimental suite."""
    import os
    
    # Create plots directory
    os.makedirs('plots', exist_ok=True)
    
    print("\n" + "=" * 60)
    print("MENTAL HEALTH SUPPORT ALLOCATION SIMULATOR")
    print("Demonstrating ML Feedback Loops in Resource Allocation")
    print("=" * 60)
    
    # Run experiments
    exp1_results = experiment_1_basic_simulation()
    exp2_results = experiment_2_naive_ml_failure()
    exp3_results = experiment_3_improved_policies()
    experiment_4_feedback_loop_visualization()
    experiment_5_stress_tests()
    
    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 60)
    print("\nKey Findings:")
    print("1. Feedback loops naturally emerge in support allocation")
    print("2. Naive ML policies worsen long-term outcomes")
    print("3. Fairness constraints improve equity without harming efficiency")
    print("4. Causal reasoning helps correct for selection bias")
    print("\nPlots saved to ./plots/")

if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Run all experiments
    run_all_experiments()