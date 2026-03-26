import numpy as np
from environment import CampusEnvironment
from policies import *

class Simulation:
    """
    Runs the mental health support allocation simulation.
    """
    def __init__(self, env, policy, n_timesteps=50):
        self.env = env
        self.policy = policy
        self.n_timesteps = n_timesteps
        
        # History
        self.stress_history = []
        self.metrics_history = []
        
    def run(self):
        """Run simulation for n_timesteps."""
        for t in range(self.n_timesteps):
            # Record current state
            self.stress_history.append(self.env.get_true_stress().copy())
            
            # Policy selects students
            selected = self.policy.select_students(self.env, t)
            
            # Apply support
            self.env.apply_policy(selected)
            
            # Record metrics
            metrics = self.env.get_metrics()
            metrics['timestep'] = t
            self.metrics_history.append(metrics)
        
        return self.get_results()
    
    def get_results(self):
        """Package simulation results."""
        return {
            'stress_history': np.array(self.stress_history),
            'metrics_history': self.metrics_history,
            'final_metrics': self.metrics_history[-1] if self.metrics_history else {},
            'students': self.env.students
        }

def compare_policies(policies_dict, n_runs=5, n_students=100, n_counselors=5, n_timesteps=50):
    """
    Compare multiple policies over several runs.
    
    Parameters:
    - policies_dict: dict mapping policy names to policy objects
    - n_runs: number of simulation runs per policy
    - n_students, n_counselors, n_timesteps: environment parameters
    
    Returns:
    - comparison_results: dict with aggregated results
    """
    results = {name: [] for name in policies_dict.keys()}
    
    for policy_name, policy_class in policies_dict.items():
        print(f"Running {policy_name}...")
        
        for run in range(n_runs):
            # Create fresh environment
            env = CampusEnvironment(
                n_students=n_students,
                n_counselors=n_counselors
            )
            
            # Create policy instance
            if callable(policy_class):
                policy = policy_class()
            else:
                policy = policy_class
            
            # Run simulation
            sim = Simulation(env, policy, n_timesteps)
            result = sim.run()
            results[policy_name].append(result)
    
    # Aggregate results
    comparison = {}
    for policy_name, runs in results.items():
        final_stresses = [r['final_metrics']['mean_stress'] for r in runs]
        final_inequalities = [r['final_metrics']['support_gini'] for r in runs]
        pct_never = [r['final_metrics']['pct_never_supported'] for r in runs]
        
        comparison[policy_name] = {
            'mean_final_stress': np.mean(final_stresses),
            'std_final_stress': np.std(final_stresses),
            'mean_inequality': np.mean(final_inequalities),
            'mean_pct_never_supported': np.mean(pct_never),
            'all_runs': runs
        }
    
    return comparison