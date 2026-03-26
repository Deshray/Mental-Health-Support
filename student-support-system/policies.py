import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression

class Policy:
    """Base class for support allocation policies."""
    def select_students(self, env, timestep):
        """Return indices of students to support."""
        raise NotImplementedError

class RandomPolicy(Policy):
    """Randomly select students."""
    def select_students(self, env, timestep):
        return np.random.choice(env.n_students, size=env.n_counselors, replace=False)

class OraclePolicy(Policy):
    """Cheating policy that sees true stress (upper bound)."""
    def select_students(self, env, timestep):
        true_stress = env.get_true_stress()
        return np.argsort(true_stress)[-env.n_counselors:]

class GreedyObservedPolicy(Policy):
    """Support students with highest observed risk."""
    def select_students(self, env, timestep):
        observed = env.get_observations()
        return np.argsort(observed)[-env.n_counselors:]

class NaiveMLPolicy(Policy):
    """
    Train ML model on historical data to predict stress.
    This creates feedback loops!
    """
    def __init__(self, warmup_steps=15):
        self.warmup_steps = warmup_steps
        self.model = LogisticRegression(max_iter=1000)
        
    def select_students(self, env, timestep):
        # Use greedy policy during warmup
        if timestep < self.warmup_steps:
            observed = env.get_observations()
            return np.argsort(observed)[-env.n_counselors:]
        
        # Collect training data
        X, y = self._prepare_training_data(env)
        
        # Check if we have at least 2 classes
        if len(np.unique(y)) < 2:
            # Fall back to greedy if data is too homogeneous
            observed = env.get_observations()
            return np.argsort(observed)[-env.n_counselors:]
        
        # Train model
        self.model.fit(X, y)
        
        # Predict on current observations
        current_X = self._get_features(env)
        predictions = self.model.predict_proba(current_X)[:, 1]
        
        # Select top-k
        return np.argsort(predictions)[-env.n_counselors:]
    
    def _prepare_training_data(self, env):
        """Prepare features and labels from history."""
        X = []
        y = []
        
        for student in env.students:
            if len(student.observed_risk_history) > 1:
                # Features: recent observed risk, past support
                recent_obs = student.observed_risk_history[-1]
                past_support = sum(student.support_history[-3:]) if len(student.support_history) >= 3 else 0
                
                X.append([recent_obs, past_support])
                
                # Label: is stress high? (threshold at 0.5 for better class balance)
                y.append(1 if student.stress > 0.5 else 0)
        
        return np.array(X), np.array(y)
    
    def _get_features(self, env):
        """Get current features for all students."""
        X = []
        for student in env.students:
            recent_obs = student.observed_risk_history[-1] if student.observed_risk_history else 0.5
            past_support = sum(student.support_history[-3:]) if len(student.support_history) >= 3 else 0
            X.append([recent_obs, past_support])
        return np.array(X)

class FairnessConstrainedPolicy(Policy):
    """
    Improved policy with fairness constraints:
    - Maximum support per student
    - Minimum coverage guarantee
    """
    def __init__(self, max_support_per_student=5, min_coverage_pct=0.5):
        self.max_support = max_support_per_student
        self.min_coverage = min_coverage_pct
        
    def select_students(self, env, timestep):
        observed = env.get_observations()
        support_counts = np.array([s.get_num_supports() for s in env.students])
        
        # Create candidate pool (students not at max support)
        eligible = support_counts < self.max_support
        
        # If we haven't met minimum coverage, prioritize unsupported
        pct_supported = np.mean(support_counts > 0)
        if pct_supported < self.min_coverage:
            # Prioritize students with zero support
            never_supported = support_counts == 0
            if np.sum(never_supported) >= env.n_counselors:
                eligible = never_supported
        
        # Among eligible, select highest observed risk
        eligible_indices = np.where(eligible)[0]
        if len(eligible_indices) == 0:
            return np.random.choice(env.n_students, size=env.n_counselors, replace=False)
        
        eligible_risks = observed[eligible_indices]
        selected_local = np.argsort(eligible_risks)[-env.n_counselors:]
        return eligible_indices[selected_local]

class CausalPolicy(Policy):
    """
    Uses causal reasoning to estimate treatment effects.
    Adjusts for selection bias.
    """
    def __init__(self, warmup_steps=15):
        self.warmup_steps = warmup_steps
        
    def select_students(self, env, timestep):
        if timestep < self.warmup_steps:
            observed = env.get_observations()
            return np.argsort(observed)[-env.n_counselors:]
        
        # Estimate counterfactual stress reduction
        treatment_effects = self._estimate_treatment_effects(env)
        
        # Select students with highest estimated benefit
        return np.argsort(treatment_effects)[-env.n_counselors:]
    
    def _estimate_treatment_effects(self, env):
        """
        Estimate average treatment effect for each student.
        Simple approach: compare stress changes for supported vs unsupported.
        """
        effects = []
        
        for student in env.students:
            if len(student.stress_history) < 2:
                effects.append(0.5)
                continue
            
            # Compute stress changes when supported vs not
            stress_changes_supported = []
            stress_changes_not_supported = []
            
            for t in range(len(student.support_history)):
                if t + 1 < len(student.stress_history):
                    change = student.stress_history[t+1] - student.stress_history[t]
                    if student.support_history[t] == 1:
                        stress_changes_supported.append(change)
                    else:
                        stress_changes_not_supported.append(change)
            
            # Estimate treatment effect
            if stress_changes_supported and stress_changes_not_supported:
                ate = np.mean(stress_changes_not_supported) - np.mean(stress_changes_supported)
            else:
                ate = student.observed_risk_history[-1]
            
            # Combine with current risk
            current_risk = student.observed_risk_history[-1] if student.observed_risk_history else 0.5
            effects.append(current_risk * (1 + ate))
        
        return np.array(effects)