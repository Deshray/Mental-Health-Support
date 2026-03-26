import numpy as np

class Student:
    """
    Represents a student with hidden stress levels and observable indicators.
    """
    def __init__(self, student_id, initial_stress=None):
        self.id = student_id
        self.stress = initial_stress if initial_stress is not None else np.random.uniform(0.2, 0.8)
        self.stress_history = [self.stress]
        self.support_history = []
        self.observed_risk_history = []
        
    def get_observed_risk(self, noise_std=0.1):
        """
        Returns noisy observation of stress level.
        observed_risk = true_stress + noise
        """
        noise = np.random.normal(0, noise_std)
        observed = np.clip(self.stress + noise, 0, 1)
        self.observed_risk_history.append(observed)
        return observed
    
    def receive_support(self):
        """Mark that this student received support this timestep."""
        self.support_history.append(1)
    
    def no_support(self):
        """Mark that this student did not receive support this timestep."""
        self.support_history.append(0)
    
    def update_stress(self, received_support, alpha=0.3, beta=0.05, gamma=0.1):
        """
        Update stress according to dynamics:
        stress(t+1) = stress(t) - α*support + β*noise + γ*burnout
        
        Parameters:
        - alpha: effectiveness of counseling (reduces stress)
        - beta: random external stressors
        - gamma: burnout penalty if high stress ignored
        """
        # Support effect
        support_effect = -alpha if received_support else 0
        
        # Random external stressors
        external_noise = np.random.normal(0, beta)
        
        # Burnout if stressed and ignored
        burnout = 0
        if self.stress > 0.7 and not received_support:
            burnout = gamma
        
        # Update stress
        self.stress = np.clip(
            self.stress + support_effect + external_noise + burnout,
            0, 1
        )
        self.stress_history.append(self.stress)
    
    def get_num_supports(self):
        """Return total number of times this student received support."""
        return sum(self.support_history)