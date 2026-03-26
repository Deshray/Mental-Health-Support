import numpy as np
from agents import Student

class CampusEnvironment:
    """
    Simulates the mental health support environment on campus.
    """
    def __init__(self, n_students=100, n_counselors=5, 
                 alpha=0.25, beta=0.08, gamma=0.12, noise_std=0.15):
        """
        Parameters:
        - n_students: number of students
        - n_counselors: number of support slots per timestep
        - alpha: counseling effectiveness (reduced from 0.3)
        - beta: external stress variance (increased from 0.05)
        - gamma: burnout penalty (increased from 0.1)
        - noise_std: observation noise (increased from 0.1)
        """
        self.n_students = n_students
        self.n_counselors = n_counselors
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.noise_std = noise_std
        
        # Initialize students
        self.students = [Student(i) for i in range(n_students)]
        
    def get_observations(self):
        """
        Get noisy observations for all students.
        Returns: array of observed risks
        """
        return np.array([s.get_observed_risk(self.noise_std) for s in self.students])
    
    def get_true_stress(self):
        """Get true (hidden) stress levels."""
        return np.array([s.stress for s in self.students])
    
    def apply_policy(self, support_indices):
        """
        Apply support to selected students.
        
        Parameters:
        - support_indices: list of student indices to support
        """
        support_set = set(support_indices[:self.n_counselors])
        
        for i, student in enumerate(self.students):
            if i in support_set:
                student.receive_support()
                student.update_stress(
                    received_support=True,
                    alpha=self.alpha,
                    beta=self.beta,
                    gamma=self.gamma
                )
            else:
                student.no_support()
                student.update_stress(
                    received_support=False,
                    alpha=self.alpha,
                    beta=self.beta,
                    gamma=self.gamma
                )
    
    def get_metrics(self):
        """
        Compute environment metrics.
        """
        stress_levels = self.get_true_stress()
        support_counts = np.array([s.get_num_supports() for s in self.students])
        
        return {
            'mean_stress': np.mean(stress_levels),
            'std_stress': np.std(stress_levels),
            'max_stress': np.max(stress_levels),
            'pct_never_supported': np.mean(support_counts == 0) * 100,
            'support_gini': self._gini_coefficient(support_counts)
        }
    
    def _gini_coefficient(self, x):
        """Compute Gini coefficient for inequality measure."""
        n = len(x)
        x_sorted = np.sort(x)
        cumsum = np.cumsum(x_sorted)
        return (2 * np.sum((np.arange(1, n+1)) * x_sorted)) / (n * cumsum[-1]) - (n + 1) / n if cumsum[-1] > 0 else 0
    
    def reset(self):
        """Reset environment to initial state."""
        self.students = [Student(i) for i in range(self.n_students)]