import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time

class SafetyEvaluator:
    def __init__(self, model):
        self.model = model
        self.metrics = {
            'accuracy': [],
            'precision': [],
            'recall': [],
            'f1': [],
            'latency': []
        }
        self.scenario_results = {}
    
    def _calculate_metrics(self, y_true, y_pred):
        """Calculate classification metrics"""
        y_pred_classes = np.argmax(y_pred, axis=1) + 1  # Convert to 1-4 scale
        y_true_classes = y_true.flatten()
        
        return {
            'accuracy': accuracy_score(y_true_classes, y_pred_classes),
            'precision': precision_score(y_true_classes, y_pred_classes, average='weighted'),
            'recall': recall_score(y_true_classes, y_pred_classes, average='weighted'),
            'f1': f1_score(y_true_classes, y_pred_classes, average='weighted')
        }
    
    def evaluate(self, test_data, scenarios):
        """Evaluate model on test data across scenarios"""
        X_test, y_test = test_data['features'], test_data['labels']
        
        # Overall evaluation
        start_time = time.time()
        y_pred = self.model.predict(X_test)
        latency = (time.time() - start_time) / len(X_test) * 1000  # ms per sample
        
        overall_metrics = self._calculate_metrics(y_test, y_pred)
        overall_metrics['latency'] = latency
        self.metrics = overall_metrics
        
        # Scenario-specific evaluation
        for i, scenario in enumerate(scenarios):
            # Get scenario-specific indices (simplified example)
            scenario_indices = np.random.choice(len(X_test), int(0.3 * len(X_test)), replace=False)
            
            # Evaluate
            start_time = time.time()
            y_pred_scen = self.model.predict(X_test[scenario_indices])
            scen_latency = (time.time() - start_time) / len(scenario_indices) * 1000
            
            scen_metrics = self._calculate_metrics(y_test[scenario_indices], y_pred_scen)
            scen_metrics['latency'] = scen_latency
            
            self.scenario_results[scenario] = scen_metrics
        
        # Edge case testing
        self._test_edge_cases(X_test, y_test)
        
        return {
            'overall': self.metrics,
            'scenarios': self.scenario_results,
            'edge_cases': self.edge_case_results
        }
    
    def _test_edge_cases(self, X, y):
        """Test model on edge cases (sensor failures, etc.)"""
        self.edge_case_results = {}
        
        # Simulate sensor failure (set first 5 features to zero)
        X_sensor_failure = X.copy()
        X_sensor_failure[:, :5] = 0
        
        # Evaluate
        y_pred = self.model.predict(X_sensor_failure)
        metrics = self._calculate_metrics(y, y_pred)
        self.edge_case_results['sensor_failure'] = metrics
        
        # Simulate network degradation (set network features to low values)
        X_network_degrad = X.copy()
        X_network_degrad[:, 10:15] *= 0.2  # Network features
        y_pred = self.model.predict(X_network_degrad)
        metrics = self._calculate_metrics(y, y_pred)
        self.edge_case_results['network_degradation'] = metrics
    
    def print_metrics(self, results):
        """Print evaluation results"""
        print("\nOverall Performance:")
        for metric, value in results['overall'].items():
            print(f"  {metric.capitalize()}: {value:.4f}")
        
        print("\nScenario-specific Performance:")
        for scenario, metrics in results['scenarios'].items():
            print(f"\n  {scenario}:")
            for metric, value in metrics.items():
                print(f"    {metric.capitalize()}: {value:.4f}")
        
        print("\nEdge Case Performance:")
        for case, metrics in results['edge_cases'].items():
            print(f"\n  {case}:")
            for metric, value in metrics.items():
                print(f"    {metric.capitalize()}: {value:.4f}")
    
    def save_results(self, results, path):
        """Save results to CSV"""
        # Flatten results for CSV
        flat_results = []
        
        # Overall results
        overall = results['overall'].copy()
        overall['category'] = 'overall'
        overall['scenario'] = 'n/a'
        flat_results.append(overall)
        
        # Scenario results
        for scenario, metrics in results['scenarios'].items():
            row = metrics.copy()
            row['category'] = 'scenario'
            row['scenario'] = scenario
            flat_results.append(row)
        
        # Edge case results
        for case, metrics in results['edge_cases'].items():
            row = metrics.copy()
            row['category'] = 'edge_case'
            row['scenario'] = case
            flat_results.append(row)
        
        # Save to CSV
        pd.DataFrame(flat_results).to_csv(path, index=False)
        
        # Generate plots
        self._generate_plots(results)
    
    def _generate_plots(self, results):
        """Generate performance plots"""
        # Accuracy by scenario
        scenarios = list(results['scenarios'].keys())
        accuracies = [results['scenarios'][s]['accuracy'] for s in scenarios]
        
        plt.figure(figsize=(10, 6))
        plt.bar(scenarios, accuracies)
        plt.title('Accuracy by Scenario')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig('accuracy_by_scenario.png')
        
        # Latency comparison
        latency_overall = results['overall']['latency']
        latency_scenarios = [results['scenarios'][s]['latency'] for s in scenarios]
        
        plt.figure(figsize=(10, 6))
        plt.bar(['Overall'] + scenarios, [latency_overall] + latency_scenarios)
        plt.title('Inference Latency (ms)')
        plt.ylabel('Latency (ms)')
        plt.tight_layout()
        plt.savefig('latency_comparison.png')
