import numpy as np
import pandas as pd
import networkx as nx
from pgmpy.estimators import HillClimbSearch, BicScore
from pgmpy.models import BayesianNetwork
from pgmpy.metrics import log_likelihood_score

class SVNTBayesianNetwork:
    def __init__(self, num_nodes, knowledge_prior=None):
        self.num_nodes = num_nodes  # 30 for full SVNT model
        self.knowledge_prior = knowledge_prior or {}
        self.model = BayesianNetwork()
        self.nodes = [f'N{i}' for i in range(num_nodes)]
        self.model.add_nodes_from(self.nodes)
        
    def _new_bic_score(self, data, model):
        """Knowledge-augmented BIC scoring function"""
        # Traditional BIC score
        n = data.shape[0]
        bic = BicScore(data).score(model)
        
        # Knowledge infusion term
        knowledge_term = 0
        for (u, v) in model.edges():
            rel = f"{u}->{v}"
            if rel in self.knowledge_prior:
                # Add knowledge prior weight
                knowledge_prob = self.knowledge_prior[rel]['probability']
                knowledge_term += knowledge_prob * np.log(knowledge_prob + 1e-10)
        
        # Balance parameter between data and knowledge
        phi = 0.7  # Can be tuned based on data scarcity
        m = len(model.edges())  # Number of edges
        e = len(self.knowledge_prior)  # Number of expert relationships
        
        # Combine terms
        new_bic = bic + phi * e/m * knowledge_term
        return new_bic
    
    def train(self, X, new_bic_weight=0.7, epochs=50):
        """Train the Bayesian Network with knowledge infusion"""
        # Convert to DataFrame with node names
        df = pd.DataFrame(X, columns=self.nodes)
        
        # Create custom estimator with NewBIC
        class KnowledgeAugmentedEstimator(HillClimbSearch):
            def __init__(self, data, model, new_bic_weight, knowledge_prior):
                super().__init__(data)
                self.model = model
                self.new_bic_weight = new_bic_weight
                self.knowledge_prior = knowledge_prior
                
            def score(self, model):
                return self._new_bic_score(self.data, model)
                
            def _new_bic_score(self, data, model):
                # Implementation of NewBIC from Equation 4
                n = data.shape[0]
                log_likelihood = log_likelihood_score(model, data)
                num_params = sum(len(cpd) for cpd in model.get_cpds()) if model.cpds else 0
                
                # Traditional BIC component
                bic = log_likelihood - (num_params * np.log(n)) / 2
                
                # Knowledge infusion component
                knowledge_term = 0
                for (u, v) in model.edges():
                    rel = f"{u}->{v}"
                    if rel in self.knowledge_prior:
                        knowledge_prob = self.knowledge_prior[rel]['probability']
                        knowledge_term += knowledge_prob * np.log(knowledge_prob + 1e-10)
                
                # Combine components with weight
                return bic + new_bic_weight * knowledge_term
        
        # Search for optimal structure
        print("Searching for optimal Bayesian Network structure...")
        estimator = KnowledgeAugmentedEstimator(
            df, self.model, new_bic_weight, self.knowledge_prior
        )
        best_model = estimator.estimate(
            scoring_method=self._new_bic_score,
            max_indegree=3,
            max_iter=epochs
        )
        
        # Update model with learned structure
        self.model = best_model
        
        # Learn parameters (conditional probability tables)
        print("Learning conditional probability distributions...")
        from pgmpy.estimators import MaximumLikelihoodEstimator
        self.model.fit(df, estimator=MaximumLikelihoodEstimator)
        
        return self.model
    
    def predict(self, X):
        """Predict safety risk levels"""
        # Convert to DataFrame
        df = pd.DataFrame(X, columns=self.nodes[:X.shape[1]])
        
        # Predict for each sample
        predictions = []
        for _, row in df.iterrows():
            # Get evidence (all nodes except target)
            evidence = row.to_dict()
            
            # Perform inference
            from pgmpy.inference import VariableElimination
            infer = VariableElimination(self.model)
            
            # Get distribution for target node (last node)
            target = self.nodes[-1]
            try:
                pred = infer.query([target], evidence=evidence)
                predictions.append(pred.values)
            except:
                # Fallback for missing evidence
                predictions.append(np.array([0.25, 0.25, 0.25, 0.25]))  # Uniform distribution
        
        return np.array(predictions)
    
    def save_model(self, path):
        """Save model to file"""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
    
    def load_model(self, path):
        """Load model from file"""
        import pickle
        with open(path, 'rb') as f:
            self.model = pickle.load(f)
