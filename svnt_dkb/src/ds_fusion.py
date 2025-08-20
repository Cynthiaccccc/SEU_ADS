import numpy as np
import pandas as pd
from scipy.stats import kappa

class ExpertKnowledgeFusion:
    def __init__(self, expert_data_path):
        self.expert_data_path = expert_data_path
        self.expert_data = self._load_expert_data()
        self.num_experts = len(self.expert_data['experts'])
        self.relationships = self.expert_data['relationships']
        
    def _load_expert_data(self):
        """Load expert assessments from CSV file"""
        df = pd.read_csv(self.expert_data_path)
        experts = df['expert_id'].unique().tolist()
        relationships = df['relationship'].unique().tolist()
        
        return {
            'experts': experts,
            'relationships': relationships,
            'data': df
        }
    
    def _calculate_kappa(self):
        """Calculate kappa statistic for inter-expert agreement"""
        # Create agreement matrix
        agreement_matrix = []
        for rel in self.relationships:
            rel_data = self.expert_data['data'][self.expert_data['data']['relationship'] == rel]
            ratings = rel_data.pivot(index='expert_id', columns='relationship', values='confidence').values
            agreement_matrix.append(ratings)
        
        # Calculate overall kappa
        all_ratings = np.concatenate(agreement_matrix, axis=1)
        avg_kappa = 0
        
        for i in range(self.num_experts):
            for j in range(i+1, self.num_experts):
                avg_kappa += kappa(all_ratings[i], all_ratings[j])[0]
        
        avg_kappa /= (self.num_experts * (self.num_experts - 1) / 2)
        return avg_kappa
    
    def _dempster_combination(self, masses):
        """Combine mass functions using Dempster's rule"""
        if len(masses) == 1:
            return masses[0]
            
        # Combine first two mass functions
        m1, m2 = masses[0], masses[1]
        combined = {}
        total_conflict = 0
        
        for a in m1:
            for b in m2:
                if a == b:
                    if a in combined:
                        combined[a] += m1[a] * m2[b]
                    else:
                        combined[a] = m1[a] * m2[b]
                else:
                    total_conflict += m1[a] * m2[b]
        
        # Normalize
        k = 1 - total_conflict
        if k == 0:
            # Complete conflict, return normalized average
            return {key: val/len(masses) for key, val in combined.items()}
            
        return {key: val/k for key, val in combined.items()}
    
    def fuse(self):
        """Fuse expert knowledge using Dempster-Shafer theory"""
        # Calculate expert agreement
        kappa_score = self._calculate_kappa()
        print(f"Inter-expert agreement (kappa): {kappa_score:.3f}")
        
        # Prepare mass functions for each relationship
        fused = {}
        for rel in self.relationships:
            rel_data = self.expert_data['data'][self.expert_data['data']['relationship'] == rel]
            
            # Create mass functions for each expert
            masses = []
            for expert in self.expert_data['experts']:
                expert_row = rel_data[rel_data['expert_id'] == expert].iloc[0]
                mass = {
                    'exists': expert_row['exists_prob'],
                    'not_exists': expert_row['not_exists_prob'],
                    'uncertain': expert_row['uncertainty']
                }
                masses.append(mass)
            
            # Combine using Dempster's rule
            fused_mass = self._dempster_combination(masses)
            fused[rel] = {
                'direction': rel,
                'probability': fused_mass['exists'],
                'uncertainty': fused_mass['uncertain']
            }
        
        # Save fusion results
        pd.DataFrame(fused.values()).to_csv('expert_fusion_results.csv', index=False)
        return fused
