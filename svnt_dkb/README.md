# SVNT-DKB Framework

A Data-Knowledge-Bayesian integrated framework for safety evaluation of Autonomous Driving Systems (ADS) under small-sample conditions.

## Overview

The SVNT-DKB framework integrates heterogeneous multi-source data with expert knowledge through a four-dimensional System-Vehicle-Network-Traffic (SVNT) assessment model. It leverages Dempster-Shafer (DS) evidence theory to fuse probabilistic expert knowledge into Bayesian network structure learning, overcoming small-sample limitations.

## Repository Structure
svnt_dkb/
├── main.py                # Main execution script
├── src/
│   ├── data_preprocessing.py  # NuScenes dataset processing
│   ├── ds_fusion.py           # Dempster-Shafer expert knowledge fusion
│   ├── bayesian_network.py    # SVNT Bayesian Network implementation
│   └── evaluation.py          # Evaluation metrics and testing
├── data/                   # Sample data directory
├── results/                # Output results directory
└── requirements.txt        # Required dependencies
## Installation

1. Clone this repository:
   ```
   git clone https://github.com/SEU-ADS/SVNT-DKB.git
   cd SVNT-DKB
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Download the nuScenes dataset from https://www.nuscenes.org/ and extract it to a directory.

## Usage

Run the main script with required parameters:
python main.py \
    --nuscenes_path /path/to/nuscenes \
    --expert_data_path data/expert_assessments.csv \
    --output_path results \
    --scenarios urban,highway,heavy_rain \
    --newbic_weight 0.7 \
    --epochs 50
### Parameters:
- `--nuscenes_path`: Path to the raw nuScenes dataset
- `--expert_data_path`: Path to CSV file with expert knowledge assessments
- `--output_path`: Directory for saving results
- `--scenarios`: Comma-separated list of scenarios to evaluate
- `--newbic_weight`: Weight for knowledge term in NewBIC scoring
- `--epochs`: Number of training epochs

## Data Format

Expert knowledge data should be a CSV file with the following columns:
- `expert_id`: Unique identifier for each expert
- `relationship`: Causal relationship (e.g., "N1->N2")
- `exists_prob`: Probability that the relationship exists (0-1)
- `not_exists_prob`: Probability that the relationship does not exist (0-1)
- `uncertainty`: Uncertainty in the assessment (0-1)

## Results

The framework generates:
- Evaluation metrics (accuracy, precision, recall, F1-score, latency)
- Performance plots (accuracy by scenario, latency comparison)
- CSV files with detailed results
- Trained Bayesian Network model

## Citation

If you use this framework in your research, please cite our paper:
[Insert citation information here]
