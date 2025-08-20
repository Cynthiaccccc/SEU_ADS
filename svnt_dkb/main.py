import argparse
import logging
from src.data_preprocessing import NuScenesProcessor
from src.ds_fusion import ExpertKnowledgeFusion
from src.bayesian_network import SVNTBayesianNetwork
from src.evaluation import SafetyEvaluator

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main(args):
    try:
        # Step 1: Data preprocessing
        logger.info("Starting data preprocessing...")
        data_processor = NuScenesProcessor(
            args.nuscenes_path,
            args.output_path,
            scenario_types=args.scenarios.split(',')
        )
        processed_data = data_processor.process()
        logger.info(f"Successfully processed {len(processed_data)} samples")

        # Step 2: Expert knowledge fusion using Dempster-Shafer
        logger.info("Fusing expert knowledge...")
        expert_fusion = ExpertKnowledgeFusion(args.expert_data_path)
        fused_knowledge = expert_fusion.fuse()
        logger.info("Expert knowledge fusion completed")

        # Step 3: Build and train Bayesian Network
        logger.info("Building SVNT Bayesian Network...")
        bn = SVNTBayesianNetwork(
            num_nodes=30,  # Full SVNT model with 30 indicators
            knowledge_prior=fused_knowledge
        )
        bn.train(
            processed_data['train'],
            new_bic_weight=args.newbic_weight,
            epochs=args.epochs
        )
        logger.info("Bayesian Network training completed")

        # Step 4: Evaluate safety
        logger.info("Starting safety evaluation...")
        evaluator = SafetyEvaluator(bn)
        results = evaluator.evaluate(
            processed_data['test'],
            scenarios=args.scenarios.split(',')
        )
        
        # Print and save results
        evaluator.print_metrics(results)
        evaluator.save_results(results, f"{args.output_path}/evaluation_results.csv")
        logger.info("Evaluation completed successfully")

    except Exception as e:
        logger.error(f"An error occurred: {str(e)}", exc_info=True)
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SVNT-DKB Framework for ADS Safety Evaluation")
    parser.add_argument('--nuscenes_path', type=str, required=True, 
                      help="Path to raw nuScenes dataset")
    parser.add_argument('--output_path', type=str, default='results', 
                      help="Output directory for results")
    parser.add_argument('--expert_data_path', type=str, required=True, 
                      help="Path to expert knowledge data")
    parser.add_argument('--scenarios', type=str, default='urban,highway,heavy_rain', 
                      help="Comma-separated list of scenarios to evaluate")
    parser.add_argument('--newbic_weight', type=float, default=0.7, 
                      help="Weight for knowledge term in NewBIC")
    parser.add_argument('--epochs', type=int, default=50, 
                      help="Number of training epochs")
    
    args = parser.parse_args()
    main(args)
