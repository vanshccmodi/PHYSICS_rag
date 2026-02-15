import os
import sys
import mlflow
from src.common import logger, setup_mlflow, ensure_directories
from src.extract import extract_and_classify
from src.transform import convert_to_json
from src.index import index_data
from src.evaluate import evaluate_pipeline

def main():
    logger.info("Initializing MLflow Pipeline...")
    
    # 1. Setup
    config = setup_mlflow()
    ensure_directories(config)
    
    try:
        # Start Parent Run
        with mlflow.start_run(run_name="Full_Pipeline_Run") as parent_run:
            logger.info(f"Started Parent Run ID: {parent_run.info.run_id}")
            
            # Log all parameters
            mlflow.log_params(config["ingestion"])
            mlflow.log_params(config["processing"])
            mlflow.log_params(config["embedding"])
            mlflow.log_params(config["vector_store"])
            
            # --- Stage 1: Extraction ---
            with mlflow.start_run(run_name="Stage_1_Extraction", nested=True):
                logger.info("Stage 1: Extraction Started")
                classified_items = extract_and_classify(config)
                mlflow.log_metric("extracted_items_count", len(classified_items))
                logger.info("Stage 1: Extraction Completed")

            # --- Stage 2: Transformation ---
            with mlflow.start_run(run_name="Stage_2_Transformation", nested=True):
                logger.info("Stage 2: Transformation Started")
                json_path = config["ingestion"]["structure_file"]
                hierarchy = convert_to_json(classified_items, json_path)
                mlflow.log_artifact(json_path)
                logger.info("Stage 2: Transformation Completed")

            # --- Stage 3: Indexing ---
            with mlflow.start_run(run_name="Stage_3_Indexing", nested=True):
                logger.info("Stage 3: Indexing Started")
                num_chunks = index_data(config)
                mlflow.log_metric("indexed_chunks", num_chunks)
                logger.info("Stage 3: Indexing Completed")
                
            # --- Stage 4: Evaluation ---
            with mlflow.start_run(run_name="Stage_4_Evaluation", nested=True):
                logger.info("Stage 4: Evaluation Started")
                avg_score = evaluate_pipeline(config)
                logger.info(f"Pipeline Evaluation Score: {avg_score}")
                logger.info("Stage 4: Evaluation Completed")
                
            logger.info("Pipeline Execution Successful!")
            
    except Exception as e:
        logger.error(f"Pipeline Failed: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
