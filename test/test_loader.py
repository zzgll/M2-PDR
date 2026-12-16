import os
import sys
import argparse
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
import prepare_loader as loader

def create_test_args(data_dir="./data"):
    args = argparse.Namespace()
    args.data_dir = data_dir
    args.embedding_pt = None  
    args.split_info = None
    args.response_pkl = None
    return args

def main():
    print("Testing modified prepare_loader.py...")
    
    DATA_DIR = "./GDSC_processing/gnn_split/gnn" 
    print(f"Looking for data in: {DATA_DIR}")

    args = create_test_args(data_dir=DATA_DIR)

    try:
        (
            N_train, M, P, WP, drug_embs,
            train_dataset, test_dataset,
            train_input, test_input, Ytest,
            cell_mean_score, drug_mean_score, overall_mean_score,
            val_dataset, val_input, val_Y, N_val
        ) = loader.prepare_loader(DATA_DIR, args)

        print("\n--- Load Successful ---")
        print(f"Number of training samples (N_train): {N_train}")
        print(f"Number of validation samples (N_val): {N_val}")
        print(f"Number of test samples (N_test): {len(test_dataset)}") # 直接用 len
        print(f"Number of drugs (M): {M}")
        print(f"Embedding dimension (P): {P}")
        print(f"Drug embeddings shape: {drug_embs.shape}")

        print(f"Training dataset type: {type(train_dataset)}")
        print(f"Validation dataset type: {type(val_dataset)}")
        print(f"Test dataset type: {type(test_dataset)}")

        print(f"Training dataset size: {len(train_dataset)}")
        if val_dataset is not None:
            print(f"Validation dataset size: {len(val_dataset)}")
        else:
            print("Validation dataset: None")
        print(f"Test dataset size: {len(test_dataset)}")

        print(f"Training input tensor shape: {train_input.shape}")
        if val_input is not None:
            print(f"Validation input tensor shape: {val_input.shape}")
        else:
            print("Validation input tensor: None")
        print(f"Test input tensor shape: {test_input.shape}")

        print(f"Ytest (Test response matrix) shape: {Ytest.shape}")
        if val_Y is not None:
            print(f"val_Y (Validation response matrix) shape: {val_Y.shape}")
        else:
            print("val_Y (Validation response matrix): None")

        print(f"Cell mean scores shape: {cell_mean_score.shape}")
        print(f"Drug mean scores shape: {drug_mean_score.shape}")
        print(f"Overall mean score: {overall_mean_score}")

        
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()