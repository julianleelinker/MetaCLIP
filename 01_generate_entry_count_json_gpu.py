#!/usr/bin/env python3
"""
Process image entry IDs and count occurrences of each metadata entry,
using GPU acceleration for counting.
"""

# Standard library imports
import os
import json
import logging
from datetime import datetime
from typing import Optional, Dict, Union, List
import argparse

# Third-party imports
# from click import Option
from tqdm import tqdm
import torch

# Local imports
# from dataset_names import get_dataset_name

def process_data(data_list: list, metadata: list, remove_img_paths: set, selected_img_paths: set) -> Dict:
    """
    Process the data list and count entry occurrences using GPU acceleration.

    Args:
        data_list (list): List of data items containing entry IDs.
        metadata (list): List of metadata entries.
        remove_img_paths (set, optional): Set of image paths to skip.

    Returns:
        Dict: Dictionary mapping entries to their counts.
    """
    entry_id_count = torch.zeros(len(metadata), dtype=torch.int64).cuda()

    for item in tqdm(data_list):
        if len(remove_img_paths)>0 and item['image_path'] in remove_img_paths:
            continue

        if len(selected_img_paths)>0 and item['image_path'] not in selected_img_paths:
            continue
        
        entry_id = torch.tensor(item['entry_id']).to(torch.int64).cuda()
        img_entry_count = torch.bincount(entry_id, minlength=len(metadata))
        entry_id_count += img_entry_count

    entry_count = {}
    entry_id_count = entry_id_count.cpu().numpy()
    
    for entry_id, entry in enumerate(metadata):
        entry_count[entry] = int(entry_id_count[entry_id])

    return entry_count

def main(input_file: str, output_folder: str, remove_img_list: Optional[str], selected_img_path_file_list: Optional[List[str]]) -> None:
    """
    Main script function to process input data with logging and optional image removal.

    Args:
        input_file (str): Path to the input JSON file.
        output_folder (str): Path to the output folder.
        remove_img_list (str, optional): Path to the JSON file containing images to remove.
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Configure logging
    log_file = os.path.join(output_folder, "log_01.txt")
    logging.basicConfig(
        level=logging.INFO,
        filename=log_file,
        filemode='w',
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logging.info("Script started.")

    # # Get dataset name from input file path
    # dataset_name = get_dataset_name(input_file)
    dataset_name = "image_text-back"
    if not dataset_name:
        logging.error("Could not extract dataset name from input file path")
        return
    # dataset_name = 'Kaoshsiung_retrieval_76152'

    # Set output file path
    output_file = os.path.join(output_folder, f"{dataset_name}_entry_count.json")

    # Log input parameters
    logging.info(f"Input file: {input_file}")
    logging.info(f"Dataset name: {dataset_name}")
    logging.info(f"Output file: {output_file}")
    if remove_img_list:
        logging.info(f"Remove image list: {remove_img_list}")
    if selected_img_path_file_list:
        logging.info(f"Selected image path file list: {selected_img_path_file_list}")

    # Load input data
    try:
        with open(input_file, 'r') as f:
            data_list = json.load(f)
        logging.info(f"Loaded input file successfully: {len(data_list)} entries")
    except Exception as e:
        logging.error(f"Error loading input file {input_file}: {e}")
        return

    # Load metadata
    try:
        with open("metadata.json") as f:
            metadata = json.load(f)
        logging.info(f"Loaded metadata.json successfully: {len(metadata)} entries")
    except Exception as e:
        logging.error(f"Error loading metadata.json: {e}")
        return

    # Load remove image list if specified
    remove_img_paths = set()
    if remove_img_list:
        try:
            with open(remove_img_list, 'r') as f:
                remove_img_data = json.load(f)
            remove_img_paths = {item['image_path'] for item in remove_img_data}
            logging.info(f"Loaded remove image list successfully: {len(remove_img_paths)} images")
        except Exception as e:
            logging.error(f"Error loading remove image list {remove_img_list}: {e}")
            return
    
    # Load selected image list if specified
    selected_img_paths = set()
    if selected_img_path_file_list:
        for selected_img_path_file in selected_img_path_file_list:
            try:
                with open(selected_img_path_file, 'r') as f:
                    selected_img_data = json.load(f)
                if isinstance(selected_img_data[0], str):
                    selected_img_paths = selected_img_paths.union({item for item in selected_img_data})
                elif isinstance(selected_img_data[0], dict):
                    selected_img_paths = selected_img_paths.union({item['image_path'] for item in selected_img_data})
                logging.info(f"Loaded selected image path file successfully: {len(selected_img_paths)} images")
            except Exception as e:
                logging.error(f"Error loading selected image list {selected_img_paths}: {e}")
                return

    try:
        # Process data
        logging.info("Starting data processing...")
        entry_count = process_data(data_list, metadata, remove_img_paths, selected_img_paths)
        logging.info("Data processing completed")

        # Save processed data
        with open(output_file, 'w') as f:
            json.dump(entry_count, f)
        logging.info(f"Results saved to {output_file}")
    except Exception as e:
        logging.error(f"Error during processing: {e}")
        return

    logging.info("Script completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process entry IDs and count metadata occurrences.")
    parser.add_argument(
        "--input_file",
        type=str,
        default='/mnt/data-home/chungan/MetaCLIP/00_generate_img_entry_ids_pair_20250214150517/Ports_Corporation_20250124_img_entry_ids.json',
        help="Path to the input JSON file."
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default=f"/mnt/data-home/chungan/MetaCLIP/{os.path.splitext(os.path.basename(__file__))[0]}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
        
        help="Output folder name (default: '{script_name}_{YYYYMMDDHHMMSS}')."
    )
    parser.add_argument(
        "--remove_img_list",
        type=str,
        help="Optional path to the JSON file containing images to remove."
    )
    parser.add_argument(
        "--selected_img_path_list", nargs='+',
        # default=['/mnt/data-home/mobility-multimodal/data-curation/Transportation/20250109/Transportation_20250109_image_list_keep_0.95_rededuplicate.json',
        #          '/mnt/data-home/mobility-multimodal/data-curation/Transportation/20250109/Transportation_20250109_curated_t26.json',
        #          ],
        # default=['/mnt/data-home/mobility-multimodal/data-curation/Transportation/20241230/Transportation_20241230_image_list_keep_0.95_rededuplicate.json',
        #          '/mnt/data-home/mobility-multimodal/data-curation/Transportation/20241230/Transportation_20241230_curated_t23.json',
        #          ],
        # default=['/mnt/data-home/mobility-multimodal/data-curation/Sports_Development/20241223/Sports_Development_20241223_curated_t11.json',
        #          '/mnt/data-home/mobility-multimodal/data-curation/Sports_Development/20241223/Sports_Development_20241223_curated_t7_VIT_makeup.json',
        #          '/mnt/data-home/mobility-multimodal/data-curation/Sports_Development/20241223/Sports_Development_20241223_image_list_keep_0.95_rededuplicate.json'
        #          ],
        type=str,
        help="Optional path to the JSON file containing images to remove."
    )

    args = parser.parse_args()
    main(args.input_file, args.output_folder, args.remove_img_list, args.selected_img_path_list)