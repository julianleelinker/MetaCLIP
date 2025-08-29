#!/usr/bin/env python3
"""
Process image-text pairs and match them with metadata entries.
The output filename is determined by the dataset name extracted from the input path.
"""

# Standard library imports
import os
import json
import logging
from datetime import datetime
from typing import Tuple, List, Dict, Optional, Union
import argparse
import pathlib

# Third-party imports
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from metaclip.substr_matching import spacing

# Local imports
# from dataset_names import get_dataset_name

spaced_metadata = None

def substr_matching(text: str, metadata: List[str]) -> Tuple[List[str], List[int]]:
    """
    Perform substring matching to find metadata entries in the given text.

    Args:
        text (str): The text to search within.
        metadata (List[str]): List of metadata entries to match.

    Returns:
        Tuple[List[str], List[int]]: Matched entries and their corresponding indices.
    """
    global spaced_metadata
    if spaced_metadata is None:
        spaced_metadata = [f" {entry} " for entry in metadata]

    text = spacing(text)
    matched_entry = []
    matched_entry_id = []
    for entry_id, entry in enumerate(spaced_metadata):
        if entry in text:
            matched_entry.append(entry.strip())
            matched_entry_id.append(entry_id)
    return matched_entry, matched_entry_id

def process_single_pair(img_text_pair: Dict, metadata: List[str], remove_img_paths: set, selected_img_paths: set) -> Optional[Dict]:
    """
    Process a single image-text pair, performing substring matching if not in remove_img_paths.

    Args:
        img_text_pair (Dict): A single image-text pair.
        metadata (List[str]): Metadata for substring matching.
        remove_img_paths (set): Set of image paths to skip.
        selected_img_paths (set): Set of image paths to process.

    Returns:
        Dict: Processed image-text pair with matching entries and IDs, or None if skipped.
    """
    # Skip if in remove_img_paths
    if len(remove_img_paths) and img_text_pair['image_path'] in remove_img_paths:
        return None
    
    # Skip if selected_img_paths is specified and the current image is not in it
    if len(selected_img_paths) and img_text_pair['image_path'] not in selected_img_paths:
        return None
    
    text = img_text_pair['text']
    entries, entry_ids = substr_matching(text, metadata)
    img_text_pair['entry'] = entries
    img_text_pair['entry_id'] = entry_ids
    return img_text_pair

def main(img_text_pair_root: str, output_folder: str, img_text_pair_batch_size: int = 100000, 
         remove_img_list: Union[str, None] = None, selected_img_list: Union[str, None] = None,
         base_json_file: Union[str, None] = None) -> None:
    """
    Process image-text pairs and match them with metadata entries, saving results to a file.

    Args:
        img_text_pair_file_list (List[str]): List of paths to the image-text pair files (JSON).
        output_folder (str): Path to the output folder.
        img_text_pair_batch_size (int): Number of pairs to process in each batch.
        remove_img_list (str, optional): Path to the JSON file containing images to remove.
        selected_img_list (str, optional): Path to the JSON file containing images to select.
    """
    img_text_pair_file_list = list(pathlib.Path(img_text_pair_root).rglob("metaclip_annos.json"))

    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Configure logging
    log_file = os.path.join(output_folder, "log_00.txt")
    logging.basicConfig(
        level=logging.INFO,
        filename=log_file,
        filemode='w',
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logging.info("Script started.")

    # Get dataset name from input file path
    # dataset_name = get_dataset_name(img_text_pair_file_list[0])
    dataset_name = "image_text-back"
    if not dataset_name:
        logging.error("Could not extract dataset name from input file path")
        return

    output_file = os.path.join(output_folder, f"{dataset_name}_img_entry_ids.json")
    output_file_part = os.path.join(output_folder, f"{dataset_name}_img_entry_ids_part.json")
    # Log input parameters
    logging.info(f"Image-text pair files: {img_text_pair_file_list}")
    logging.info(f"Dataset name: {dataset_name}")
    logging.info(f"Output file: {output_file}")
    logging.info(f"Batch size: {img_text_pair_batch_size}")
    if remove_img_list:
        logging.info(f"Remove image list: {remove_img_list}")
    if selected_img_list:
        logging.info(f"Selected image list: {selected_img_list}")

    # Load metadata
    try:
        with open("metadata.json") as f:
            metadata = json.load(f)
        logging.info(f"Loaded metadata.json successfully. {len(metadata)} metadata entries found.")
    except Exception as e:
        logging.error(f"Error loading metadata.json: {e}")
        return

    # Load image-text pairs
    img_text_pair_list = []
    for img_text_pair_file in img_text_pair_file_list:
        try:
            with open(img_text_pair_file, 'r') as f:
                current_pairs = json.load(f)
                img_text_pair_list.extend(current_pairs)
            logging.info(f"Loaded {len(current_pairs)} pairs from {img_text_pair_file}")
        except Exception as e:
            logging.error(f"Error loading {img_text_pair_file}: {e}")
            return
    
    logging.info(f"Total pairs loaded: {len(img_text_pair_list)}")

    # Load selected image list
    selected_img_paths = set()
    if selected_img_list:
        try:
            with open(selected_img_list, 'r') as f:
                selected_img_list_data = json.load(f)
            if isinstance(selected_img_list_data, list):
                if selected_img_list_data and isinstance(selected_img_list_data[0], str):
                    selected_img_paths = set(selected_img_list_data)
                elif selected_img_list_data and isinstance(selected_img_list_data[0], dict):
                    selected_img_paths = {item['image_path'] for item in selected_img_list_data}
            logging.info(f"Selected {len(selected_img_paths)} images for processing")
        except Exception as e:
            logging.error(f"Error loading {selected_img_list}: {e}")
            return

    # Load images to remove if specified
    remove_img_paths = set()
    if remove_img_list:
        try:
            with open(remove_img_list, 'r') as f:
                remove_img_list_data = json.load(f)
            if isinstance(remove_img_list_data, list):
                if remove_img_list_data and isinstance(remove_img_list_data[0], dict):
                    remove_img_paths = {item['image_path'] for item in remove_img_list_data}
                elif remove_img_list_data and isinstance(remove_img_list_data[0], str):
                    remove_img_paths = set(remove_img_list_data)
            logging.info(f"Loaded {len(remove_img_paths)} images to remove")
        except Exception as e:
            logging.error(f"Error loading {remove_img_list}: {e}")
            return

    # Create batches for processing
    num_pairs = len(img_text_pair_list)
    num_batches = (num_pairs + img_text_pair_batch_size - 1) // img_text_pair_batch_size  # Ceiling division
    
    # Process batches
    all_processed_pairs = []
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * img_text_pair_batch_size
        end_idx = min(start_idx + img_text_pair_batch_size, num_pairs)
        current_batch = img_text_pair_list[start_idx:end_idx]
        
        logging.info(f"Processing batch {batch_idx+1}/{num_batches} with {len(current_batch)} pairs")
        
        # Process batch using ProcessPoolExecutor
        with ProcessPoolExecutor() as executor:
            batch_results = list(
                tqdm(
                    executor.map(
                        process_single_pair,
                        current_batch,
                        [metadata] * len(current_batch),
                        [remove_img_paths] * len(current_batch),
                        [selected_img_paths] * len(current_batch)
                    ),
                    total=len(current_batch),
                    desc=f"Batch {batch_idx+1}/{num_batches}",
                )
            )
        
        # Filter out None values (skipped pairs)
        valid_results = [pair for pair in batch_results if pair is not None]
        all_processed_pairs.extend(valid_results)
        
        logging.info(f"Batch {batch_idx+1} completed. Kept {len(valid_results)} pairs.")
        try:
            with open(output_file_part, 'w') as f:
                json.dump(all_processed_pairs, f)
            logging.info(f"Results saved to {output_file_part}. Total valid pairs: {len(all_processed_pairs)}")
        except Exception as e:
            logging.error(f"Error saving results to {output_file_part}: {e}")
            return

    if base_json_file:
        try:
            with open(base_json_file, 'r') as f:
                base_data = json.load(f)
            # import ipdb; ipdb.set_trace()
            all_processed_pairs.extend(base_data)
            logging.info(f"Loaded base JSON file {base_json_file}")
        except Exception as e:
            logging.error(f"Error loading base JSON file {base_json_file}: {e}")
            return

    # Save results
    try:
        with open(output_file, 'w') as f:
            json.dump(all_processed_pairs, f)
        logging.info(f"Results saved to {output_file}. Total valid pairs: {len(all_processed_pairs)}")
    except Exception as e:
        logging.error(f"Error saving results to {output_file}: {e}")
        return

    logging.info("Script completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process image-text pairs and perform metadata matching.")
    # parser.add_argument(
    #     "--img_text_pair_file", nargs='+',
    #     type=str,
    #     default=['/mnt/data-home/mobility-multimodal/data-curation/Public_Works/20241230/Public_Works_20241230_llava-onevision-0.5b-full.json'],
    #     help="Path to the image-text pair file(s)."
    # )
    parser.add_argument(
        "--img_text_pair_root",
        type=str,
        default="/mnt/lighthouseACD/image_text",
        help="Path to the image-text pair file(s)."
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default=f"/mnt/data-home/chungan/MetaCLIP/{os.path.splitext(os.path.basename(__file__))[0]}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
        help="Output folder name (default: '{script_name}_{YYYYMMDDHHMMSS}')."
    )
    parser.add_argument(
        "--img_text_pair_batch_size",
        type=int,
        default=1000,
        help="Number of image-text pairs to process in each batch."
    )
    parser.add_argument(
        "--remove_img_list",
        type=str,
        help="Optional path to the JSON file containing images to remove."
    )
    parser.add_argument(
        "--selected_img_list",
        type=str,
        help="Optional path to the JSON file containing images to select."
    )
    parser.add_argument(
        "--base_json_file", 
        type=str, 
        help="Optional json_file for create id incrementally", 
        default=None
    )
    args = parser.parse_args()
    print("llava file:", args.img_text_pair_root, "output folder:", args.output_folder)
    main(args.img_text_pair_root, args.output_folder, args.img_text_pair_batch_size,
         args.remove_img_list, args.selected_img_list, args.base_json_file)