# #!/usr/bin/env python3
# """
# Process image-text pairs and match them with metadata entries.
# The output filename is determined by the dataset name extracted from the input path.
# """

# Standard library imports
import os
import json
import logging
from datetime import datetime
from typing import Tuple, List, Dict, Optional, Union
import argparse

# Third-party imports
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from metaclip.substr_matching import spacing

# Local imports
from dataset_names import get_dataset_name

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
        remove_img_paths (set, optional): Set of image paths to skip.

    Returns:
        Dict: Processed image-text pair with matching entries and IDs, or None if skipped.
    """
    if len(remove_img_paths) and img_text_pair['image_path'] in remove_img_paths:
        return None
    if len(selected_img_paths) and img_text_pair['image_path'] not in remove_img_paths:
        return None
    text = img_text_pair['text']
    entries, entry_ids = substr_matching(text, metadata)
    img_text_pair['entry'] = entries
    img_text_pair['entry_id'] = entry_ids
    return img_text_pair

def main(img_text_pair_file_list: List[str], output_folder: str, remove_img_list: Union[str, None] = None, selected_img_list: Union[str, None] = None) -> None:
    """
    Process image-text pairs and match them with metadata entries, saving results to a file.

    Args:
        img_text_pair_file (str): Path to the image-text pair file (JSON).
        output_folder (str): Path to the output folder.
        remove_img_list (str, optional): Path to the JSON file containing images to remove.
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Configure logging
    log_file = os.path.join(output_folder, "log.txt")
    logging.basicConfig(
        level=logging.INFO,
        filename=log_file,
        filemode='w',
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logging.info("Script started.")

    # Get dataset name from input file path
    dataset_name = get_dataset_name(img_text_pair_file_list[0])
    if not dataset_name:
        logging.error("Could not extract dataset name from input file path")
        return
    # dataset_name = 'Kaoshsiung_retrieval_76152'

    output_file = os.path.join(output_folder, f"{dataset_name}_img_entry_ids.json")
    
    # Log input parameters
    logging.info(f"Image-text pair file: {img_text_pair_file_list}")
    logging.info(f"Dataset name: {dataset_name}")
    logging.info(f"Output file: {output_file}")
    if remove_img_list:
        logging.info(f"Remove image list: {remove_img_list}")

    # Load metadata
    try:
        with open("metadata.json") as f:
            metadata = json.load(f)
        logging.info("Loaded metadata.json successfully.")
    except Exception as e:
        logging.error(f"Error loading metadata.json: {e}")
        return

    # Load image-text pairs
    img_text_pair_list = []
    for img_text_pair_file in img_text_pair_file_list:
        try:
            with open(img_text_pair_file, 'r') as f:
                img_text_pair_list += json.load(f)
            logging.info("Loaded image-text pair file successfully.")
        except Exception as e:
            logging.error(f"Error loading {img_text_pair_file}: {e}")
            return

    # Load selected image list
    selected_img_paths = set()
    if selected_img_list:
        try:
            with open(selected_img_list, 'r') as f:
                selected_img_list_data = json.load(f)
            if isinstance(selected_img_list_data[0], str):
                selected_img_paths = {item for item in selected_img_list_data}
            elif isinstance(selected_img_list_data[0], dict):
                selected_img_paths = {item['image_path'] for item in selected_img_list_data}
        except Exception as e:
            logging.error(f"Error loading {remove_img_list}: {e}")
            return
        logging.info("Loaded selected image path file list successfully.")


    # Load images to remove if specified
    remove_img_paths = set()
    if remove_img_list:
        try:
            with open(remove_img_list, 'r') as f:
                remove_img_list_data = json.load(f)
            remove_img_paths = {item['image_path'] for item in remove_img_list_data}
            logging.info("Loaded remove image list successfully.")
        except Exception as e:
            logging.error(f"Error loading {remove_img_list}: {e}")
            return

    num_batch = len(img_text_pair_list) // img_text_pair_batch_size
    if len(img_text_pair_list) % img_text_pair_batch_size or len(img_text_pair_list) < img_text_pair_batch_size:
        num_batch += 1
    
    img_text_pair_batch_list = []
    for i in range(num_batch):
        if i == num_batch-1:
            img_text_pair_batch_list.append(img_text_pair_batch_list[i*img_text_pair_batch_size:])
        else:
            img_text_pair_batch_list.append(img_text_pair_batch_list[i*img_text_pair_batch_size:(i+1)*img_text_pair_batch_size])


    # Perform substring matching using ProcessPoolExecutor
    for img_text_pair_batch in tqdm(img_text_pair_batch_list,total=len(img_text_pair_batch_list)):
        with ProcessPoolExecutor() as executor:
            processed_pairs = list(
                tqdm(
                    executor.map(
                        process_single_pair,
                        img_text_pair_batch,
                        [metadata] * len(img_text_pair_batch),
                        [remove_img_paths] * len(img_text_pair_batch),
                        [selected_img_paths] * len(img_text_pair_batch)
                    ),
                    total=len(img_text_pair_list),
                    desc="Processing image-text pairs",
                    leave=False
                )
            )

    # Filter out None values (skipped pairs)
    img_entry_pair_list = [pair for pair in processed_pairs if pair is not None]

    # Save results
    try:
        with open(output_file, 'w') as f:
            json.dump(img_entry_pair_list, f)
        logging.info(f"Results saved to {output_file}")
    except Exception as e:
        logging.error(f"Error saving results to {output_file}: {e}")
        return

    logging.info("Script completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process image-text pairs and perform metadata matching.")
    parser.add_argument(
        "--img_text_pair_file", nargs='+',
        type=str,
        default=['/mnt/data-home/mobility-multimodal/data-curation/Ports_Corporation/20250124/Ports_Corporation_20250124_llava-onevision-0.5b-full.json'],
        help="Path to the image-text pair file."
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default=f"{os.path.splitext(os.path.basename(__file__))[0]}_{datetime.now().strftime('%Y%m%d%H%M%S')}"+"_VIT_60000_patch",
        help="Output folder name (default: '{script_name}_{YYYYMMDDHHMMSS}')."
    )
    parser.add_argument(
        "--remove_img_list",
        # default='/mnt/data-home/raytan/MetaCLIP/00_generate_img_entry_ids_pair_20250116233828/Public_Works_20241230_img_entry_ids.json',
        # default=None,
        type=str,
        help="Optional path to the JSON file containing images to remove."
    )
    parser.add_argument(
        "--selected_img_list",
        # default='/mnt/data-home/mobility-multimodal/data-curation/Sports_Development/20241223/Sports_Development_20241223_image_list_keep_0.95_rededuplicate.json',
        type=str,
        help="Optional path to the JSON file containing images to remove."
    )
    args = parser.parse_args()
    main(args.img_text_pair_file, args.output_folder, args.remove_img_list, args.selected_img_list)