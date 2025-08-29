import json
import random
from datetime import datetime
from pathlib import Path
import argparse
import logging
from typing import List, Dict, Any, Union, Optional, Set
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor

import glob
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

# from dataset_names import get_dataset_name

np.random.seed(20250407)

def setup_logging(output_dir: Path) -> None:
    """
    Set up logging configuration to write logs to both file and console.
    
    Args:
        output_dir: Directory path where the log file will be created
    """
    log_file = output_dir / 'log_03.txt'
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

def balance_sampling(matched_entry_ids: np.ndarray, entry_prob: np.ndarray) -> bool:
    """
    Perform balanced sampling based on entry probabilities.
    
    Args:
        matched_entry_ids: Array of entry IDs to sample from
        entry_prob: Array of sampling probabilities for each entry
    
    Returns:
        bool: True if any entry is selected based on probability, False otherwise
    """
    random_arr = np.random.rand(len(matched_entry_ids))
    matched_entry_prob = entry_prob[matched_entry_ids]
    return (random_arr < matched_entry_prob).any()

def load_remove_list(remove_file_list: List[Union[Path,str]]) -> Set[str]:
    """
    Load the remove list from JSON file if provided.
    
    Args:
        remove_file: Path to the remove list JSON file, or None if not provided
        
    Returns:
        Set of image paths to be removed
    """
    if remove_file_list is None:
        return set()
    remove_img_path_list = set()

    for remove_file in remove_file_list:
        try:
            with open(remove_file) as f:
                remove_data = json.load(f)
            if isinstance(remove_data[0], str):
                remove_img_path_list = remove_img_path_list.union({item for item in remove_data})
            elif isinstance(remove_data[0], dict):
                remove_img_path_list = remove_img_path_list.union({item['image_path'] for item in remove_data})
        except Exception as e:
            logging.error(f"Error loading selected image list {remove_file}: {e}")
            return

    return remove_img_path_list

def process_batch(
    batch_data: List[Dict],
    entry_prob: torch.Tensor,
    remove_paths: Set[str],
    selected_img_paths: Set[Union[Path, str]],
) -> List[Dict]:
    """
    Process a batch of entries with CUDA operations.
    
    Args:
        batch_data: List of entry dictionaries to process
        entry_prob: Tensor of entry probabilities
        remove_paths: Set of image paths to exclude
        
    Returns:
        List of curated entries
    """
    results = []
    for img_entry_ids in batch_data:
        # Skip if image path is in remove list
        if img_entry_ids['image_path'] in remove_paths:
            continue
        if len(selected_img_paths) > 0  and img_entry_ids['image_path'] not in selected_img_paths:
            continue
            
        entry_id = img_entry_ids['entry_id']
        img_entry_prob = entry_prob[entry_id]
        rand_num = torch.rand(len(img_entry_prob), device='cuda')
        curated = (rand_num < img_entry_prob).any()
        
        if curated:
            results.append(img_entry_ids)
    
    return results

def process_data(
    entry_count_file: Path,
    img_entry_ids_file: Path,
    metadata_file: Path,
    remove_file: Optional[Union[Path,str]],
    threshold: int,
    output_dir: Path,
    num_threads: int = 4,
    batch_size: int = 1000,
    selected_img_path_file_list: Optional[List[Union[Path, str]]] = None,
) -> None:
    """
    Process data files and perform balanced sampling based on entry counts.
    
    Args:
        entry_count_file: Path to the entry count JSON file
        img_entry_ids_file: Path to the image entry IDs JSON file
        metadata_file: Path to the metadata JSON file
        remove_file: Optional path to the remove list JSON file
        threshold: Threshold value for entry counts
        output_dir: Directory path where output files will be saved
        num_threads: Number of threads to use for processing
        batch_size: Size of batches for parallel processing
    """
    logger = logging.getLogger()
    
    # Get dataset name from input file path
    # dataset_name = get_dataset_name(img_entry_ids_file)
    dataset_name = "image_text-back"
    if not dataset_name:
        logging.error("Could not extract dataset name from img_entry_ids file path")
        return
    
    # Log input files
    logger.info(f"Processing with following inputs:")
    logger.info(f"Entry count file: {entry_count_file}")
    logger.info(f"Image entry IDs file: {img_entry_ids_file}")
    logging.info(f"Dataset name: {dataset_name}")
    logger.info(f"Metadata file: {metadata_file}")
    logger.info(f"Remove list file: {remove_file if remove_file else 'Not provided'}")
    logger.info(f"Selected image path file list: {selected_img_path_file_list if selected_img_path_file_list else 'Not provided'}")
    logger.info(f"Threshold value: {threshold}")
    logger.info(f"Using {num_threads} threads")
    
    # Load metadata
    with open(metadata_file) as f:
        metadata = json.load(f)
    logger.info(f"Loaded metadata with {len(metadata)} entries")
    
    # Load entry counts
    with open(entry_count_file) as f:
        entry_count_json = json.load(f)
    logger.info(f"Loaded entry counts for {len(entry_count_json)} entries")
    
    # Load remove list
    remove_paths = load_remove_list(remove_file)
    if remove_paths:
        logger.info(f"Loaded {len(remove_paths)} paths to remove")
    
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
            except Exception as e:
                logging.error(f"Error loading selected image list {selected_img_paths}: {e}")
                return
        logging.info(f"Loaded selected image path file list successfully: {len(selected_img_paths)} images")

    # Convert to numpy array
    entry_count = np.array([entry_count_json[entry] for entry in metadata], dtype=np.uint64)
    entry_count[entry_count < threshold] = threshold
    entry_prob = threshold / entry_count
    entry_prob = torch.from_numpy(entry_prob).cuda()
    
    # Load image entry IDs
    with open(img_entry_ids_file) as f:
        img_entry_ids_list = json.load(f)
    logger.info(f"Loaded {len(img_entry_ids_list)} image entry IDs")
    
    # Process entries in parallel
    D_star = []
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        # Split data into batches
        batches = [
            img_entry_ids_list[i:i + batch_size]
            for i in range(0, len(img_entry_ids_list), batch_size)
        ]
        
        # Process batches in parallel
        futures = []
        for batch in batches:
            future = executor.submit(process_batch, batch, entry_prob, remove_paths, selected_img_paths)
            futures.append(future)
        
        # Collect results
        for future in tqdm(concurrent.futures.as_completed(futures), 
                         total=len(futures),
                         desc="Processing batches"):
            D_star.extend(future.result())
    
    # Save results
    import time

    cur_time = time.strftime("%Y%m%d", time.localtime())
    output_file = output_dir / f"{dataset_name}_curated_t{threshold}_{cur_time}.json"
    with open(output_file, "w") as fw:
        json.dump(D_star, fw, indent=4, ensure_ascii=False)
    
    logger.info(f"Curated {len(D_star)} images")
    logger.info(f"Results saved to: {output_file}")


def main() -> None:
    """
    Main function to handle command line arguments and execute the data processing pipeline.
    """
    parser = argparse.ArgumentParser(description="Process and curate data based on entry counts")
    
    parser.add_argument("--img-entry-ids", type=Path,
                      default='/mnt/data-home/mobility-multimodal/data-curation/Ports_Corporation/20250124/Ports_Corporation_20250124_curated_t200.json',
                      help="Path to image entry IDs JSON file")
    parser.add_argument("--entry-count", type=Path,
                      default='/mnt/data-home/raytan/MetaCLIP/01_generate_entry_count_json_gpu_20250214171740/Ports_Corporation_20250124_entry_count.json',
                      help="Path to entry count JSON file")    
    parser.add_argument("--metadata", type=Path,
                      default='/home/chungan/MetaCLIP/metadata.json',
                      help="Path to metadata JSON file")
    parser.add_argument("--remove-path", type=Path,
                    default =None,
                    #   default=['/mnt/data-home/mobility-multimodal/vlm-annotations/Sports_Development/20241223/Sports_Development_20241223_image_list_keep_0.95.json'],
                    #   default=['/mnt/data-home/mobility-multimodal/data-curation/Transportation/20250109/Transportation_20250109_curated_t26.json'],
                    #   default=['/mnt/data-home/mobility-multimodal/data-curation/Transportation/20241230/Transportation_20241230_curated_t23.json'],
                    #   default=['/mnt/data-home/mobility-multimodal/data-curation/Sports_Development/20241223/Sports_Development_20241223_curated_t11.json', 
                    #            '/mnt/data-home/mobility-multimodal/data-curation/Sports_Development/20241223/Sports_Development_20241223_curated_t7_VIT_makeup.json'],
                    #   default=['/mnt/data-home/mobility-multimodal/data-curation/Mass_Rapid_Transit/20250213/Mass_Rapid_Transit_20250213_curated_t34.json',
                    #            '/mnt/data-home/mobility-multimodal/data-curation/Mass_Rapid_Transit/20250213/Mass_Rapid_Transit_20250213_curated_t21.json'],
                      help="Optional path to JSON file containing list of images to remove")
    parser.add_argument(
                      "--selected_img_path_list", nargs='+',
                    #   default=['/mnt/data-home/mobility-multimodal/data-curation/Water_Resources/20250213/Water_Resources_20250213_curated_t1.json'],
                    #   default=['/mnt/data-home/mobility-multimodal/data-curation/Transportation/20250115/Transportation_20250115_image_list_keep_0.95_rededuplicate.json'],
                    #   default=['/mnt/data-home/mobility-multimodal/data-curation/Sports_Development/20241223/Sports_Development_20241223_image_list_keep_0.95_rededuplicate.json'],
                    #   default=['/mnt/data-home/mobility-multimodal/data-curation/Water_Resources/20250106/Water_Resources_20250106_curated_t300_VIT_60000_patch.json'],
                    #   default=['/mnt/data-home/mobility-multimodal/data-curation/Transportation/20250109/Transportation_20250109_image_list_keep_0.95_rededuplicate.json'],
                    #   default=['/mnt/data-home/mobility-multimodal/data-curation/Transportation/20241230/Transportation_20241230_image_list_keep_0.95_rededuplicate.json'],
                    #   default=['/mnt/data-home/mobility-multimodal/data-curation/Sports_Development/20241223/Sports_Development_20241223_image_list_keep_0.95_rededuplicate.json'],
                      type=str,
                      help="Optional path to the JSON file containing images to remove.")
    parser.add_argument("--threshold", type=int, default=17,
                      help="Threshold value for entry counts (default: 7)")
    parser.add_argument("--threads", type=int, default=4,
                      help="Number of threads to use for processing (default: 4)")
    parser.add_argument("--batch-size", type=int, default=1000,
                      help="Batch size for parallel processing (default: 1000)")
    parser.add_argument("--output-dir", type=Path,
                      default=Path(f"/mnt/data-home/chungan/MetaCLIP/{Path(__file__).stem}_{datetime.now().strftime('%Y%m%d%H%M%S')}"),
                      help="Output directory (default: script_name_timestamp)")
    parser.add_argument("--task-case", type=str,
                      default="VIT",
                      help="task case")
    
    args = parser.parse_args()
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    setup_logging(args.output_dir)
    
    # department = Path(args.img_entry_ids).parent.parts
    # # print("123", department)
    # department_name = ""
    # date = ""
    # if department[-1].startswith("2025"):
    #     department_name = department[-2]
    #     date = department[-1]
    # else:
    #     department_name = department[-1].split("_2025")[0]
    #     date = f"2025{department[-1].split('_2025')[1]}"
    # remove_list = set(args.remove_list).union(set(glob.glob(f'/mnt/data-home/mobility-multimodal/data-curation/{department_name}/{date}/*_{args.task_case}.json')))
    # print("hihi:", department_name, date, set(remove_list), f'/mnt/data-home/mobility-multimodal/data-curation/{department_name}/{date}/*_{args.task_case}.json')
    if args.remove_path is None:
        remove_list = set()
    else:
        remove_list = set([args.remove_path])

    # Process data

    # print(remove_list, args.remove_list)
    process_data(
        entry_count_file=args.entry_count,
        img_entry_ids_file=args.img_entry_ids,
        metadata_file=args.metadata,
        remove_file=remove_list,
        selected_img_path_file_list=args.selected_img_path_list,
        threshold=args.threshold,
        output_dir=args.output_dir,
        num_threads=args.threads,
        batch_size=args.batch_size
    )

if __name__ == "__main__":
    main()