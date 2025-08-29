#! /bin/bash

# usage example: bash metaclip_pipeline.sh /mnt/data-home/mobility-multimodal/data-curation/Sports_Development/20250109/Sports_Development_20250109_llava-onevision-0.5b-full.json

# INPUT_FOLDER=${1%/}
INPUT_FILE=${1}
TASK_CASE=${2}

TEMP=${INPUT_FILE%/*}
echo $TEMP
DATE=${TEMP##*/}
TEMP=${TEMP%/*}
DEPARTMENT=${TEMP##*/}
JSON_FILE="${INPUT_FILE}"
OUTPUT_FOLDER="/mnt/data-home/chungan/MetaCLIP/${DEPARTMENT}_${DATE}"

MOBILITY_MULTIMODEL_PATH="/mnt/data-home/mobility-multimodal/data-curation/${DEPARTMENT}/${DATE}"

# OUTPUT_FOLDER="/mnt/data-home/chungan/MetaCLIP/Linker_Vision_Data_V3_20250408"
# DATE="20250506"
# DEPARTMENT="Linker"
echo $JSON_FILE
echo $OUTPUT_FOLDER

CUDA_VISIBLE_DEVICES=1 python3 00_generate_img_entry_ids_pair_dev.py --img_text_pair_file $JSON_FILE --output_folder $OUTPUT_FOLDER

IMG_ENTRY_IDS_FILE="${OUTPUT_FOLDER}/${DEPARTMENT}_${DATE}_img_entry_ids.json"

CUDA_VISIBLE_DEVICES=1 python3 01_generate_entry_count_json_gpu.py --input_file $IMG_ENTRY_IDS_FILE --output_folder $OUTPUT_FOLDER

ENTRY_COUNT_FILE="${OUTPUT_FOLDER}/${DEPARTMENT}_${DATE}_entry_count.json"

# mkdir -p $MOBILITY_MULTIMODEL_PATH
# cp $IMG_ENTRY_IDS_FILE $MOBILITY_MULTIMODEL_PATH
# cp $ENTRY_COUNT_FILE $MOBILITY_MULTIMODEL_PATH

# CUDA_VISIBLE_DEVICES=1 python3 03_sampling_gpu.py --img-entry-ids $IMG_ENTRY_IDS_FILE --entry-count $ENTRY_COUNT_FILE --output-dir $OUTPUT_FOLDER --task-case $TASK_CASE