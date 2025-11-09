import re
import torch
import argparse
import pandas as pd
from tqdm import tqdm
import datasets
from datasets import load_from_disk, load_dataset
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
import os 
ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
INVALID_ANS = "[invalid]"

# codebook parameters
key_start_id = 151665
codebook_size = 32
template_key_ids = torch.arange(key_start_id, key_start_id + codebook_size, dtype=torch.long)
template_value_ids = torch.arange(key_start_id + codebook_size, key_start_id + 2*codebook_size, dtype=torch.long)

# --- Translation Model Loading ---
t_checkpoint_path = "xxx"


t_model = LLM(
    model=t_checkpoint_path,
    tokenizer=t_checkpoint_path, # Explicitly pass tokenizer path
    tensor_parallel_size=1,
    trust_remote_code=True,
    max_model_len=None,
    dtype=torch.bfloat16,
    gpu_memory_utilization=0.6,
)

t_tokenizer = AutoTokenizer.from_pretrained(t_checkpoint_path, trust_remote_code=True, local_files_only=True)
sampling_params = SamplingParams(
        n=1,          # Number of output sequences to return for each prompt
        temperature=0.0,
        max_tokens=1024,
        top_k=1,
    )

def add_template_token(vllm_inputs, cluster_id):
    vllm_inputs[0]["prompt_token_ids"].append(int(cluster_id))
    return vllm_inputs

# --- Translation Function ---
def translate_question(doc, cluster_id):
    """
    Uses the t_model to rephrase the question in the doc.
    Returns the translated/rephrased question string.
    """
    original_question_text = doc["extra_info"]["question"]
    rephrasing_instruction = "You are a professional exam editor. Your task is to rephrase exam questions to make them clearer and easier to understand without changing their meaning. Focus only on improving clarity, conciseness, and consistency in phrasing. Do not solve the question, do not explain it, and do not suggest or imply any answers. You may simplify wording and remove unnecessary background information, but you must retain all details, conditions, and context necessary to solve the problem. Output only the rewritten question as a single clear paragraph."

    t_prompt_content = f"{rephrasing_instruction} {original_question_text}"

    # Apply chat template for the translation model
    t_chat_prompt = [
        {"role": "user", "content": t_prompt_content},
    ]
    t_formatted_prompt = t_tokenizer.apply_chat_template(t_chat_prompt, add_generation_prompt=True, tokenize=False)
    input_ids = t_tokenizer(t_formatted_prompt, add_special_tokens=False)["input_ids"]
    vllm_inputs = [{"prompt_token_ids": input_ids}]
    vllm_inputs = add_template_token(vllm_inputs, cluster_id)

    outputs = t_model.generate(vllm_inputs, sampling_params)
    return outputs[0].outputs[0].text


if __name__ == "__main__":
    add_template = True
    parser = argparse.ArgumentParser(description="Generate paired data (original, translated) for alignment using GSM8K")

    # Keep argument for input dataset
    parser.add_argument("-f", "--sample-input-file", type=str,
                        default="xxx/train.parquet",
                        help="Input dataset file (HuggingFace format or .parquet)")

    # Change output file argument to specify the *output parquet file*
    parser.add_argument("-o", "--output-paired-file", type=str,
                        default="xxx/align_data_stage1/train.parquet",
                        help="Output Parquet file for paired data (.parquet)")

    args = parser.parse_args()
    # Ensure output directory exists
    output_dir = os.path.dirname(args.output_paired_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    # --- Load Input Data ---
    print(f"Loading input dataset from: {args.sample_input_file}")
    if args.sample_input_file:
        if args.sample_input_file.endswith(".parquet"):
            dataset = datasets.Dataset.from_parquet(args.sample_input_file)
        else:
            # Assuming it's a directory path for load_from_disk
            dataset = load_from_disk(args.sample_input_file)
    else:
        # Fallback to loading from HF datasets hub
        print("No input file specified, loading gsm8k/main 'test' split from Hub.")
        config = datasets.DownloadConfig(resume_download=True, max_retries=100)
        dataset = load_dataset("gsm8k", "main", download_config=config)["test"]

    # --- Data Generation Loop ---
    paired_data_list = []
    print("Generating translated questions and creating pairs...")
    for i, doc in enumerate(tqdm(dataset, desc="Generating Pairs", dynamic_ncols=True)):
        try:
            original_question = doc["extra_info"]["question"]
            cluster_id = doc["extra_info"]["cluster_id"]
            translated_question = translate_question(doc, cluster_id)
            paired_instance = {
                "data_source": doc["data_source"],
                "text_1": original_question,
                "text_2": translated_question,
                "ability": doc["ability"],
                "reward_model": doc["reward_model"],
                "extra_info": doc["extra_info"],
            }    
            paired_data_list.append(paired_instance)

        except Exception as e:
            print(f"\n[ERROR] Processing sample {i} failed: {e}")
            print(f"Original Doc: {doc}")
            # Decide how to handle errors: skip or add placeholder? Skipping for now.
            continue

    # --- Save Paired Data to Parquet ---
    if paired_data_list:
        print(f"\nConverting {len(paired_data_list)} pairs to DataFrame...")
        paired_df = pd.DataFrame(paired_data_list)
        print(f"Saving paired data to Parquet file: {args.output_paired_file}")
        paired_df.to_parquet(args.output_paired_file, index=False)
        print("Paired data generation complete.")
    else:
        print("No paired data generated (possibly due to errors or empty input dataset).")