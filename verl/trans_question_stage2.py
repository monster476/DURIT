import re
import torch
import argparse
import pandas as pd
from tqdm import tqdm
import datasets
from datasets import load_from_disk, load_dataset
from utils.reward_score.math import compute_score
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
INVALID_ANS = "[invalid]"

def generate_sample(tokenizer, input_txt, sampling_params):
    think_instruction = " Let's think step by step and output the final answer within \\boxed{}."
    prompt_content = f"{input_txt} {think_instruction}"
    prompt = [
        {"role": "user", "content": prompt_content},
    ]
    prompt = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
    outputs = llm.generate(prompt, sampling_params)
    output_li = []
    for output in outputs[0].outputs:
        output_li.append(output.text)
    return output_li

def extract_answer_hf(completion):
    match = ANS_RE.search(completion)
    if match:
        match_str = match.group(1).strip().replace(",", "")
        try:
            return eval(match_str)
        except:
            return INVALID_ANS
    else:
        return INVALID_ANS

def extract_answer(completion):
    try:
        last_number = re.findall(r"\d+", completion)[-1]
        return eval(last_number)
    except:
        return INVALID_ANS

def is_correct(completion, answer):
    gold = extract_answer_hf(answer)
    assert gold != INVALID_ANS, "No ground truth answer found in the document."
    return extract_answer(completion) == gold

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate paired data (original, translated) for alignment using GSM8K")

    parser.add_argument("-f", "--sample-input-file", type=str,
                        default="xxx/verl/codebook/data/durit2_qwen15b_data/align_data_stage1/train.parquet",
                        help="Input dataset file (HuggingFace format or .parquet)")

    # Change output file argument to specify the *output parquet file*
    parser.add_argument("-o", "--output-paired-file", type=str,
                        default="xxx/verl/codebook/data/durit2_qwen15b_data/align_data_stage2/train.parquet",
                        help="Output Parquet file for paired data (.parquet)")
    
    # Removed checkpoint argument (-c) as the main evaluation model is not used here
    parser.add_argument("-c", "--checkpoint-path", type=str,
                        default="xxx",
                        help="Path to the model checkpoint")

    args = parser.parse_args()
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
    
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_path, trust_remote_code=True, local_files_only=True)

    # 加载模型
    llm = LLM(
        model=args.checkpoint_path,
        tokenizer=args.checkpoint_path, # Explicitly pass tokenizer path
        tensor_parallel_size=1,
        trust_remote_code=True,
        max_model_len=None,
        dtype=torch.bfloat16,
        gpu_memory_utilization=0.6,
    )
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_path, trust_remote_code=True, local_files_only=True)
    sampling_params = SamplingParams(
        n=4,          # Number of output sequences to return for each prompt
        temperature=0.7,
        max_tokens=1024,
        top_k=30,
    )

    # --- Data Generation Loop ---
    paired_data_list = []
    print("Generating translated questions and creating pairs...")
    for i, doc in enumerate(tqdm(dataset, desc="Generating Pairs", dynamic_ncols=True)):
        original_question = doc["text_1"]
        trans_question = doc["text_2"]
        answer = str(extract_answer_hf(doc["extra_info"]["answer"]))
        # answer = doc["extra_info"]["answer"]
        completion = generate_sample(tokenizer, trans_question, sampling_params)
        flag = False
        for model_answer in completion:
            acc = compute_score(model_answer, answer)
            if acc == 1.0:
                paired_instance = {
                    "data_source": doc["data_source"],
                    "text_1": original_question,
                    "text_2": trans_question,
                    "model_answer": model_answer,
                    "ability": doc["ability"],
                    "reward_model": doc["reward_model"],
                    "extra_info": doc["extra_info"],
                }
                paired_data_list.append(paired_instance)
                flag = True
                break
        if flag == False:
            ori_ompletion = generate_sample(tokenizer, original_question, sampling_params)
            for model_answer in ori_ompletion:
                acc = compute_score(model_answer, answer)
                if acc == 1.0:
                    paired_instance = {
                        "data_source": doc["data_source"],
                        "text_1": original_question,
                        "text_2": original_question,
                        "model_answer": model_answer,
                        "ability": doc["ability"],
                        "reward_model": doc["reward_model"],
                        "extra_info": doc["extra_info"],
                    }
                    paired_data_list.append(paired_instance)
                    break


    if paired_data_list:
        print(f"\nConverting {len(paired_data_list)} pairs to DataFrame...")
        paired_df = pd.DataFrame(paired_data_list)
        print(f"Saving paired data to Parquet file: {args.output_paired_file}")
        paired_df.to_parquet(args.output_paired_file, index=False)
        print("Paired data generation complete.")
    else:
        print("No paired data generated (possibly due to errors or empty input dataset).")