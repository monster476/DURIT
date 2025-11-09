import re
import torch
import argparse
import jsonlines
import numpy as np
from tqdm import tqdm
import json
import datasets
from verl.utils.reward_score.math import compute_score
from datasets import load_from_disk, load_dataset, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation import GenerationConfig

ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
INVALID_ANS = "[invalid]"

def get_answer(doc, data_source):
    if data_source in ["gsm8k-platinum", "gsm-symbolic", "gsm-symbolic-origin"]:
        return str(extract_answer_hf(doc["answer"]))
    elif data_source == "svamp":
        return str(doc["Answer"])
    elif data_source in ["gaokao", "aime24", "amc23", "math500"]:
        return str(doc["answer"])
    elif data_source == "mawps":
        return str(doc["result"])
    elif data_source == "commonsense_qa":
        return str(doc["answerKey"])
    elif data_source == "logiqa":
        answer_li = ['A', 'B', 'C', 'D']
        return str(answer_li[doc['gold'][0]])
    else:
        raise Exception("no such data...")
    # # answer = doc["extra_info"]["answer"]

def doc_to_text(doc, data_source):
    if data_source == "svamp":
        return doc['Body'] + '. ' + doc['Question'] + " Let's think step by step and output the final answer within \\boxed{}."
    elif data_source in ["gsm8k-platinum", "amc23", "mawps", "gsm-symbolic", "gsm-symbolic-origin"]:
        return doc["question"] + " Let's think step by step and output the final answer within \\boxed{}."
    elif data_source in ["gaokao", "aime24", "math500"]:
        return doc["problem"] + " Let's think step by step and output the final answer within \\boxed{}."
    elif data_source == "commonsense_qa":
        return doc['input'] + " Let's think step by step and Only output the final choice within \\boxed{}."
    elif data_source == "logiqa":
        return doc['query'][:-15] + ". Let's think step by step and Only output the final choice within \\boxed{}."
    else:
        raise Exception("no such data...")

def generate_sample(model, tokenizer, input_txt, max_new_tokens=1024):
    prompt = [
        {"role": "user", "content": input_txt},
    ]
    prompt = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids.to(model.device)
    raw_text_len = input_ids.shape[1]
    with torch.inference_mode():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            top_k=0
        )
    output_text = tokenizer.decode(outputs[0][raw_text_len:], skip_special_tokens=True)
    return output_text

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
    base_data_path = "xxx"
    test_data_path_map = {
        "gsm8k-platinum": base_data_path+"gsm8k-platinum/test.parquet",
        "math500": base_data_path+"math_500/test.jsonl",
        "gaokao": base_data_path+"GaoKaoMath/test.jsonl",
        "mawps": base_data_path+"mawps/test-00000-of-00001-5a59f3fc4b0d9c98.parquet",
        "commonsense_qa": base_data_path+"commonsense_qa/validation-00000-of-00001.parquet",
        "svamp": base_data_path+"svamp/test-00000-of-00001.parquet",
        "gsm-symbolic":base_data_path+"GSM-Symbolic/gsm_symbolic_subset.jsonl",
        "gsm-symbolic-origin":base_data_path+"GSM-Symbolic/gsm_symbolic_origin.jsonl",
        "logiqa":base_data_path+"logiqa/test-00000-of-00001.parquet",
    }
    parser = argparse.ArgumentParser(description=f"Evaluate HF-format checkpoint on data")
    parser.add_argument("--data-source", type=str, default="logiqa",
                    choices=["gaokao", "mawps", "svamp", "gsm8k-platinum", "math500", "logiqa", 
                             "commonsense_qa", "gsm-symbolic", "gsm-symbolic-origin"],
                    help="Which dataset to evaluate on")

    parser.add_argument("-c", "--checkpoint-path", type=str,
                        default="xxx",
                        help="Path to the model checkpoint")
    

    args = parser.parse_args()

    data_source = args.data_source
    output_file = f"xxx.jsonl"
    
    test_data_path = test_data_path_map[data_source]
    if test_data_path:
        if test_data_path.endswith(".parquet"):
            dataset = datasets.Dataset.from_parquet(test_data_path)
        elif test_data_path.endswith(".jsonl"):
            dataset = load_dataset("json", data_files=test_data_path, split="train")
        elif test_data_path.endswith(".json"):
            with open(test_data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            dataset = Dataset.from_list(data)
        else:
            dataset = load_from_disk(test_data_path)
    else:
        config = datasets.DownloadConfig(resume_download=True, max_retries=100)
        dataset = load_dataset(data_source, "main", download_config=config)["test"]

    print("Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_path, trust_remote_code=True, local_files_only=True)

    print("Loading model ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint_path, device_map="auto", trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16
    ).eval()

    model.generation_config = GenerationConfig.from_pretrained(
        args.checkpoint_path, trust_remote_code=True, local_files_only=True
    )
    model.generation_config.do_sample = False

    f_output = jsonlines.Writer(open(output_file, "w", encoding="utf-8"))

    acc_res = []
    print("Running evaluation...")
    for i, doc in enumerate(tqdm(dataset, desc="Evaluating", dynamic_ncols=True)):
        try:
            context = doc_to_text(doc, data_source)
            answer = get_answer(doc, data_source)
            completion = generate_sample(model, tokenizer, context)
            acc = compute_score(completion, answer)
            # acc = is_correct(completion, answer)
        except Exception as e:
            print(f"[ERROR] Sample {i} failed: {e}")
            completion = "[ERROR]"
            acc = False
        if (i + 1) % 10 == 0:
            print(f"[{i + 1}/{len(dataset)}] Current Accuracy: {np.mean(acc_res):.4f}")
        doc["completion"] = completion
        doc["acc"] = acc
        f_output.write(doc)
        acc_res.append(acc)

    final_accuracy = float(np.mean(acc_res))
    f_output.write({
        "summary": "Final Evaluation Result",
        "final_accuracy": final_accuracy
    })
    f_output.close()
    print(f"\nFinal Accuracy: {final_accuracy:.4f}")