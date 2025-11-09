import os
import torch
import pandas as pd
from tqdm import tqdm
import torch.nn.functional as F
import datasets
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.cluster import KMeans

# --- Constants ---
key_start_id = 151665 #128256
codebook_size = 32
n_clusters = 32
t_checkpoint_path = "xxx"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_file = "xxx/train.parquet"
test_file = "xxx/test.parquet"
train_output = "xxx/train_new.parquet"
test_output = "xxx/test_new.parquet"

# --- Load tokenizer and model ---
def load_model_and_tokenizer():
    model = AutoModelForCausalLM.from_pretrained(
        t_checkpoint_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(
        t_checkpoint_path,
        trust_remote_code=True
    )
    model.eval()
    return model, tokenizer

# --- Compute text representation using hidden states ---
@torch.no_grad()
def compute_hidden_embedding(text, model, tokenizer):
    tokens = tokenizer(text, return_tensors="pt", add_special_tokens=True).to(device)
    outputs = model(**tokens, output_hidden_states=True)
    last_hidden_state = outputs.hidden_states[-1]
    emb = last_hidden_state.mean(dim=1).squeeze(0)  # mean pooling
    return emb.detach().cpu()

# --- Compute embeddings for dataset ---
def compute_dataset_embeddings(dataset, model, tokenizer):
    embeddings = []
    for doc in tqdm(dataset, desc="Computing embeddings"):
        question = doc["extra_info"]["question"]
        answer = doc["extra_info"]["answer"]
        qa_text = question.strip() + " " + answer.strip()
        emb = compute_hidden_embedding(qa_text, model, tokenizer)
        embeddings.append(emb)
    return torch.stack(embeddings).float().cpu().numpy()

# --- Add cluster IDs to dataset ---
def assign_cluster_ids(dataset, cluster_ids):
    output_data = []
    for doc, cluster_id in zip(dataset, cluster_ids):
        doc = dict(doc)
        doc["extra_info"] = dict(doc["extra_info"])
        doc["extra_info"]["cluster_id"] = int(cluster_id) + key_start_id + codebook_size
        output_data.append(doc)
    return output_data

# --- Main ---
if __name__ == "__main__":
    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer()

    print(f"Loading training dataset from {train_file}")
    train_data = datasets.Dataset.from_parquet(train_file) if train_file.endswith(".parquet") else load_from_disk(train_file)
    print(f"Loading testing dataset from {test_file}")
    test_data = datasets.Dataset.from_parquet(test_file) if test_file.endswith(".parquet") else load_from_disk(test_file)

    from datasets import concatenate_datasets

    print(f"Train size: {len(train_data)}, Test size: {len(test_data)}")
    merged_data = concatenate_datasets([train_data, test_data])

    print("Computing embeddings for all data...")
    embeddings = compute_dataset_embeddings(merged_data, model, tokenizer)

    print(f"Clustering all data into {n_clusters} clusters...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_ids = kmeans.fit_predict(embeddings)

    print("Assigning cluster ids to data...")
    clustered_data = assign_cluster_ids(merged_data, cluster_ids)

    print("Splitting clustered data into train and test...")
    train_clustered = clustered_data[:len(train_data)]
    test_clustered = clustered_data[len(train_data):]

    print(f"Saving clustered training data to {train_output}")
    os.makedirs(os.path.dirname(train_output), exist_ok=True)
    pd.DataFrame(train_clustered).to_parquet(train_output, index=False)

    print(f"Saving clustered testing data to {test_output}")
    os.makedirs(os.path.dirname(test_output), exist_ok=True)
    pd.DataFrame(test_clustered).to_parquet(test_output, index=False)

    print("Done.")