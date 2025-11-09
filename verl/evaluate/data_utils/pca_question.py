import pandas as pd
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from transformers import AutoModelForCausalLM, AutoTokenizer

parquet_path = "xxx/test.parquet"
checkpoint_path = "xxx"

df = pd.read_parquet(parquet_path)
text1_list = df["text_1"].tolist()
text2_list = df["text_2"].tolist()

tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint_path, device_map="auto", trust_remote_code=True, local_files_only=True,
    torch_dtype=torch.bfloat16
).eval()

@torch.no_grad()
def extract_features(texts):
    features = []
    for i in range(len(texts)):
        tokens = tokenizer(texts[i], return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
        outputs = model(**tokens, output_hidden_states=True)
        last_hidden = outputs.hidden_states[-1]  # [B, L, H]
        mask = tokens.attention_mask.unsqueeze(-1)
        pooled = (last_hidden * mask).sum(1) / mask.sum(1)
        features.append(pooled.cpu().to(torch.float32).numpy())
    return np.vstack(features)

print("Extracting last_hidden features...")
feat_hid_1 = extract_features(text1_list)
feat_hid_2 = extract_features(text2_list)

def compute_pca(feat1, feat2, n_components=2):
    all_feat = np.concatenate([feat1, feat2], axis=0)
    pca = PCA(n_components=n_components, random_state=42)
    proj = pca.fit_transform(all_feat)
    return proj[:len(feat1)], proj[len(feat1):]

pca_hid_1, pca_hid_2 = compute_pca(feat_hid_1, feat_hid_2)

def plot_pca(pca_hid_1, pca_hid_2, title, filename):
    plt.figure(figsize=(6, 5))
    plt.scatter(pca_hid_1[:, 0], pca_hid_1[:, 1], label="Original", alpha=0.6, s=12, c="tab:orange")
    plt.scatter(pca_hid_2[:, 0], pca_hid_2[:, 1], label="Translated", alpha=0.6, s=12, c="tab:blue")
    plt.legend(fontsize=10)
    plt.title(title, fontsize=14)
    plt.xticks([]); plt.yticks([])
    plt.tight_layout()
    plt.savefig(filename, dpi=300, format='pdf')
    plt.close()

plot_pca(pca_hid_1, pca_hid_2, "PCA: Last Hidden Layer Avg", "xxx/verl/codebook/fig/pca_last_hidden_avg.pdf")

def compute_avg_knn_distance(features, k=5):
    dists = pairwise_distances(features)
    np.fill_diagonal(dists, np.inf)
    knn_dists = np.sort(dists, axis=1)[:, :k]
    return np.mean(knn_dists)

print("Average kNN Distance (k=5):")
print(f"[LastHidden]  Original: {compute_avg_knn_distance(feat_hid_1):.4f} | Translated: {compute_avg_knn_distance(feat_hid_2):.4f}")