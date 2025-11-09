
from transformers import AutoTokenizer, AutoModelForCausalLM

local_path = "xxx"
save_path = "xxx"

tokenizer = AutoTokenizer.from_pretrained(local_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(local_path, trust_remote_code=True)

codebook_size = 32
codebook_key_tokens = [f"<|template_key:{i:03}|>" for i in range(codebook_size)]
tokenizer.add_special_tokens({"additional_special_tokens": codebook_key_tokens})

codebook_value_tokens = [f"<|template_value:{i:03}|>" for i in range(codebook_size)]
tokenizer.add_special_tokens({"additional_special_tokens": codebook_value_tokens})

model.resize_token_embeddings(len(tokenizer))

tokenizer.save_pretrained(save_path)
model.save_pretrained(save_path, safe_serialization=True)