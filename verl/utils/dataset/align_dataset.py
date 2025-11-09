# Copyright 2024 Bytedance Ltd. and/or its affiliates
# (License block retained)

"""
Alignment Dataset for Paired Text Inputs
- Reads raw text pairs from Parquet files.
- Applies chat template and tokenizes data on-the-fly.
- Loads all text data into memory.
"""

from typing import List, Union, Dict, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from verl.utils import hf_tokenizer
from verl.utils.fs import copy_to_local
from verl.utils.model import compute_position_id_with_mask


class AlignDataset(Dataset):
    """
    Dataset for aligning hidden states between paired text inputs.
    Reads raw text, applies chat template, tokenizes, pads/truncates.

    Arguments:
        parquet_files: Path(s) to Parquet file(s).
        tokenizer: Tokenizer instance or path.
        config: Data configuration dictionary. Expected keys:
            text1_key: Column name for the first text input (default: "text_1").
            text2_key: Column name for the second text input (default: "text_2").
            max_length: Maximum sequence length for padding/truncation.
            truncation: Truncation strategy ('left', 'right', 'error').
            # Optional: Add config for chat roles if needed
    """

    def __init__(self, parquet_files: Union[str, List[str]], tokenizer, config):
        # Get relevant config values
        self.text1_key = config.get("text1_key", "text_1")
        self.text2_key = config.get("text2_key", "text_2")
        self.answer_key = config.get("answer_key", "model_answer")
        max_length = config.get("max_length", 1024)
        truncation = config.get("truncation", "error")

        assert truncation in ["error", "left", "right"], f"Invalid truncation mode: {truncation}"
        self.truncation = truncation
        self.max_length = max_length

        if not isinstance(parquet_files, List):
            parquet_files = [parquet_files]
        self.parquet_files = parquet_files

        if isinstance(tokenizer, str):
            tokenizer = hf_tokenizer(tokenizer)
        self.tokenizer: PreTrainedTokenizer = tokenizer
        self.pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        if self.tokenizer.pad_token_id is None:
            print("Warning: Tokenizer does not have a pad_token_id set. Using 0 for padding.")
        # Ensure tokenizer has a chat template
        if self.tokenizer.chat_template is None and self.tokenizer.default_chat_template is None:
             # Fallback or raise error if no template is found
             print("Warning: Tokenizer does not have a chat_template. Using a basic user format.")
             # Or raise ValueError("Tokenizer must have a chat_template for this dataset.")


        self._download()
        self._read_files() # Reads text files

    def _download(self):
        """Downloads remote parquet files to local cache if necessary."""
        local_files = []
        for i, parquet_file in enumerate(self.parquet_files):
            local_path = copy_to_local(parquet_file, verbose=True)
            local_files.append(local_path)
        self.parquet_files = local_files

    def _read_files(self):
        """Reads text data from parquet files into lists."""
        dataframes = []
        required_cols = [self.text1_key, self.text2_key, self.answer_key]
        try:
            for parquet_file in self.parquet_files:
                df = pd.read_parquet(parquet_file)
                if not all(col in df.columns for col in required_cols):
                     missing = [col for col in required_cols if col not in df.columns]
                     raise ValueError(f"Missing required columns {missing} in {parquet_file}")
                dataframes.append(df)
            self.dataframe = pd.concat(dataframes, ignore_index=True)

            # Store texts as lists
            self.texts_1 = self.dataframe[self.text1_key].tolist()
            self.texts_2 = self.dataframe[self.text2_key].tolist()
            self.model_answer = self.dataframe[self.answer_key].tolist()
            print(f"Loaded {len(self.texts_1)} text pairs.")

        except Exception as e:
            print(f"Error reading or processing parquet files: {e}")
            raise

    def __len__(self) -> int:
        """Returns the number of data pairs."""
        return len(self.texts_1)

    def _apply_template(self, text: str) -> Tuple[List[int], List[int]]:
        """Applies chat template and tokenizes the text."""
        chat = [{"role": "user", "content": text}]
        try:
            template_str = self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False
            )
        except Exception as e:
             # Handle cases where tokenizer might lack a template
             print(f"Warning: Error applying chat template ({e}). Using raw text.")
             template_str = text # Fallback to raw text

        return template_str

    def _pad_truncate(self, input_ids, attention_mask):
        # padding to max length
        sequence_length = input_ids.shape[0]
        if sequence_length < self.max_length:
            padded_input_ids = (
                torch.ones(size=(self.max_length - sequence_length,), dtype=input_ids.dtype)
                * self.tokenizer.pad_token_id
            )
            padded_attention_mask = torch.zeros(size=(self.max_length - sequence_length,), dtype=attention_mask.dtype)

            input_ids = torch.cat((input_ids, padded_input_ids))
            attention_mask = torch.cat((attention_mask, padded_attention_mask))
        elif sequence_length > self.max_length:
            if self.truncation == "left":
                # actually, left truncation may not be reasonable
                input_ids = input_ids[-self.max_length :]
                attention_mask = attention_mask[-self.max_length :]
            elif self.truncation == "right":
                input_ids = input_ids[: self.max_length]
                attention_mask = attention_mask[: self.max_length]
            elif self.truncation == "error":
                raise NotImplementedError(f"{sequence_length=} is larger than {self.max_length=}")
            else:
                raise NotImplementedError(f"Unknown truncation method {self.truncation}")

        return input_ids, attention_mask


    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        """
        Retrieves text pair, applies template, tokenizes, pads/truncates,
        and computes position ids.
        """
        try:
            # Get raw texts
            text_1 = self.texts_1[item]
            text_2 = self.texts_2[item]
            model_answer = self.model_answer[item]
            text_1 = text_1 + " Let's think step by step and output the final answer within \\boxed{}."
            text_2 = text_2 + " Let's think step by step and output the final answer within \\boxed{}."

            # Apply template and tokenize for both texts
            prompt1_chat_str = self._apply_template(text_1)
            prompt2_chat_str = self._apply_template(text_2)
            response_chat_str = model_answer + self.tokenizer.eos_token
            
            prompt_ids_output1 = self.tokenizer(prompt1_chat_str, return_tensors="pt", add_special_tokens=False)
            prompt_ids1 = prompt_ids_output1["input_ids"][0]
            prompt_attention_mask1 = prompt_ids_output1["attention_mask"][0]
            
            prompt_ids_output2 = self.tokenizer(prompt2_chat_str, return_tensors="pt", add_special_tokens=False)
            prompt_ids2 = prompt_ids_output2["input_ids"][0]
            prompt_attention_mask2 = prompt_ids_output2["attention_mask"][0]

            response_ids_output = self.tokenizer(response_chat_str, return_tensors="pt", add_special_tokens=False)
            response_ids = response_ids_output["input_ids"][0]
            response_attention_mask = response_ids_output["attention_mask"][0]
            
            prompt1_length = prompt_ids1.shape[0]
            prompt2_length = prompt_ids2.shape[0]
            response_length = response_ids.shape[0]

            input_ids_1 = torch.cat((prompt_ids1, response_ids), dim=-1)
            attention_mask_1 = torch.cat((prompt_attention_mask1, response_attention_mask), dim=-1)
            input_ids_2 = torch.cat((prompt_ids2, response_ids), dim=-1)
            attention_mask_2 = torch.cat((prompt_attention_mask2, response_attention_mask), dim=-1)

            # Pad/Truncate both pairs independently to max_length
            input_ids_1, attention_mask_1 = self._pad_truncate(input_ids_1, attention_mask_1)
            input_ids_2, attention_mask_2 = self._pad_truncate(input_ids_2, attention_mask_2)

            # Compute position_ids based on the final attention masks
            position_ids_1 = compute_position_id_with_mask(attention_mask_1)
            position_ids_2 = compute_position_id_with_mask(attention_mask_2)
            
            loss_mask1 = attention_mask_1.clone()
            if prompt1_length > 1:
                loss_mask1[: min(prompt1_length, loss_mask1.size(0)) - 1] = 0
            loss_mask1[min(prompt1_length + response_length, loss_mask1.size(0)) - 1] = 0
            
            loss_mask2 = attention_mask_2.clone()
            if prompt2_length > 1:
                loss_mask2[: min(prompt2_length, loss_mask2.size(0)) - 1] = 0
            loss_mask2[min(prompt2_length + response_length, loss_mask2.size(0)) - 1] = 0

            # Return dictionary matching the expected keys for the training loop
            return {
                "input_ids_1": input_ids_1,
                "attention_mask_1": attention_mask_1,
                "position_ids_1": position_ids_1,
                "loss_mask1": loss_mask1,
                "input_ids_2": input_ids_2,
                "attention_mask_2": attention_mask_2,
                "position_ids_2": position_ids_2,
                "loss_mask2": loss_mask2,
            }
        except Exception as e:
            print(f"Error processing item {item}: {e}")
            raise # Re-raise the exception