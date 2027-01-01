import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        # 1. Build vocabulary: collect all unique words, sort them, assign integer IDs starting at 1
        # 2. Encode each sentence by replacing words with their IDs
        # 3. Combine positive + negative into one list of tensors
        # 4. Pad shorter sequences with 0s using nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        vocab = positive + negative
        vocab = " ".join(vocab)
        vocab = set(vocab.split(" "))
        vocab = sorted(vocab)
        vocab_rank = {v: i+1 for i,v in enumerate(vocab)}

        tokenize = lambda sent: torch.tensor([vocab_rank[token] for token in sent.split()], dtype=torch.float)
        
        pos_tensors = [tokenize(sent) for sent in positive]
        neg_tensors = [tokenize(sent) for sent in negative]

        all_tensors = pos_tensors + neg_tensors

        return nn.utils.rnn.pad_sequence(all_tensors, batch_first=True)