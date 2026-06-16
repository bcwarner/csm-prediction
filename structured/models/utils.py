# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

from typing import Any, List

import torch
from torch import nn, Tensor, nn as nn


# Move to GPU recursively
def to_cuda(x, device):
    if isinstance(x, dict):
        for key in x:
            x[key] = to_cuda(x[key], device)
    elif isinstance(x, list):
        # Test if all numeric
        if all(isinstance(i, (int, float)) for i in x):
            x = torch.tensor(x).to(device)
        else:
            for i in range(len(x)):
                x[i] = to_cuda(x[i], device)
    elif isinstance(x, torch.Tensor):
        x = x.to(device)
    elif isinstance(x, bool):
        x = torch.tensor(int(x)).to(device)
    elif x is not None:
        try:
            x = torch.tensor(x).to(device)
        except:
            x = torch.tensor(torch.nan).to(device)
    else:
        x = torch.tensor(torch.nan).to(device)
    return x

def recursive_copy(x):
    if isinstance(x, dict):
        return {key: recursive_copy(x[key]) for key in x}
    elif isinstance(x, list):
        return [recursive_copy(i) for i in x]
    elif isinstance(x, torch.Tensor):
        return x.clone()
    else:
        return x

class UndersampledCrossEntropy(nn.Module):
    def __init__(self, class_count):
        self.class_count = torch.zeros(self.config.data.num_classes)
        self.class_ratio_base = torch.Tensor([len(self.valid_patients_filter.control_patients), len(self.valid_patients_filter.cohort_patients)])
        self.class_ratio = self.class_ratio_base / self.class_ratio_base.min()
        self.max_sample = self.config.model.get("max_sample", 1)
        self.class_sample_weight = self.class_ratio.copy()
        # Replace the maximal class with the max_sample
        if self.max_sample is not None:
            self.class_sample_weight[torch.argmax(self.class_sample_weight)] = self.max_sample
        self.class_sample_weight = 1 / self.class_sample_weight

        self.loss = nn.CrossEntropyLoss(
            weight=torch.tensor(self.class_sample_weight).float()
        )

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return self.loss(input, target)

    def should_skip(self, bool_value: bool) -> bool:
        if int(bool_value) == torch.argmax(self.class_count):
            return True
        else:
            self.class_count[int(bool_value)] += 1
            return False


def left_truncate(inputs, max_position_embeddings):
    if isinstance(inputs, dict):
        inputs = {k: v[-max_position_embeddings:] for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    elif isinstance(inputs, torch.Tensor):
        if inputs.dim() == 1:
            inputs = inputs[-max_position_embeddings:]
        elif inputs.dim() == 2:
            inputs = inputs[:, -max_position_embeddings:]
    return inputs


def left_truncate_right_pad(inputs, max_position_embeddings, sequence=True):
    def _trunc_or_pad(x):
        if isinstance(x, list) and isinstance(x[0], torch.Tensor):
            return x

        if x.dim() == 1:
            if x.size(-1) > max_position_embeddings:
                return x[-max_position_embeddings:]
            else:
                return torch.nn.functional.pad(x, (0, max_position_embeddings - x.size(-1)))
        elif x.dim() == 2 and not sequence: # Attention mask
            if x.size(-1) > max_position_embeddings:
                return x[-max_position_embeddings:, -max_position_embeddings:]
            else:
                return torch.nn.functional.pad(x, (0, max_position_embeddings - x.size(-1), 0, max_position_embeddings - x.size(-1)))
        elif x.dim() == 2 and sequence: # GenHPF
            if x.size(-1) > max_position_embeddings:
                return x[-max_position_embeddings:, ...]
            else:
                return torch.nn.functional.pad(x, (0, 0, 0, max_position_embeddings - x.size(0)))
        else:
            raise NotImplementedError

    if isinstance(inputs, dict):
        inputs = {
            k: torch.stack([_trunc_or_pad(x) for x in v]) for k, v in inputs.items()
        }
    elif isinstance(inputs, torch.Tensor):
        inputs = _trunc_or_pad(inputs)
    return inputs

# def left_truncate_right_pad_cat(inputs, max_position_embeddings, sequence=True):
#     def _trunc_or_pad(x: List):
#         if isinstance(x[0], torch.Tensor)
#             # Find max length
#             max_length = max([y.size(-1) for y in x])
#             # Cut to max posititon embeddings
#             x = [y[-max_position_embeddings:] for y in x]
#             # Pad right
#             x = [torch.nn.functional.pad(y, (0, 0, max_position_embeddings - y.size(-1))) for y in x]
#             return x
#         return x
#
#     if isinstance(inputs, dict):
#         inputs = {
#             k: torch.cat([_trunc_or_pad(x) for x in v]) for k, v in inputs.items()
#         }
#     return inputs


class WrapperModel(nn.Module):
    def __init__(self, config: Any, tokens: List[str] = None, ontology: Any = None, *args, **kwargs):
        super().__init__()
        self.config = config
        self.tokens = tokens
        self.ontology = ontology
        self.loss = nn.CrossEntropyLoss()

    def collate(self, batch):
        return batch

    def forward(self, batch):
        pass


class WrapperOutputs:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __contains__(self, item):
        return item in self.__dict__