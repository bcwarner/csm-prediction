# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

import re
import sys
from collections import defaultdict
from typing import Optional, Tuple, Dict, List

import polars
import rootutils
from xlsxwriter import Workbook

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

from captum.attr import IntegratedGradients, InterpretableInput, FeaturePermutation, FeatureAblation, \
    LLMGradientAttribution, LayerIntegratedGradients, TextTokenInput
from torch import Tensor


import hydra
from omegaconf import DictConfig, OmegaConf
import os
import torch

import pyarrow as pa
import pyarrow.parquet as pq
import pickle

import captum

from structured.models.utils import recursive_copy
from structured.data import MEDSDataModule
from structured.models.nlp_models import *
from structured.models.femr_models import *
from structured.models.pyhealth_models import *
from structured.models.combined_models import *

@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig):
    # Turn on Ampere stuff
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        # Print warning
        print("Not using TF32 ops.")

    checkpoint = config.checkpoint
    # Load the associated config
    if os.path.exists(os.path.join(config.paths.checkpoints, checkpoint.replace(".ckpt", "_config.yaml"))):
        with open(os.path.join(config.paths.checkpoints, checkpoint.replace(".ckpt", "_config.yaml")), "r") as f:
            checkpoint_config = OmegaConf.load(f)
    else:
        checkpoint_config = config
        # TODO: Make this raise an error

    # Overwrite the path portions of the config
    checkpoint_config.paths = config.paths
    checkpoint_config.sql = config.sql

    data_module = MEDSDataModule(checkpoint_config)
    data_module.prepare_data()

    lm = eval(checkpoint_config.model.lightning_module)

    model = lm.load_from_checkpoint(os.path.join(config.paths.checkpoints, checkpoint), config=checkpoint_config, weights_only=False)

    debug = config.debug

    interpret_model(checkpoint, checkpoint_config, config, data_module, debug, model)

class FEMRInterpretableInput(InterpretableInput):
    def __init__(self, batch, collator):
        self.batch = batch
        self.collator = collator

        self.inp_dict = collator([batch])
        self.itp_tensor = self.inp_dict["batch"]["transformer"]["input_ids"]
        self.itp_mask = None
        self.unk_token = 0

    def to_model_input(self, perturbed_tensor: Optional[Tensor] = None) -> Any:
        if perturbed_tensor is None:
            return self.inp_dict

        perturb_mask = perturbed_tensor != 1
        perturb_inp = recursive_copy(self.inp_dict)
        perturb_inp["batch"]["transformer"]["input_ids"] = perturb_inp["batch"]["transformer"]["input_ids"].masked_fill(perturb_mask, self.unk_token)
        return perturb_inp

    def to_tensor(self) -> Tensor:
        return torch.ones_like(self.itp_tensor)

    def format_attr(self, itp_attr: Tensor) -> Tensor:
        return itp_attr

def dict_flatten(dict_):
    for k, v in dict_.items():
        if isinstance(v, dict):
            for k2, v2 in dict_flatten(v):
                yield k + "." + k2, v2
        else:
            yield k, v

def dict_unflatten(keys, values):
    out_dict = {}
    for k, v in zip(keys, values):
        keys_ = k.split(".")
        d = out_dict
        for key in keys_[:-1]:
            if key not in d:
                d[key] = {}
            d = d[key]
        d[keys_[-1]] = v
    return out_dict

class FEMRModelInterpreter:
    def __init__(self, config):
        self.forward_func = None
        self.keys = None
        self.interpreter = None
        self.token_idx = -1
        with open(config.paths.omop_ontology, "rb") as f:
            self.ontology = pickle.load(f)

        code_match_order = config.sql.export.code_match_order
        tokens = ["EOS"]
        for tlist in os.listdir(config.paths.selected_vocab):
            if ".pkl" in tlist:
                continue
            with open(os.path.join(config.paths.selected_vocab, tlist), "r") as f:
                raw_tokens = [f"{tlist}/{line.strip()}" for line in f.readlines()]
                if tlist not in code_match_order:
                    for token in raw_tokens:
                        parents = self.ontology.get_parents(token)
                        if len(parents) == 0:
                            continue
                        # Find the first parent with a valid code
                        for parent in parents:
                            if parent.split("/")[0] in code_match_order:
                                tokens.append(parent)
                                continue
                        # Find the first valid child.
                        new_codes = [x for x in self.ontology.get_children(next(iter(parents))) if
                                     x.split("/")[0] in code_match_order]
                        if len(new_codes) == 0:
                            continue
                        # Find the next child that is a descendant of the target vocab
                        tokens.append(new_codes[0])
                else:
                    tokens.extend(raw_tokens)
            self.tokens = set(tokens)
        self.save_individual_results = config.get("save_individual_results", False)


    @staticmethod
    def femr_forward_func(model, keys):
        def femr_forward(inputs, *other_inputs):
            inputs_joined = [inputs]
            inputs_joined.extend(*other_inputs)
            inputs = dict_unflatten(keys, inputs_joined)
            return model.forward(inputs)
        return femr_forward

    def attribute(self, model, batch):
        if self.save_individual_results:
            seen_codes = set(batch["patient"]["code"].to_list())
            # Skip if not one of the codes is included
            if len(seen_codes.intersection(self.tokens)) < 7:
                return None, None, None

        inputs, labels = model.collate([batch])
        if inputs is None:
            return None, None, None

        if self.interpreter is None:
            f_ = [x for x in dict_flatten(inputs)]
            self.keys, _ = zip(*f_)
            self.keys = list(self.keys)
            self.token_idx = self.keys.index("batch.transformer.tokens")
            self.keys.insert(0, self.keys.pop(self.token_idx))

            forward_func = FEMRModelInterpreter.femr_forward_func(model, self.keys)
            self.interpreter = FeatureAblation(forward_func)


        _, flat_inputs = zip(*[x for x in dict_flatten(inputs)])
        flat_inputs = list(flat_inputs)

        main_input = flat_inputs.pop(self.token_idx)
                # Flat inputs, but order seen
        main_input_map = {x.item(): idx for idx, x in enumerate(set(main_input.squeeze(0)))}
        main_input_mask = torch.Tensor([main_input_map[x.item()] for x in main_input.squeeze(0)]).long().unsqueeze(0).to(main_input.device)

        other_inputs = flat_inputs # Already popped
        attributions = self.interpreter.attribute(main_input, additional_forward_args=other_inputs, show_progress=False, feature_mask=main_input_mask).T # token => class attributions
        # Iterate through each token result and map to the corresponding code
        patient_results = defaultdict(list)
        temporal_results = []
        for idx, code in enumerate(main_input.squeeze(0)):
            vcode = model.tokenizer.dictionary["vocab"][code.item()]["code_string"]
            logits = attributions[idx].cpu().squeeze(0)
            patient_results[vcode].append(logits)
            temporal_results.append({
                "code": vcode,
                "desc": self.ontology.get_description(vcode),
                **{f"attribution_{i}": l.item() for i, l in enumerate(logits)},
                "clinically_relevant": vcode in self.tokens,
                "position": idx,
            })

        return patient_results, labels, temporal_results

class LMModelInterpreter:
    def __init__(self, model):
        #self.attr_method = LayerIntegratedGradients(model, model.hf_model.embed_tokens)
        self.interpreter = None
        self.sentence_segment_model = wtpsplit.SaT("sat-1l-sm")
        self.sentence_segment_model.to("cuda")

    @staticmethod
    def forward_func(model):
        def forward(inputs):
            in_dict = {
                "input_ids": inputs,
                "attention_mask": (inputs != 1).float()
            }
            return model.forward(None, in_dict)
        return forward

    def attribute(self, model, batch) -> Tuple:
        col_batch, labels, transformer_tokens = model.collate([batch])
        if isinstance(transformer_tokens, list) and len(transformer_tokens) == 0:
            return None, None, None
        if isinstance(transformer_tokens, dict) and transformer_tokens["input_ids"].size(1) == 0:
            return None, None, None

        if self.interpreter is None:
            f_ = [x for x in dict_flatten(transformer_tokens[0])]
            self.keys, _ = zip(*f_)
            self.keys = list(self.keys)
            self.token_idx = self.keys.index("input_ids")
            self.keys.insert(0, self.keys.pop(self.token_idx))

            forward_func = LMModelInterpreter.forward_func(model)
            self.interpreter = FeatureAblation(forward_func)

        _, flat_inputs = zip(*[x for x in dict_flatten(transformer_tokens[0])])
        flat_inputs = list(flat_inputs)

        main_input = flat_inputs.pop(self.token_idx)
        token_ids = transformer_tokens[0]["input_ids"].squeeze(0).tolist()
        str_tokens = model.hf_tokenizer.convert_ids_to_tokens(transformer_tokens[0]["input_ids"].squeeze(0).tolist())
        # Cumsum of </w> tokens
        main_input_map = {}
        word_ct = 0
        current_word_tokens = []
        words = []
        for idx, val in enumerate(str_tokens):
            main_input_map[idx] = word_ct
            current_word_tokens.append(token_ids[idx])
            if "." in val:
                word_ct += 1
                words.append(model.hf_tokenizer.decode(current_word_tokens))
                current_word_tokens = []

        # Split the text into sentences using WtP
        # Tokenize each individual sentence
        # Use the length of each sentence to determine word boundaries
        # text = self.sentence_segment_model.split(model.hf_tokenizer.decode(token_ids))
        # sentence_token_count = 0
        # for sentence in text:
        #     sentence_tokens = model.hf_tokenizer.encode(sentence, add_special_tokens=False)
        #     for idx in range(len(sentence_tokens)):
        #         main_input_map[idx + sentence_token_count] = word_ct
        #     sentence_token_count += len(sentence_tokens)
        #     word_ct += 1
        #     words.append(sentence)

        if len(current_word_tokens) > 0:
            words.append(model.hf_tokenizer.decode(current_word_tokens))

        main_input_mask = torch.Tensor(list(main_input_map.values())).long().unsqueeze(
            0).to(main_input.device)
        attributions = self.interpreter.attribute(main_input, other_inputs=(None,), feature_mask=main_input_mask).T # token => class attributions

        patient_results = defaultdict(list)
        # Iterate through each token result and map to the corresponding code
        seen_words = set()
        temporal_results = []
        for idx, word in main_input_map.items():
            if word in seen_words:
                continue
            seen_words.add(word)
            word_str = words[main_input_map[idx]]
            # Strip off special tokens
            special_regex = re.compile(r"(<.*?>)")
            word_str = re.sub(special_regex, " ", word_str)
            word_str = word_str.strip() #.lower()
            logits = attributions[idx].cpu().squeeze(0)

            patient_results[word_str].append(attributions[idx].cpu().squeeze(0))
            temporal_results.append(
                {
                    "code": None,
                    "desc": word_str,
                    **{f"attribution_{i}": l.item() for i, l in enumerate(logits)},
                    "clinically_relevant": None,
                    "position": idx,
                }
            )

        return patient_results, labels, temporal_results

class CombinedModelInterpreter:
    def __init__(self, config):
        #self.attr_method = LayerIntegratedGradients(model, model.hf_model.embed_tokens)
        self.interpreter = None
        with open(config.paths.omop_ontology, "rb") as f:
            self.ontology = pickle.load(f)
        self.sentence_segment_model = wtpsplit.SaT("sat-1l-sm")
        self.sentence_segment_model.to("cuda")


    @staticmethod
    def forward_func(model, keys):
        def forward(femr_tokens, lm_tokens, *other_inputs):
            inputs_joined = [femr_tokens]
            inputs_joined.extend(*other_inputs)
            col_batch = dict_unflatten(keys, inputs_joined)

            in_dict = {
                "input_ids": lm_tokens,
                "attention_mask": (lm_tokens != 1).float()
            }
            return model.forward(col_batch, in_dict)
        return forward

    def attribute(self, model, batch) -> Tuple:
        col_batch, labels, transformer_tokens = model.collate([batch])
        if isinstance(transformer_tokens, list) and len(transformer_tokens) == 0:
            return None, None, None
        if isinstance(transformer_tokens, dict) and transformer_tokens["input_ids"].size(1) == 0:
            return None, None, None

        if self.interpreter is None:
            f_ = [x for x in dict_flatten(col_batch)]
            self.femr_keys, _ = zip(*f_)
            self.femr_keys = list(self.femr_keys)
            self.token_idx = self.femr_keys.index("batch.transformer.tokens")
            self.femr_keys.insert(0, self.femr_keys.pop(self.token_idx))

            forward_func = CombinedModelInterpreter.forward_func(model, self.femr_keys)
            self.interpreter = FeatureAblation(forward_func)


        _, femr_flat_inputs = zip(*[x for x in dict_flatten(col_batch)])
        femr_flat_inputs = list(femr_flat_inputs)

        femr_main_input = femr_flat_inputs.pop(self.token_idx)
                # Flat inputs, but order seen
        femr_main_input_map = {x.item(): idx for idx, x in enumerate(set(femr_main_input.squeeze(0)))}
        femr_main_input_mask = torch.Tensor([femr_main_input_map[x.item()] for x in femr_main_input.squeeze(0)]).long().unsqueeze(0).to(femr_main_input.device)

        _, lm_flat_inputs = zip(*[x for x in dict_flatten(transformer_tokens[0])])
        lm_flat_inputs = list(lm_flat_inputs)

        lm_main_input = lm_flat_inputs.pop(0) # input_ids
        token_ids = transformer_tokens[0]["input_ids"].squeeze(0).tolist()
        str_tokens = model.hf_tokenizer.convert_ids_to_tokens(token_ids)
        # Cumsum of </w> tokens
        main_input_map = {}
        word_ct = 0
        current_word_tokens = []
        words = []
        for idx, val in enumerate(str_tokens):
            main_input_map[idx] = word_ct
            current_word_tokens.append(token_ids[idx])
            if "." in val:
                word_ct += 1
                words.append(model.hf_tokenizer.decode(current_word_tokens))
                current_word_tokens = []

        # Split the text into sentences using WtP
        # Tokenize each individual sentence
        # Use the length of each sentence to determine word boundaries
        # text = self.sentence_segment_model.split(model.hf_tokenizer.decode(token_ids))
        # sentence_token_count = 0
        # for sentence in text:
        #     sentence_tokens = model.hf_tokenizer.encode(sentence, add_special_tokens=False)
        #     for idx in range(len(sentence_tokens)):
        #         main_input_map[idx + sentence_token_count] = word_ct
        #     sentence_token_count += len(sentence_tokens)
        #     word_ct += 1
        #     words.append(sentence)

        if len(current_word_tokens) > 0:
            words.append(model.hf_tokenizer.decode(current_word_tokens))

        lm_main_input_mask = torch.Tensor(list(main_input_map.values())).long().unsqueeze(
            0).to(lm_main_input.device)

        femr_attributions, lm_attributions = self.interpreter.attribute((femr_main_input, lm_main_input), additional_forward_args=femr_flat_inputs, feature_mask=(femr_main_input_mask, lm_main_input_mask)) # token => class attributions
        femr_attributions = femr_attributions.T
        lm_attributions = lm_attributions.T


        patient_results = defaultdict(list)
        # Iterate through each token result and map to the corresponding code
        seen_words = set()
        temporal_results = []
        for idx, word in main_input_map.items():
            if word in seen_words:
                continue
            seen_words.add(word)
            word_str = words[main_input_map[idx]]
            # Strip off special tokens
            special_regex = re.compile(r"(<.*?>)")
            word_str = re.sub(special_regex, " ", word_str)
            word_str = word_str.strip() #.lower()

            logits = lm_attributions[idx].cpu().squeeze(0)
            patient_results[word_str].append(logits)
            temporal_results.append({
                "code": "Note",
                 "desc": word_str,
                 **{f"attribution_{i}": l.item() for i, l in enumerate(logits)},
                 "position": idx
            })

        for idx, code in enumerate(femr_main_input.squeeze(0)):
            vcode = model.tokenizer.dictionary["vocab"][code.item()]["code_string"]
            logits = femr_attributions[idx].cpu().squeeze(0)
            patient_results[vcode].append(logits)
            temporal_results.append({
                "code": vcode,
                "desc": self.ontology.get_description(vcode),
                **{f"attribution_{i}": l.item() for i, l in enumerate(logits)},
                # "clinically_relevant": vcode in self.tokens,
                "position": idx,
            })

        return patient_results, labels, temporal_results

def interpret_model(checkpoint, checkpoint_config, config, data_module, debug, model):
    model.to("cuda")

    # Evaluate on test set

    attributions_by_code = [] # code => avg attributions
    results = defaultdict(lambda: defaultdict(list)) # code => label => attributions
    results_order = defaultdict(lambda: defaultdict(list)) # code => label => order
    interpreter = None
    if isinstance(model, CombinedLightningModule):
        interpreter = CombinedModelInterpreter(config)
    elif isinstance(model, NotesConcatLightningModule):
        interpreter = LMModelInterpreter(model)
    elif isinstance(model, FEMRLightningModule):
        interpreter = FEMRModelInterpreter(config)

    batches_seen = 0
    save_individual_results = config.get("save_individual_results", False)
    individual_attributions = {}
    labels_seen = defaultdict(int)
    label_max = 100

    best_model_missed = config.get("best_model_missed", False)
    best_model_missed_set = None
    if best_model_missed:
        best_model_missed_set = pickle.load(open(os.path.join(config.paths.plots_notes, "best_model_missed.pkl"), "rb"))

    for batch, in tqdm.tqdm(data_module.test_dataloader(), smoothing=0.2):
        # Interpret
        batches_seen += 1
        if best_model_missed_set is not None:
            if batch["label"]["subject_id"] not in best_model_missed_set["all"]:
                continue

        if save_individual_results and labels_seen[batch["label"]["boolean_value"]] >= label_max:
            continue

        patient_results, labels, temporal_results = interpreter.attribute(model, batch)
        if patient_results is None:
            continue
        if save_individual_results:
            individual_attributions[(labels["subject_id"], labels["boolean_value"].item())] = temporal_results
            labels_seen[labels["boolean_value"].item()] += 1
        if best_model_missed_set is not None:
            missed_type = ""
            if labels["subject_id"] in best_model_missed_set["ehr_missed_ids"]:
                missed_type = "EHR Missed"
            elif labels["subject_id"] in best_model_missed_set["notes_missed_ids"]:
                missed_type = "Notes Missed"
            elif labels["subject_id"] in best_model_missed_set["both_missed"]:
                missed_type = "Both Missed"
            individual_attributions[(labels["subject_id"], missed_type)] = temporal_results

        # Average the attributions for each code, so count is by # of patients with it
        for code, attrs in patient_results.items():
            attributions = torch.stack(attrs)#["attr"])
            attributions_mean = attributions.mean(dim=0).numpy()
            label_bool = labels["boolean_value"].bool().item()
            results[code][label_bool].append(attributions_mean)
            # if "order" in attrs:
            #     results_order[code][label_bool].append(torch.stack(attrs["order"]).mean(dim=0).numpy())
        # last_seen_label = labels["boolean_value"]
        if debug and len(results) > 100:
            break
        if config.get("interpret_max", None) is not None and batches_seen > config.interpret_max:
            break
        if save_individual_results and min(labels_seen) >= label_max:
            break

    if save_individual_results or best_model_missed_set:
        # Make directory
        output_wb_suffix = "_individual_attributions" if not best_model_missed_set else "_missed_attributions"
        output_wb = os.path.join(config.paths.results, checkpoint.replace(".ckpt", f"{output_wb_suffix}.xlsx"))
        # Convert individual attributions to DFs
        labels_seen = defaultdict(int)
        with Workbook(output_wb) as wb:
            for (patient_id, label), ia in individual_attributions.items():
                if labels_seen[label] >= label_max:
                    continue
                labels_seen[label] += 1
                df = polars.DataFrame(ia)
                df.write_excel(
                    workbook=wb,
                    worksheet=f"{label} ({patient_id})"[:31]
                )
        sys.exit(0)

    # Postprocess
    for code, attrs in results.items():
        attributions = torch.cat([torch.Tensor(attrs[True]), torch.Tensor(attrs[False])])
        attributions_mean = attributions.mean(dim=0).numpy()
        attributions_std = attributions.std(dim=0).numpy()
        attributions_by_code.append({
            "code": code,
            "n+": len(attrs[True]),
            "n-": len(attrs[False]),
            **{f"attrib_{i}_mean": attributions_mean[i] for i in range(attributions_mean.shape[0])},
            **{f"attrib_{i}_std": attributions_std[i] for i in range(attributions_std.shape[0])},
        })

    # Save results
    model_name = checkpoint_config.model.get("model_name_nice", checkpoint_config.model.get("pretrained_model_name", None))
    metadata = {
        "model": model_name,
        "checkpoint": checkpoint,
        "task": "binary_interpretation",
        "config": str(checkpoint_config),
        "interpretation_method": interpreter.__class__.__name__,
    }
    pyarrow_table = pa.Table.from_pylist(attributions_by_code, metadata=metadata)
    nice_name = checkpoint.replace(".ckpt", "_attributions.parquet")
    if not os.path.exists(config.paths.results):
        os.makedirs(config.paths.results)
    pq.write_table(pyarrow_table, os.path.join(config.paths.results, nice_name))

if __name__ == "__main__":
    main()