# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

from collections import defaultdict
from itertools import chain

import rootutils
from tqdm import tqdm

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

import hydra
from omegaconf import DictConfig, OmegaConf
import os
import torch

from structured.data import MEDSDataModule
from structured.models.nlp_models import *
from structured.models.femr_models import *
from structured.models.pyhealth_models import *
from structured.models.other_models import *
from structured.models.combined_models import *
from structured.models.wrapper_module import *
from structured.models.baseline_models import *
import pyarrow as pa
import pyarrow.parquet as pq
import pickle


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

    checkpoints_path = config.paths.checkpoints
    if "checkpoint" in config and "/" in config.checkpoint:
        checkpoints_path = "/".join(config.paths.checkpoints.split("/")[:-1])
        # Last element is dataset name

    zero_shot = config.get("zero_shot", False)
    if not zero_shot:
        checkpoint = config.checkpoint
        # Load the associated config
        if os.path.exists(os.path.join(checkpoints_path, checkpoint.replace(".ckpt", "_config.yaml"))):
            with open(os.path.join(checkpoints_path, checkpoint.replace(".ckpt", "_config.yaml")), "r") as f:
                checkpoint_config = OmegaConf.load(f)
        else:
            checkpoint_config = config
            # TODO: Make this raise an error

        # Overwrite the path portions of the config
        dm_checkpoint_config = checkpoint_config.copy()
        dm_checkpoint_config.paths = config.paths
        checkpoint_config.paths = config.paths

        if config.cross_eval:
            # Change the data path
            dm_checkpoint_config.sql = config.sql
            # Note this in the saved evaluation
            checkpoint_config.notes = f"cross_eval_{config.sql.name};" + ("" if checkpoint_config.get("notes") is None else checkpoint_config.notes)
            checkpoint_config.cross_eval = True
            # Do NOT replace sql.name: patient_characteristics_map() uses the training
            # sql name to determine the correct layer size and mapping direction.
            # Only update fields that must reflect the eval dataset.
            checkpoint_config.sql.export.patient_id = config.sql.export.patient_id
            checkpoint_config.sql.cohort_control_matching_list_path = str(config.sql.cohort_control_matching_list_path)
            checkpoint_config.sql.single_diagnosis_patients_path = str(config.sql.single_diagnosis_patients_path)
            checkpoint_config.sql.cohort_control_matching_list = config.sql.cohort_control_matching_list
            checkpoint_config.sql.single_diagnosis_patients.patient_id = config.sql.single_diagnosis_patients.patient_id
            checkpoint_config.sql.simplified_label_table_path = str(config.sql.simplified_label_table_path)
            checkpoint_config.sql.simplified_label_table = config.sql.simplified_label_table
            # Pin characteristics path to a resolved string so the ${sql.name}
            # interpolation doesn't re-resolve against the training sql name.
            checkpoint_config.paths.characteristics = str(config.paths.characteristics)
            # Restore the original training dataset's checkpoints path so that
            # dcm-base-paper models can find their pretrain base checkpoint.
            # config.checkpoint is e.g. "merative/model.ckpt" when cross-evaluating
            # a merative model on bjc; checkpoints_path is already the parent dir.
            if "/" in config.checkpoint:
                original_dataset = config.checkpoint.split("/")[0]
                checkpoint_config.paths.checkpoints = os.path.join(
                    checkpoints_path, original_dataset
                )

        dm_checkpoint_config.model.task = "dcm"
        dm_checkpoint_config.model.meds_version = "0.1.0"

        if "filter_neuro_notes" in config:
            checkpoint_config.model.filter_neuro_notes = config.filter_neuro_notes
            checkpoint_config.notes = f"filter_neuro_notes_{config.filter_neuro_notes};"

        data_module = MEDSDataModule(dm_checkpoint_config)
        data_module.prepare_data()

        lm = eval(checkpoint_config.model.lightning_module)

        ckpt_path = os.path.join(checkpoints_path, checkpoint)
        if "count-only" in checkpoint:
            model = lm(config=checkpoint_config)
            raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            current_shapes = {k: v.shape for k, v in model.named_parameters()}
            filtered = {k: v for k, v in raw["state_dict"].items()
                        if k not in current_shapes or v.shape == current_shapes[k]}
            model.load_state_dict(filtered, strict=False)
        else:
            model = lm.load_from_checkpoint(ckpt_path, config=checkpoint_config, strict=False, weights_only=False)

        # MEDS 0.1.0: controls have prediction_time=None in their labels.
        # ValidPatientSimplifiedFilter rejects them; swap back to ValidPatientMEDSFilter
        # which looks up the matched visit date from the cohort-control matching list.
        if dm_checkpoint_config.model.meds_version == "0.1.0" and hasattr(model, "base_wrapper"):
            model.base_wrapper.meds_filters = [
                ValidPatientMEDSFilter(checkpoint_config),
                SynonymMEDSFilter(checkpoint_config),
            ]
    else: # Zero-shot
        checkpoint_config = config
        data_module = MEDSDataModule(checkpoint_config)
        data_module.prepare_data()

        lm = eval(config.model.lightning_module)
        model = lm(config)

        checkpoint = model.checkpoint_name()

    debug = config.debug

    evaluate_model(checkpoint, checkpoint_config, config, data_module, debug, model, zero_shot)

def evaluate_model(checkpoint, checkpoint_config, config, data_module, debug, model, zero_shot):
    model.to("cuda")
    results = defaultdict(list)
    # Evaluate on test set
    validation_only = config.get("validation_only", False)
    if validation_only:
        print(f"Using validation set for {str(checkpoint)}")
        checkpoint_config.notes = f"validation_only;{checkpoint_config.notes}" if "notes" in checkpoint_config else "validation_only;"

    if validation_only:
        dl = data_module.test_dataloader() if not validation_only else data_module.val_dataloader()
    # elif config.cross_eval:
    #     dl = chain(data_module.train_dataloader(), data_module.val_dataloader(), data_module.test_dataloader())
    else:
        dl = data_module.test_dataloader()

    for batch, in tqdm(dl):
        with torch.no_grad():
            outs = model.predict_step([batch])
            if outs is None:
                continue

            if type(outs) is dict:
                logits = outs["logits"].float()
                representations = outs["representations"]
            else:
                logits = outs

            if logits.dim() != 1:
                logits = logits.squeeze(0)
            label = torch.tensor(batch["label"]["boolean_value"]).long().to(model.device)
            loss = model.loss(logits, label)
            id = batch["label"]["subject_id"]
            if isinstance(id, torch.Tensor):
                id = id.item()
            results["loss"].append(loss.item())
            results["labels"].append(label.item())
            results["id"].append(id)
            for idx, logit_i in enumerate(logits):
                results[f"logit_{idx}"].append(logit_i.item())
            if representations is not None:
                pass # TODO: Put back if desired after sanity checking
                # results[f"representation"].append(representations.squeeze().cpu().numpy())

            if debug and len(results["id"]) > 962:
                break

    # Flush any buffered cache entries (e.g. OpenAILightningModule).
    if hasattr(model, "flush_cache"):
        model.flush_cache()

    # Save results
    model_name = checkpoint_config.model.pretrained_model_name if "pretrained_model_name" in checkpoint_config.model else checkpoint_config.model.model_name_nice
    metadata = {
        "model": model_name,
        "checkpoint": checkpoint,
        "task": "binary",
        "config": str(checkpoint_config),
    }
    try:
        pyarrow_table = pa.Table.from_pydict(results, metadata=metadata)
    except pa.lib.ArrowInvalid as e: # Drop representations if it causes dim issues
        del results["representation"]
        print("Dropping representations")
        pyarrow_table = pa.Table.from_pydict(results, metadata=metadata)

    # Use results_notes for notes-only / combined models, results otherwise.
    _lm_name = checkpoint_config.model.get("lightning_module", "")
    _is_notes_model = any(x in _lm_name for x in ("Notes", "OpenAI"))
    results_path = (
        config.paths.results_notes if _is_notes_model and hasattr(config.paths, "results_notes")
        else config.paths.results
    )

    if zero_shot:
        nice_name = model.checkpoint_name() + "_zero_shot_eval.parquet"
    elif config.cross_eval:
        nice_name = checkpoint.split("/")[-1].replace(".ckpt", f"_cross_eval_{config.sql.name}.parquet")
    elif "filter_neuro_notes" in config:
        nice_name = checkpoint.replace(".ckpt", f"_filter_neuro_notes_{config.filter_neuro_notes}.parquet")
    elif validation_only:
        nice_name = checkpoint.replace(".ckpt", "_validation_eval.parquet")
    else:
        nice_name = checkpoint.replace(".ckpt", "_eval.parquet")

    os.makedirs(results_path, exist_ok=True)
    pq.write_table(pyarrow_table, os.path.join(results_path, nice_name))


if __name__ == "__main__":
    main()
