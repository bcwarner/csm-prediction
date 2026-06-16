import datetime
import itertools
import pickle
import re
import string
import textwrap
from collections import defaultdict
from typing import Sequence

import lightning
import numpy as np
import polars
import rootutils
import xlsxwriter
from matplotlib.colors import ListedColormap
from sklearn.metrics import ConfusionMatrixDisplay
from torchmetrics import Metric
import femr
import meds
from tqdm import tqdm
from wandb.integration.sklearn.plot.classifier import confusion_matrix

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

import hydra
from omegaconf import DictConfig, OmegaConf
import os
import torch

import pyarrow.parquet as pq
import torchmetrics
from torcheval.metrics import AUC
import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats
import sys
import seaborn as sns

from plot import BinaryLikelihoodRatio
import sklearn.utils

# P(y^=1|y) / P(y^=0|y)
# logit_1

test_set_prevalance = None
test_set_total = None
date_after = None

def is_cross_eval(model_config):
    # Check if the config is cross task
    if "cross_eval" in model_config.get("notes", "") or model_config.get("cross_eval", False):
        return True
    return False

def is_zero_shot(model_config):
    return model_config.get("zero_shot", False) or "gpt-4o-128k" in model_config.model.model_name_nice

def model_name(model_config):
    if "new_model_name" in model_config.model and model_config.model.new_model_name != "":
        model = model_config.model.new_model_name
    else:
        model = model_config.model.model_name_nice
    if model == "clmbr-t-5k-dcm":
        model = "clmbr-t-5k-csm"
    elif model == "dcm-base-paper":
        return model_config.base_checkpoint.split("_")[0]
    return model

def config_name(model_config, display_ce=False):
    horizon = get_horizon(model_config)
    config_details = "ZS" if "zero_shot" in model_config else None
    #filter = model_config.filters.name if "filters" in model_config else None
    cross_eval = "Cross-Dataset" if is_cross_eval(model_config) and display_ce else None
    name_parts = [model_name(model_config), horizon, cross_eval]
    name = ", ".join([x for x in name_parts if x is not None])
    return name

def get_horizon(config):
    if "upper" in config.horizon and config.horizon.lower.get("days", "None") != "None":
        horizon = f"{config.horizon.lower.days // 30} m - {config.horizon.upper.days // 30} m"
    elif "upper" in config.horizon:
        horizon = f"{config.horizon.upper.days // 30} m"
    else:
        horizon = f"{config.horizon.days // 30} m"
    return horizon

def config_subtitle(config, model_config, no_dataset=False, binary_file=None):
    sql_name = model_config.sql.get("name", config.sql.name)
    dataset = config.plot.names.get(sql_name, sql_name)
    if no_dataset:
        dataset = ""
    horizon = get_horizon(model_config)
    mname = model_name(model_config)
    try:
        model, _, _ = mname_mapping_func(mname, include_tuning=False, include_data=False)
    except (KeyError, TypeError):
        model = mname
    if binary_file is not None:
        tag = _fusion_tag_from_file(binary_file)
        if tag:
            model = f"{model} ({notes_name_map.get(tag, tag)})"
    return f"{dataset} - {model} - {horizon}"


def ltxf(x, sig=False):
    suffix = ""
    if x < 0.05 and sig:
        suffix = "^*"
    if pd.isna(x):
        return "-"
    if x < 0.05:
        if x < 0.001:
            return "${" + f"{x:.2e}".replace("e", r"\times 10^{") + "}}" + suffix + "$"
        else:
            return f"${x:.2f}" + suffix + "^*$"
    else:
        return f"${x:.2f}$"

name_mapping = { # Model, FT method, notes/no notes
    "Llama-3.1-8B-notes-only-sts": ("Llama-3.1-8B", "LoRA", "Notes Only"),
    "Llama-3.2-1B-notes-only-sts": ("Llama-3.2-1B", "LoRA", "Notes Only"),
    "Llama-3.2-1B-clmbr-sts": ("Llama-3.2-1B", "LoRA", "EHRs Included"),
    "Llama-3.2-1B-clmbr-sts-it": ("Llama-3.2-1B", "LoRA", "EHRs Included"),
    "PMC_LLaMA_13B-notes-only-sts": ("PMC_LLaMA_13B", "QLoRA", "Notes Only"),
    "biogpt-notes-only-sts": ("biogpt", "Full", "Notes Only"),
    "meditron-7b-notes-only-sts": ("meditron-7b", "LoRA", "Notes Only"),
    "meditron-7b-clmbr-sts": ("meditron-7b", "LoRA", "EHRs Included"),
    "clmbr-t-base": ("clmbr-t-base", "Full", "EHRs Included"),
    "clmbr-t-5k-csm": ("clmbr-t-5k-csm", "Full", "EHRs Included"),
    "gpt-4o-128k-notes-only-sts-it": ("gpt-4o-128k", None, "Notes Only"),
    "gpt-embeds-small-notes-only-sts-it": ("text-embedding-3-small", None, "Notes Only"),
    "meditron-70b-notes-only-sts": ("meditron-70b", None, "Notes Only"),
}

notes_name_map = {
    "CrossAttention": "MulT",
    "MultilayerCrossAttention": "MulT",
    "BimodalGate": "GMU",
    "filter_neuro_notes_only;": "Neuro. Notes Only",
    "filter_neuro_notes_exclude;": "Neuro. Notes Excluded",
}

# Parameter counts (millions) for the *original / base* model of each entry in
# name_mapping.  For clmbr+language models this is the LLM backbone size.
# Fill in any missing values (marked None) before running the scaling plot.
MODEL_PARAM_COUNTS_M = {
    "clmbr-t-base":                    141,  # TODO: fill in
    "clmbr-t-5k-csm":                  145,  # TODO: fill in
    "clmbr-t-5k-dcm":                  145,  # TODO: fill in
    "Llama-3.1-8B-notes-only-sts":     8000,
    "Llama-3.2-1B-notes-only-sts":     1000,
    "Llama-3.2-1B-clmbr-sts":          1000,
    "Llama-3.2-1B-clmbr-sts-it":       1000,
    "PMC_LLaMA_13B-notes-only-sts":    13000,
    "biogpt-notes-only-sts":           347,   # BioGPT-Large
    "meditron-7b-notes-only-sts":      7000,
    "meditron-7b-clmbr-sts":           7000,
    "gpt-4o-128k-notes-only-sts-it":   None,  # not public
    "gpt-embeds-small-notes-only-sts-it": None,  # not public
    "meditron-70b-notes-only-sts":     70000,
}

def get_model_group(model_config):
    """Classify a model into 'clmbr', 'language', or 'clmbr+language'.

    Uses the config's lightning_module as the primary signal:
      - FEMRLightningModule           → 'clmbr'
      - NotesSimilarityLightningModule → 'language'
      - CombinedLightningModule        → 'clmbr+language'
    Falls back to name_mapping data-source when lightning_module is absent.
    """
    lm = model_config.get("lightning_module", "")
    if lm == "FEMRLightningModule":
        return "clmbr"
    if lm == "NotesSimilarityLightningModule":
        return "language"
    if lm == "CombinedLightningModule":
        return "clmbr+language"
    # Fallback via name_mapping
    mname = model_name(model_config)
    if mname in name_mapping:
        model_short, _, data = name_mapping[mname]
        if data == "Notes Only":
            return "language"
        if model_short.startswith("clmbr"):
            return "clmbr"
        return "clmbr+language"
    return "clmbr"

def mname_mapping_func(mname, include_tuning=True, include_data=False, include_notes=None):
    model_short, tuning, data = name_mapping[mname]
    mname_out = model_short
    items = []
    if tuning is not None and include_tuning:
        items.append(tuning)

    if include_data:
        items.append(data)

    if include_notes is not None and include_notes in notes_name_map:
        items.append(notes_name_map[include_notes])

    if len(items) > 0:
        return f"{mname_out} ({', '.join(items)})", tuning, data
    else:
        return f"{mname_out}", tuning, data

def col_name_to_nice_name(col_name, postfix_only=True):
    prefixes = {"note_count": "Note Count", "note_length_words": "Word Count"}
    times = {None: "All", "6mo": "6 Mo. Pre-Dx", "1yr": "1 Yr. Pre-Dx.", "2yr": "2 Yr. Pre-Dx.",
             "after": "After Dx.", "before": "Before Dx.", "neuro": "Neuro. Notes"}
    length_measures = {None: "", "tot": "Total", "avg": "Avg.", "std": "Std."}

    items = col_name.split("_")
    prefix = None
    for cand_prefix in prefixes:
        if col_name.startswith(cand_prefix):
            prefix = prefixes[cand_prefix]
            items = items[len(cand_prefix.split("_")):]
            break
    if prefix is None:
        return col_name
    if len(items) == 0:
        return prefix
    length, time = None, None
    is_neuro = None
    if "neuro" in items[0]:
        is_neuro = "Neuro."
        items.pop(0)
    if len(items) == 2:
        length = length_measures[items[1]]
    if len(items) >= 1:
        time = times[items[0]] if items[0] in times else length_measures[items[0]]
    postfix = ", ".join([x for x in [time, length, is_neuro] if x is not None])
    if postfix_only:
        return postfix
    nice_name = f"{prefix} ({postfix})".strip()
    return nice_name



def aggregate_binary_outcomes(config, results, metadata_all, metadata_configs, print_table=True, tgt_sensitivity=None):
    rocs = defaultdict(list)
    aurocs = defaultdict(list)
    prcs = defaultdict(list)
    auprcs = defaultdict(list)
    ppvs = defaultdict(list)
    sensitivities = defaultdict(list)
    specificities = defaultdict(list)
    spec_at_sens = defaultdict(list) # 90% specificity
    sens_at_spec = defaultdict(list) # 90% specificity
    ppv_at_sens = defaultdict(list) # 90% sensitivity
    ppv_at_spec = defaultdict(list) # 90% specificity
    lr_pos = defaultdict(list)
    lr_neg = defaultdict(list)
    thresh_by_horizon = defaultdict(float)
    confusion_matrix = defaultdict(dict)
    cal_errors = defaultdict(list)
    cal_curves = defaultdict(list)

    sample_count = defaultdict(int)
    resampled_aurocs = defaultdict(list)
    resampled_auprcs = defaultdict(list)

    pbar = results.items()
    if len(results) > 1:
        pbar = tqdm(results.items(), total=len(results))
    for binary_file, table in pbar:
        n_bootstraps = 100 if table.num_rows > 100 else 1
        bootstrap_kwargs = {"num_bootstraps": n_bootstraps, "raw": True}

        if table.num_rows <= 1:
            continue
        roc = torchmetrics.ROC("binary")

        prc = torchmetrics.PrecisionRecallCurve("binary")
        auprc = torchmetrics.BootStrapper(torchmetrics.AveragePrecision("binary"), **bootstrap_kwargs)
        auroc = torchmetrics.BootStrapper(torchmetrics.AUROC("binary"), **bootstrap_kwargs)
        cal_error = torchmetrics.BootStrapper(torchmetrics.CalibrationError("binary", n_bins=16, norm="l1"), **bootstrap_kwargs)

        if "current_task" not in table.column_names:
            logits = torch.Tensor([table[b"logit_0"].to_numpy(), table[b"logit_1"].to_numpy()]).T
            labels = torch.Tensor(table[b"labels"].to_numpy()).int()
        else:
            logits = torch.Tensor([table[b"clf_logit_0"].to_numpy(), table[b"clf_logit_1"].to_numpy()]).T
            labels = torch.Tensor(table[b"labels"].to_pylist()).squeeze().int()

        # Resample
        logits_negative = logits[labels == 0]
        logits_positive = logits[labels == 1]
        new_positive_count = int(test_set_total * test_set_prevalance)
        new_negative_count = test_set_total - new_positive_count
        if len(logits_positive) == 0 or len(logits_negative) == 0:
            continue
        logits_resampled = torch.cat([sklearn.utils.resample(logits_positive, n_samples=new_positive_count), sklearn.utils.resample(logits_negative, n_samples=new_negative_count)])
        labels_resampled = torch.Tensor([1] * new_positive_count + [0] * new_negative_count).int()
        # logits = logits_resampled
        # labels = labels_resampled

        logits_soft = torch.nn.functional.softmax(logits, dim=1)
        preds = logits_soft[:, 1]

        # # Plot the logits, colored by the true label
        # plt.clf()
        # fig, ax = plt.subplots()
        # ax.violinplot([preds[labels == 0], preds[labels == 1]], showmeans=True, showextrema=True, vert=False)
        # ax.set_yticks([1, 2])
        # ax.set_yticklabels(["DCM-", "DCM+"])
        # ax.legend()
        # plt.savefig(os.path.join(config.paths.results_notes, f"{binary_file}_logits.png"))
        # plt.close(fig)

        roc.update(preds, labels)
        prc.update(preds, labels)
        cal_error.update(preds, labels)

        fpr, tpr, thresholds = roc.compute()
        rocs[binary_file].append([fpr, tpr, thresholds])
        auroc.update(preds, labels)
        # Compute the 95% CI for AUROCs
        auroc_val = auroc.compute()
        auroc_ci = scipy.stats.t.interval(0.95, len(auroc_val["raw"]) - 1, loc=auroc_val["mean"], scale=scipy.stats.sem(auroc_val["raw"]))
        aurocs[binary_file].append([auroc_val["mean"].item(), *auroc_ci])

        precision, recall, thresholds = prc.compute()
        prcs[binary_file].append([precision, recall, thresholds]) # precision, recall, thresholds
        auprc.update(preds, labels)
        aurpc_val = auprc.compute()
        auprc_ci = scipy.stats.t.interval(0.95, len(aurpc_val["raw"]) - 1, loc=aurpc_val["mean"], scale=scipy.stats.sem(aurpc_val["raw"]))
        auprcs[binary_file].append([aurpc_val["mean"].item(), *auprc_ci])

        ce_val = cal_error.compute()
        ce_ci = scipy.stats.t.interval(0.95, len(ce_val["raw"]) - 1, loc=ce_val["mean"], scale=scipy.stats.sem(ce_val["raw"]))
        cal_errors[binary_file].append([ce_val["mean"].item(), *ce_ci])

        from sklearn.calibration import calibration_curve as sk_cal_curve
        frac_pos, mean_pred = sk_cal_curve(labels.numpy(), preds.numpy(), n_bins=10, strategy="uniform")
        cal_curves[binary_file].append([frac_pos, mean_pred])

        # Resampled metrics
        sample_count[binary_file] = labels.shape[0]

        logits_soft_resampled = torch.nn.functional.softmax(logits_resampled, dim=1)
        preds_resampled = logits_soft_resampled[:, 1]

        auroc_resampled = torchmetrics.BootStrapper(torchmetrics.AUROC("binary"), **bootstrap_kwargs)
        auprc_resampled = torchmetrics.BootStrapper(torchmetrics.AveragePrecision("binary"), **bootstrap_kwargs)
        auroc_resampled.update(preds_resampled, labels_resampled)
        auprc_resampled.update(preds_resampled, labels_resampled)

        auprc_resampled_val = auprc_resampled.compute()
        aurpc_resampled_ci = scipy.stats.t.interval(0.95, len(auprc_resampled_val["raw"]) - 1, loc=auprc_resampled_val["mean"], scale=scipy.stats.sem(auprc_resampled_val["raw"]))
        resampled_auprcs[binary_file].append([auprc_resampled_val["mean"].item(), *aurpc_resampled_ci])

        auroc_resampled_val = auroc_resampled.compute()
        auroc_resampled_ci = scipy.stats.t.interval(0.95, len(auroc_resampled_val["raw"]) - 1, loc=auroc_resampled_val["mean"], scale=scipy.stats.sem(auroc_resampled_val["raw"]))
        resampled_aurocs[binary_file].append([auroc_resampled_val["mean"].item(), *auroc_resampled_ci])



    if tgt_sensitivity is not None:
        # Select the binary file that had the best auprc for each unique horizon config.
        best_auprc = defaultdict(float)
        for binary_file, table in results.items():
            if (auprcs[binary_file][0] > best_auprc[metadata_configs[binary_file].horizon]
                    and "cross_eval" not in metadata_configs[binary_file].get("notes")
                and metadata_configs[binary_file].filters.name == "knn-embed"):
                best_auprc[metadata_configs[binary_file].horizon] = auprcs[binary_file][0]
                # Calculate the threshold for 85% sensitivity
                threshold = prcs[binary_file][0][2][torch.argmin(torch.abs(prcs[binary_file][0][1] - tgt_sensitivity))]
                thresh_by_horizon[metadata_configs[binary_file].horizon] = threshold.item()

    percentile = 0.80

    for binary_file, table in results.items():
        if table.num_rows == 0:
            continue
        roc = torchmetrics.ROC("binary")
        auroc = AUC()
        prc = torchmetrics.PrecisionRecallCurve("binary")
        auprc = torchmetrics.AveragePrecision("binary")

        if "current_task" not in table.column_names:
            logits = torch.Tensor([table[b"logit_0"].to_numpy(), table[b"logit_1"].to_numpy()]).T
            labels = torch.Tensor(table[b"labels"].to_numpy()).int()
        else:
            logits = torch.Tensor([table[b"clf_logit_0"].to_numpy(), table[b"clf_logit_1"].to_numpy()]).T
            labels = torch.Tensor(table[b"labels"].to_pylist()).squeeze().int()

        logits_soft = torch.nn.functional.softmax(logits, dim=1)
        preds = logits_soft[:, 1]

        if tgt_sensitivity is not None:
            threshold = thresh_by_horizon[metadata_configs[binary_file].horizon]
        else:
            threshold = 0.5

        # Compute PPV, NPV, Sensitivity, Specificity
        precision = torchmetrics.Precision("binary", threshold=threshold)
        precision.update(preds, labels)
        ppv = precision.compute().item()
        ppvs[binary_file].append(ppv)

        sensitivity = torchmetrics.Recall("binary", threshold=threshold)
        sensitivity.update(preds, labels)
        sens = sensitivity.compute().item()
        sensitivities[binary_file].append(sens)

        specificity = torchmetrics.Specificity("binary", threshold=threshold)
        specificity.update(preds, labels)
        spec = specificity.compute().item()
        specificities[binary_file].append(spec)

        #

        s_at_spec = torchmetrics.SpecificityAtSensitivity("binary", min_sensitivity=percentile)
        s_at_spec.update(preds, labels)
        sens = s_at_spec.compute()[0].item()
        sens_at_spec[binary_file].append(sens)

        s_at_sens = torchmetrics.SensitivityAtSpecificity("binary", min_specificity=percentile)
        s_at_sens.update(preds, labels)
        spec = s_at_sens.compute()[0].item()
        spec_at_sens[binary_file].append(spec)

        p_at_sens = torchmetrics.PrecisionAtFixedRecall("binary", min_recall=percentile)
        p_at_sens.update(preds, labels)
        ppv = p_at_sens.compute()[0].item()
        ppv_at_sens[binary_file].append(ppv)

        p_at_spec = torchmetrics.PrecisionAtFixedRecall("binary", min_recall=sens_at_spec[binary_file][0])
        p_at_spec.update(preds, labels)
        ppv = p_at_spec.compute()[0].item()
        ppv_at_spec[binary_file].append(ppv)

        likelihood_ratio = BinaryLikelihoodRatio()
        likelihood_ratio.update(preds, labels)
        lr_pos_, lr_neg_ = likelihood_ratio.compute()
        lr_pos[binary_file].append(lr_pos_.item())
        lr_neg[binary_file].append(lr_neg_.item())

        #confusion_mtx = torchmetrics.ConfusionMatrix("binary")
        #confusion_mtx.update(preds, labels)
        #confusion_mtx_tensor = confusion_mtx.compute()
        confusion_matrix[binary_file] = ConfusionMatrixDisplay.from_predictions(labels, preds > 0.5, colorbar=False)

    if print_table:
        # Print tableb
        df_rows = []
        const_rows = []
        confusion_mtx_path = os.path.join(config.paths.plots_notes, "confusion_mtx")
        cmap = plt.colormaps.get("journal_colormap")
        import matplotlib
        base_color = matplotlib.colors.hex2color(cmap.colors[2])
        cmap_len = 255
        epsilon = 1e-7
        grad_cmap = ListedColormap(np.stack([np.logspace(np.log(base_color[0] + epsilon), 0, cmap_len),
                                             np.logspace(np.log(base_color[1] + epsilon), 0, cmap_len),
                                             np.logspace(np.log(base_color[2] + epsilon), 0, cmap_len)]).T)


        os.makedirs(confusion_mtx_path, exist_ok=True)
        for binary_file in rocs.keys():
            row = {}
            name = metadata_all[binary_file].metadata[b"model"].decode("utf-8")
            model_config = metadata_configs[binary_file]
            if "new_model_name" in model_config.model and model_config.model.new_model_name != "":
                row["Model"] = model_config.model.new_model_name
                if model_config.model.new_model_name == "clmbr-t-5k-dcm":
                    row["Model"] = "clmbr-t-5k-csm"
            else:
                row["Model"] = model_name(model_config)


            row["Horizon"] = get_horizon(model_config)
            row["Zero-Shot"] = model_config.zero_shot if "zero_shot" in model_config else False
            row["Filter"] = model_config.filters.name if "filters" in model_config else "default"
            notes_date = binary_file.split("_")[-2].split("-")
            if len(notes_date) < 3:
                notes_date = ["0000", "00", "00"] + [""]
            row["Date"] = f"{notes_date[0]}-{notes_date[1]}-{notes_date[2]}"
            row["Notes"] = model_config.get("notes", "").replace("None", "") + (notes_date[-1] if len(notes_date) > 3 else "")
            # row["AUROC"] = aurocs[binary_file][0][0]
            row["AUROC 95% CI"] = f"{aurocs[binary_file][0][0]:.3f} ({aurocs[binary_file][0][1]:.3f}-{aurocs[binary_file][0][2]:.3f})"
            # row["AUPRC"] = auprcs[binary_file][0][0]
            row["AUPRC 95% CI"] = f"{auprcs[binary_file][0][0]:.3f} ({auprcs[binary_file][0][1]:.3f}-{auprcs[binary_file][0][2]:.3f})"
            row["Calibration Error"] = cal_errors[binary_file][0][0]
            row["Calibration Error 95% CI"] = f"{cal_errors[binary_file][0][0]:.3f} ({cal_errors[binary_file][0][1]:.3f}-{cal_errors[binary_file][0][2]:.3f})"
            row["PPV"] = ppvs[binary_file][0]
            row["Sensitivity"] = sensitivities[binary_file][0]
            row["Specificity"] = specificities[binary_file][0]
            # row[f"Sensitivity at Fixed Specificity"] = sens_at_spec[binary_file][0]
            # row[f"Specificity at Fixed Specificity"] = spec_at_sens[binary_file][0]
            # row[f"PPV at Fixed Sensitivity"] = ppv_at_sens[binary_file][0]
            # row[f"PPV at Fixed Specificity"] = ppv_at_spec[binary_file][0]
            row["LR+"] = lr_pos[binary_file][0]
            row["LR-"] = lr_neg[binary_file][0]
            row["Sample Count"] = sample_count[binary_file]
            row["Resampled AUROC 95% CI"] = f"{resampled_aurocs[binary_file][0][0]:.3f} ({resampled_aurocs[binary_file][0][1]:.3f}-{resampled_aurocs[binary_file][0][2]:.3f})"
            row["Resampled AUPRC 95% CI"] = f"{resampled_auprcs[binary_file][0][0]:.3f} ({resampled_auprcs[binary_file][0][1]:.3f}-{resampled_auprcs[binary_file][0][2]:.3f})"
            df_rows.append(row)

            # ----
            name_full = name.replace("/", "_") + ("_zero_shot" if "zero_shot" in model_config else "")
            if row["Notes"] != "":
                name_full += "_" + re.sub(r'\W+', '_', row["Notes"])
            if row["Horizon"] != "6 m":
                name_full += f"_{row['Horizon'].replace(' ', '')}"

            const_rows.extend([
                (f"{name_full}_auroc_full", f"{aurocs[binary_file][0][0]:.3f} (95\% CI: {aurocs[binary_file][0][1]:.3f}-{aurocs[binary_file][0][2]:.3f})"),
                (f"{name_full}_auprc_full", f"{auprcs[binary_file][0][0]:.3f} (95\% CI: {auprcs[binary_file][0][1]:.3f}-{auprcs[binary_file][0][2]:.3f})"),
                (f"{name_full}_auroc_resample", f"{resampled_aurocs[binary_file][0][0]:.3f} (95\% CI: {resampled_aurocs[binary_file][0][1]:.3f}-{resampled_aurocs[binary_file][0][2]:.3f})"),
                (f"{name_full}_auprc_resample", f"{resampled_auprcs[binary_file][0][0]:.3f} (95\% CI: {resampled_auprcs[binary_file][0][1]:.3f}-{resampled_auprcs[binary_file][0][2]:.3f})"),
                (f"{name_full}_lr_pos_mean", f"{lr_pos[binary_file][0]:.3f}"),
            ])

            # # Plot the confusion matrix and save
            # plt.clf()
            # confusion_matrix[binary_file].plot(colorbar=False, cmap=grad_cmap)
            # plt.title(f"Confusion Matrix ({config_subtitle(config, model_config)})")
            #
            # plt.savefig(os.path.join(confusion_mtx_path, f"confusion_matrix_{config_subtitle(config, model_config)}.pdf"))

        df = pd.DataFrame(df_rows)
        df_ouptput_path = os.path.join(config.paths.plots_notes, "binary_metrics.xlsx")
        # if os.path.exists(df_ouptput_path):
        #     os.remove(df_ouptput_path)
        todays_date = f"{pd.Timestamp.now().year}-{pd.Timestamp.now().month:02d}-{pd.Timestamp.now().day:02d}"
        with pd.ExcelWriter(os.path.join(config.paths.plots_notes, f"binary_metrics_{todays_date}.xlsx")) as writer:
            for horizon, df_horizon in df.groupby("Horizon"):
                df_horizon.sort_values(by=["Date"], ascending=False, inplace=True)
                # Keep only the most recent values
                df_horizon_recent = df_horizon.drop_duplicates(subset=["Model", "Zero-Shot", "Filter", "Notes"], keep="first").sort_values(by=["Model", "Date"], ascending=False)
                hoirizon_recent_name = horizon[:22] + " (Newest)"
                df_horizon.to_excel(writer, sheet_name=horizon[:31], index=False)
                df_horizon_recent.to_excel(writer, sheet_name=hoirizon_recent_name[:31], index=False)
                worksheet = writer.sheets[horizon[:31]]
                # for idx, col in enumerate(df_horizon):  # loop through all columns
                #     series = df_horizon[col]
                #     max_len = max((
                #         series.astype(str).map(len).max(),  # len of largest item
                #         len(str(series.name))  # len of column name/header
                #     )) + 2  # adding a little extra space
                #     #worksheet.set_column(idx, idx, max_len)  # set column width

            # Write full table

        with open(os.path.join(config.paths.plots_notes, "model_statistics_constsants.tex"), "w") as f:
            f.write(f"% --- Output Date: {datetime.date.today()} ---\n")
            for ref in const_rows:
                f.write(f"\\declconst{{{ref[0]}}}{{{ref[1]}}}\n")

        # Write full table to latex with key columns
        sel_cols = ["AUROC 95% CI", "AUPRC 95% CI", "Resampled AUPRC 95% CI", "Calibration Error 95% CI", "PPV", "LR+"]
        df[["Model", "Tuning Method", "Data Source"]] = df.apply(lambda x: mname_mapping_func(x["Model"], include_tuning=False, include_data=False, include_notes=x["Notes"]), axis=1, result_type="expand")
        df_latex = df[["Model", "Tuning Method", "Data Source", "Horizon", "Zero-Shot"] + sel_cols]
        # Remap Model names
        df_latex = df_latex.sort_values(by=["Data Source", "Horizon", "Zero-Shot", "Model"], ascending=[False, False, False, True])
        with open(os.path.join(config.paths.plots_notes, f"binary_metrics_summary_{todays_date}.tex"), "w") as f:
            # Six month, no-zero shot
            f.write(df_latex[(df_latex["Horizon"] == "6 m") & (df_latex["Zero-Shot"] == False)].drop(["Horizon", "Zero-Shot"], axis=1).to_latex(index=False, float_format="%.3f", caption="Binary Classification Metrics Summary", label="tab:binary_metrics_summary_6mo_nozs"))
            # Six month, zero-shot
            f.write(df_latex[(df_latex["Horizon"] == "6 m") & (df_latex["Zero-Shot"] == True)].drop(
                ["Horizon", "Zero-Shot", "Tuning Method"], axis=1).to_latex(index=False, float_format="%.3f",
                                                   caption="Binary Classification Metrics Summary",
                                                   label="tab:binary_metrics_summary_6mo_zs"))
            # Not six month, drop zero-shot
            f.write(df_latex[(df_latex["Horizon"] != "6 m")].drop(
                ["Zero-Shot"], axis=1).to_latex(index=False, float_format="%.3f",
                                                   caption="Binary Classification Metrics Summary",
                                                   label="tab:binary_metrics_summary_rest"))

    metrics = {
        "rocs": rocs,
        "aurocs": aurocs,
        "prcs": prcs,
        "auprcs": auprcs,
        "ppvs": ppvs,
        "cal_errors": cal_errors,
        "sensitivities": sensitivities,
        "specificities": specificities,
        # "spec_at_sens": spec_at_sens,
        # "sens_at_spec": sens_at_spec,
        # "ppv_at_sens": ppv_at_sens,
        # "ppv_at_spec": ppv_at_spec,
        "lr_pos": lr_pos,
        "lr_neg": lr_neg,
        "resampled_aurocs": resampled_aurocs,
        "resampled_auprcs": resampled_auprcs,
        "sample_count": sample_count,
        "cal_curves": cal_curves,
    }
    return metrics



def plot_binary_outcomes(config, metrics, metadata_all, metadata_configs, config_filter = None, name_prefix = "all", plot_name="All"):
    if config_filter is not None:
        metadata_configs = {k: v for k, v in metadata_configs.items() if config_filter(v)}

    cmap = plt.colormaps.get("journal_colormap")


    plt.clf()
    fig, ax = plt.subplots(1, 1)
    dset_name = config.plot.names.get(config.sql.name, config.sql.name)
    #plt.suptitle(f"{plot_name} ROC Curves")  # ({dset_name})

    for ax_i, cross_eval_filter in enumerate([False]):
        counter = defaultdict(int)
        for binary_file, roc in dict(sorted(metrics["rocs"].items())).items():
            if binary_file not in metadata_configs:
                continue
            ice = is_cross_eval(metadata_configs[binary_file])
            if ice:
                continue
            fpr, tpr, _ = roc[0]
            auroc = metrics["aurocs"][binary_file][0]
            model_config = metadata_configs[binary_file]
            mname = model_name(model_config)
            name_full, _, _ = mname_mapping_func(mname, include_tuning=model_config.get("zero_shot", False), include_data=False)
            ax.plot(fpr, tpr, label=f"{name_full}", color=cmap.colors[counter[ice] % len(cmap.colors)])# (AUC={auroc:.2f})")
            counter[ice] += 1
        ax.plot([0, 1], [0, 1], linestyle="--", color="black")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        #ax.set_title("$\\bf{a)}$ Internally Trained" if not cross_eval_filter else "$\\bf{b)}$ Externally Trained")
        ax.legend(loc="lower right")
        ax.legend()

    plt.savefig(os.path.join(config.paths.plots_notes, f"{name_prefix}_binary_roc_curves_{config.sql.name}.pdf"))
    plt.close()

    plt.clf()
    fig, ax = plt.subplots(1, 1)
    #plt.suptitle(f"{plot_name} Precision-Recall Curves") #  ({dset_name})
    for ax_i, cross_eval_filter in enumerate([False]):
        counter = defaultdict(int)
        for binary_file, prc in dict(sorted(metrics["prcs"].items())).items():
            if binary_file not in metadata_configs:
                continue
            ice = is_cross_eval(metadata_configs[binary_file])
            if ice:
                continue
            precision, recall, _ = prc[0]
            auprc = metrics["auprcs"][binary_file][0]
            model_config = metadata_configs[binary_file]
            mname = model_name(model_config)
            name_full, _, _ = mname_mapping_func(mname, include_tuning=model_config.get("zero_shot", False), include_data=False)
            ax.plot(recall, precision, label=f"{name_full}", color=cmap.colors[counter[ice] % len(cmap.colors)])#  (AUC={auprc:.2f})")
            counter[ice] += 1
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("$\\bf{a)}$ Internally Trained" if not cross_eval_filter else "$\\bf{b)}$ Externally Trained")
        ax.legend(loc="upper right")
    plt.savefig(os.path.join(config.paths.plots_notes, f"{name_prefix}_binary_prc_curves_{config.sql.name}.pdf"))
    plt.close()


def _fusion_tag_from_file(bf):
    parts = bf.split("_")[-2].split("-")
    if len(parts) > 3:
        suffix = parts[-1]
        if suffix == "MultilayerCrossAttention":
            return "CrossAttention"
        if suffix in notes_name_map:
            return suffix
    return ""


def _fusion_tag(bf, mc):
    tag = _fusion_tag_from_file(bf)
    if tag:
        return tag
    notes = mc.get("notes", "") or ""
    for token in notes_name_map:
        if token in notes:
            return token
    return ""


def _by_lm_setup(metrics, metadata_configs, metric_key, config_filter):
    """Shared setup for by-LM subplot plots.

    Returns (eligible, lm_bases, best_clmbr_file, variant_colors, _excluded_lm_bases)
    using the same filtering logic as plot_grouped_auprc_curves_by_lm.
    """
    if config_filter is not None:
        metadata_configs = {k: v for k, v in metadata_configs.items() if config_filter(v)}

    _tab10 = plt.colormaps.get("tab10")
    variant_colors = {
        "language":                    _tab10.colors[1],  # orange
        "BimodalGate":                 _tab10.colors[2],  # green  (GMU)
        "CrossAttention":              _tab10.colors[3],  # red    (MulT)
        "clmbr+language":              _tab10.colors[2],  # green  (fallback)
        "filter_neuro_notes_only;":    _tab10.colors[4],  # purple (neuro only)
        "filter_neuro_notes_exclude;": _tab10.colors[5],  # brown  (neuro excluded)
    }
    _excluded_lm_bases = {"gpt-4o-128k", "text-embedding-3-small"}
    SIX_MO_DAYS = 180

    latest_files: dict[tuple, str] = {}
    for bf in metrics[metric_key]:
        if bf not in metadata_configs:
            continue
        mc = metadata_configs[bf]
        if is_cross_eval(mc):
            continue
        if mc.horizon.upper.days != SIX_MO_DAYS:
            continue
        key = (model_name(mc), _fusion_tag(bf, mc))
        if key not in latest_files or _binary_file_date(bf) > _binary_file_date(latest_files[key]):
            latest_files[key] = bf

    eligible = {bf: metadata_configs[bf] for bf in latest_files.values()}

    lm_bases = sorted({
        get_lm_base(mc) for mc in eligible.values()
        if get_lm_base(mc) is not None
        and get_model_group(mc) != "clmbr"
        and get_lm_base(mc) not in _excluded_lm_bases
    })

    best_clmbr_file = None
    best_clmbr_auprc = -1.0
    for bf, mc in eligible.items():
        if get_model_group(mc) == "clmbr" and bf in metrics["auprcs"]:
            val = metrics["auprcs"][bf][0][0]
            if val > best_clmbr_auprc:
                best_clmbr_auprc = val
                best_clmbr_file = bf

    return eligible, lm_bases, best_clmbr_file, variant_colors, _fusion_tag


def plot_calibration_curves(config, metrics, metadata_all, metadata_configs,
                             config_filter=None, name_prefix="all", plot_name="All"):
    """Reliability diagram (calibration curve), one subplot per LM backbone.

    CLMBR reference drawn as black dashed in each subplot.
    Perfect calibration diagonal shown as gray dotted reference.
    """
    import math

    eligible, lm_bases, best_clmbr_file, variant_colors, _fusion_tag = \
        _by_lm_setup(metrics, metadata_configs, "cal_curves", config_filter)

    if not lm_bases:
        return

    ncols = 2
    nrows = math.ceil(len(lm_bases) / ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5 * ncols, 4.5 * nrows), squeeze=False)
    #plt.suptitle(f"{plot_name} Calibration Curves by Language Model (6-Month Horizon)")

    for ax_idx, lm_base in enumerate(lm_bases):
        ax = axes[ax_idx // ncols][ax_idx % ncols]

        # Perfect calibration diagonal
        ax.plot([0, 1], [0, 1], linestyle=":", color="gray", linewidth=1.0,
                label="Perfect Calibration")

        # CLMBR reference
        if best_clmbr_file is not None and best_clmbr_file in metrics["cal_curves"]:
            frac_pos, mean_pred = metrics["cal_curves"][best_clmbr_file][0]
            mc = eligible[best_clmbr_file]
            clmbr_label, _, _ = mname_mapping_func(model_name(mc), include_tuning=False, include_data=False)
            ax.plot(mean_pred, frac_pos, label=clmbr_label,
                    color="black", linestyle="--", linewidth=1.5, marker="o", markersize=3)

        for bf, mc in sorted(eligible.items()):
            if get_lm_base(mc) != lm_base or get_model_group(mc) == "clmbr":
                continue
            if bf not in metrics["cal_curves"]:
                continue
            frac_pos, mean_pred = metrics["cal_curves"][bf][0]
            mname = model_name(mc)
            name_full, _, _ = mname_mapping_func(mname, include_tuning=False, include_data=False)
            tag = _fusion_tag(bf, mc)
            if tag:
                name_full = f"{name_full} ({notes_name_map.get(tag, tag)})"
                color = variant_colors.get(tag, variant_colors["clmbr+language"])
            else:
                color = variant_colors[get_model_group(mc)]
            ax.plot(mean_pred, frac_pos, label=name_full,
                    color=color, linewidth=2.0, marker="o", markersize=3)

        ax.set_title(lm_base)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left", fontsize="small")

    for ax_idx in range(len(lm_bases), nrows * ncols):
        axes[ax_idx // ncols][ax_idx % ncols].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(config.paths.plots_notes,
                             f"{name_prefix}_calibration_curves_{config.sql.name}.pdf"))
    plt.close()


def plot_decision_curves(config, metrics, metadata_all, metadata_configs,
                          config_filter=None, name_prefix="all", plot_name="All"):
    """Decision curve analysis, one subplot per LM backbone.

    Net benefit at threshold t:
        NB(t) = TPR × P(Y=1) − FPR × P(Y=0) × t / (1 − t)

    CLMBR reference drawn as black dashed. Treat-all / treat-none shown as
    gray reference lines in each subplot.
    """
    import math

    eligible, lm_bases, best_clmbr_file, variant_colors, _fusion_tag = \
        _by_lm_setup(metrics, metadata_configs, "rocs", config_filter)

    if not lm_bases:
        return

    prev = test_set_prevalance
    t_grid = np.linspace(0.001, 0.999, 500)
    odds_grid = t_grid / (1 - t_grid)

    def _net_benefit(binary_file):
        fpr, tpr, thresholds = metrics["rocs"][binary_file][0]
        fpr_np = fpr.cpu().numpy() if hasattr(fpr, "cpu") else np.asarray(fpr)
        tpr_np = tpr.cpu().numpy() if hasattr(tpr, "cpu") else np.asarray(tpr)
        thresh_np = thresholds.cpu().numpy() if hasattr(thresholds, "cpu") else np.asarray(thresholds)
        thresh_np = np.clip(thresh_np, 0.001, 0.999)
        tpr_i = np.interp(t_grid, thresh_np[::-1], tpr_np[::-1])
        fpr_i = np.interp(t_grid, thresh_np[::-1], fpr_np[::-1])
        return tpr_i * prev - fpr_i * (1 - prev) * odds_grid

    ncols = 2
    nrows = math.ceil(len(lm_bases) / ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5 * ncols, 4.5 * nrows), squeeze=False)
    #plt.suptitle(f"{plot_name} Decision Curves by Language Model (6-Month Horizon)")

    for ax_idx, lm_base in enumerate(lm_bases):
        ax = axes[ax_idx // ncols][ax_idx % ncols]

        # Reference strategies
        ax.plot(t_grid, prev - (1 - prev) * odds_grid,
                linestyle="--", color="gray", linewidth=1.0, label="Treat All")
        ax.axhline(0, linestyle=":", color="gray", linewidth=1.0, label="Treat None")

        # CLMBR reference
        if best_clmbr_file is not None and best_clmbr_file in metrics["rocs"]:
            mc = eligible[best_clmbr_file]
            clmbr_label, _, _ = mname_mapping_func(model_name(mc), include_tuning=False, include_data=False)
            ax.plot(t_grid, _net_benefit(best_clmbr_file), label=clmbr_label,
                    color="black", linestyle="--", linewidth=1.5)

        for bf, mc in sorted(eligible.items()):
            if get_lm_base(mc) != lm_base or get_model_group(mc) == "clmbr":
                continue
            if bf not in metrics["rocs"]:
                continue
            mname = model_name(mc)
            name_full, _, _ = mname_mapping_func(mname, include_tuning=False, include_data=False)
            tag = _fusion_tag(bf, mc)
            if tag:
                name_full = f"{name_full} ({notes_name_map.get(tag, tag)})"
                color = variant_colors.get(tag, variant_colors["clmbr+language"])
            else:
                color = variant_colors[get_model_group(mc)]
            ax.plot(t_grid, _net_benefit(bf), label=name_full, color=color, linewidth=2.0)

        ax.set_ylim(-prev * 0.1, prev * 1.2)
        ax.set_xlim(0, 1)
        ax.set_title(lm_base)
        ax.set_xlabel("Threshold Probability")
        ax.set_ylabel("Net Benefit")
        ax.legend(loc="upper right", fontsize="small")

    for ax_idx in range(len(lm_bases), nrows * ncols):
        axes[ax_idx // ncols][ax_idx % ncols].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(config.paths.plots_notes,
                             f"{name_prefix}_decision_curves_{config.sql.name}.pdf"))
    plt.close()


def plot_grouped_auprc_curves(config, metrics, metadata_all, metadata_configs,
                               config_filter=None, name_prefix="all", plot_name="All"):
    """AUPRC curves grouped by model type with best-per-group highlighted in color.

    Groups:
      - 'clmbr'         : pure EHR models (FEMRLightningModule)  — solid line
      - 'language'      : notes-only models (NotesSimilarityLightningModule) — dashed
      - 'clmbr+language': fusion models (CombinedLightningModule) — dash-dot

    Within each group the best-AUPRC model is drawn in a distinct color; all
    others are drawn in varying shades of gray.  The fusion variant for
    clmbr+language models (GMU / MulT) is read from the filename suffix that
    is already parsed into the model's notes field.
    """
    import matplotlib.lines as mlines

    if config_filter is not None:
        metadata_configs = {k: v for k, v in metadata_configs.items() if config_filter(v)}

    cmap = plt.colormaps.get("journal_colormap")

    group_linestyles = {"clmbr": "-", "language": "--", "clmbr+language": "-."}
    group_display = {"clmbr": "clmbr", "language": "Language Only", "clmbr+language": "clmbr + Language"}
    group_colors = {
        "clmbr": cmap.colors[0],
        "language": cmap.colors[1],
        "clmbr+language": cmap.colors[2],
    }

    # Collect eligible files and their groups
    eligible = {}
    for binary_file in metrics["prcs"]:
        if binary_file not in metadata_configs:
            continue
        if is_cross_eval(metadata_configs[binary_file]):
            continue
        model_config = metadata_configs[binary_file]
        group = get_model_group(model_config)
        eligible[binary_file] = group

    # Find best AUPRC per group
    best_auprc = {"clmbr": -1.0, "language": -1.0, "clmbr+language": -1.0}
    best_file = {"clmbr": None, "language": None, "clmbr+language": None}
    for binary_file, group in eligible.items():
        val = metrics["auprcs"][binary_file][0][0]
        if val > best_auprc[group]:
            best_auprc[group] = val
            best_file[group] = binary_file

    # Index non-best files per group for gray shade assignment
    non_best = {"clmbr": [], "language": [], "clmbr+language": []}
    for binary_file in sorted(eligible):
        group = eligible[binary_file]
        if binary_file != best_file[group]:
            non_best[group].append(binary_file)

    plt.clf()
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    #plt.suptitle(f"{plot_name} AUPRC Curves")

    for binary_file, prc in dict(sorted(metrics["prcs"].items())).items():
        if binary_file not in eligible:
            continue
        precision, recall, _ = prc[0]
        model_config = metadata_configs[binary_file]
        group = eligible[binary_file]
        mname = model_name(model_config)

        # Build display label; append fusion variant for clmbr+language
        name_full, _, _ = mname_mapping_func(
            mname, include_tuning=model_config.get("zero_shot", False), include_data=False
        )
        notes = model_config.get("notes", "") or ""
        for token, tag in notes_name_map.items():
            if token in notes:
                name_full = f"{name_full} ({tag})"
                break

        is_best = binary_file == best_file[group]
        color = group_colors[group]
        if is_best:
            lw = 2.0
            alpha = 1.0
        else:
            lw = 1.0
            alpha = 0.35

        recall_np = recall.cpu().numpy() if hasattr(recall, "cpu") else np.asarray(recall)
        precision_np = precision.cpu().numpy() if hasattr(precision, "cpu") else np.asarray(precision)
        ax.plot(recall_np, precision_np,
                label=name_full,
                color=color,
                linestyle=group_linestyles[group],
                linewidth=lw,
                alpha=alpha)

    # Build combined legend: model labels + group linestyle guide
    model_handles, model_labels_list = ax.get_legend_handles_labels()
    group_handles = [
        mlines.Line2D([], [], color="black", linestyle=group_linestyles[g],
                      label=group_display[g])
        for g in ("clmbr", "language", "clmbr+language")
    ]
    ax.legend(handles=model_handles + group_handles,
              loc="upper right", fontsize="small")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(os.path.join(config.paths.plots_notes,
                             f"{name_prefix}_grouped_auprc_curves_{config.sql.name}.pdf"))
    plt.close()


def _binary_file_date(binary_file: str) -> str:
    """Return the YYYY-MM-DD date embedded in a binary result filename."""
    return binary_file.split("_")[-2][:10]


def get_lm_base(model_config) -> str | None:
    """Return the short LM backbone name used for subplot grouping.

    Returns None for pure CLMBR models (no language component).
    """
    if get_model_group(model_config) == "clmbr":
        return None
    mname = model_name(model_config)
    if mname in name_mapping:
        model_short, _, _ = name_mapping[mname]
        return model_short
    return mname


def plot_grouped_auprc_curves_by_lm(config, metrics, metadata_all, metadata_configs,
                                     config_filter=None, name_prefix="all", plot_name="All"):
    """AUPRC curves at the 6-month horizon, one subplot per LM backbone.

    Each subplot contains the best CLMBR model as a black dashed reference plus
    the language-only and CLMBR+language variants for that LM.  Only the most
    recent binary file per (model_name, fusion_variant) pair is plotted.
    """
    import math

    eligible, lm_bases, best_clmbr_file, variant_colors, _fusion_tag = \
        _by_lm_setup(metrics, metadata_configs, "prcs", config_filter)

    if not lm_bases:
        return

    # Build subplot grid
    ncols = 2
    nrows = math.ceil(len(lm_bases) / ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5 * ncols, 4.5 * nrows),
                             squeeze=False)
    #plt.suptitle(f"{plot_name} AUPRC Curves by Language Model (6-Month Horizon)")

    for ax_idx, lm_base in enumerate(lm_bases):
        ax = axes[ax_idx // ncols][ax_idx % ncols]

        # CLMBR reference line
        if best_clmbr_file is not None:
            precision, recall, _ = metrics["prcs"][best_clmbr_file][0]
            mc = eligible[best_clmbr_file]
            clmbr_label, _, _ = mname_mapping_func(model_name(mc), include_tuning=False, include_data=False)
            recall_np = recall.cpu().numpy() if hasattr(recall, "cpu") else np.asarray(recall)
            precision_np = precision.cpu().numpy() if hasattr(precision, "cpu") else np.asarray(precision)
            ax.plot(recall_np, precision_np, label=clmbr_label,
                    color="black", linestyle="--", linewidth=1.5)

        # Language-only and combined curves for this LM backbone
        for bf, mc in sorted(eligible.items()):
            if get_lm_base(mc) != lm_base or get_model_group(mc) == "clmbr":
                continue
            precision, recall, _ = metrics["prcs"][bf][0]
            mname = model_name(mc)
            name_full, _, _ = mname_mapping_func(mname, include_tuning=False, include_data=False)

            tag = _fusion_tag(bf, mc)
            if tag:
                name_full = f"{name_full} ({notes_name_map.get(tag, tag)})"

            recall_np = recall.cpu().numpy() if hasattr(recall, "cpu") else np.asarray(recall)
            precision_np = precision.cpu().numpy() if hasattr(precision, "cpu") else np.asarray(precision)
            ax.plot(recall_np, precision_np, label=name_full)

        ax.set_title(lm_base)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper right", fontsize="small")

    # Hide unused axes
    for ax_idx in range(len(lm_bases), nrows * ncols):
        axes[ax_idx // ncols][ax_idx % ncols].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(config.paths.plots_notes,
                             f"{name_prefix}_grouped_auprc_by_lm_{config.sql.name}.pdf"))
    plt.close()


def plot_scaling_with_model_size(config, metrics, metadata_all, metadata_configs,
                                  param_counts_m=None,
                                  config_filter=None, name_prefix="all", plot_name="All"):
    """Scatter plot of AUPRC and AUROC vs. base model parameter count.

    Each model contributes one point — the best (highest) value across all
    matching binary files.  Points are styled by group (clmbr / language /
    clmbr+language) using the same marker/color conventions as the grouped
    AUPRC curve plot.  Models without a known param count are silently skipped.

    Parameters
    ----------
    param_counts_m : dict[str, float | None], optional
        Override or supplement MODEL_PARAM_COUNTS_M.  Keys are model names as
        returned by model_name().  Values are parameter counts in millions.
    """
    if param_counts_m is None:
        param_counts_m = {}
    effective_counts = {**MODEL_PARAM_COUNTS_M, **param_counts_m}

    if config_filter is not None:
        metadata_configs = {k: v for k, v in metadata_configs.items() if config_filter(v)}

    group_markers = {"clmbr": "o", "language": "s", "clmbr+language": "^"}
    group_display = {"clmbr": "clmbr", "language": "Language Only", "clmbr+language": "clmbr + Language"}
    _cycle_colors = [c["color"] for c in plt.rcParams["axes.prop_cycle"]]
    group_colors = {g: _cycle_colors[i] for i, g in enumerate(("clmbr", "language", "clmbr+language"))}

    # Collect best metric per model name (across all binary files)
    best_auprc = {}  # mname → (auprc_mean, ci_lo, ci_hi)
    best_auroc = {}
    model_groups = {}
    model_clmbr_bases = {}  # mname → CLMBR base model name (clmbr+language only)

    for binary_file in metrics["auprcs"]:
        if binary_file not in metadata_configs:
            continue
        if is_cross_eval(metadata_configs[binary_file]):
            continue
        model_config = metadata_configs[binary_file]
        mname = model_name(model_config)
        if effective_counts.get(mname) is None:
            continue

        tag = _fusion_tag(binary_file, model_config.model)
        key = (mname, tag)

        auprc_val = metrics["auprcs"][binary_file][0]  # [mean, ci_lo, ci_hi]
        auroc_val = metrics["aurocs"][binary_file][0]
        if key not in best_auprc or auprc_val[0] > best_auprc[key][0]:
            best_auprc[key] = auprc_val
            best_auroc[key] = auroc_val
            group = get_model_group(model_config)
            model_groups[key] = group
            if group == "clmbr+language":
                clmbr_base = model_config.model.get("ehr", {}).get("new_model_name", None)
                if clmbr_base is not None:
                    model_clmbr_bases[key] = clmbr_base

    def _total_params(key):
        """For clmbr+language models, sum LLM + CLMBR base params."""
        mname, _ = key
        base = effective_counts[mname]
        clmbr_base = model_clmbr_bases.get(key)
        if clmbr_base is not None and effective_counts.get(clmbr_base) is not None:
            return base + effective_counts[clmbr_base]
        return base

    if not best_auprc:
        print("plot_scaling_with_model_size: no models with known param counts; skipping.")
        return

    for met_key, best_vals, met_label in [
        ("auprc", best_auprc, "AUPRC"),
        ("auroc", best_auroc, "AUROC"),
    ]:
        plt.clf()
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        #plt.suptitle(f"{plot_name} {met_label} vs. Model Size")

        import matplotlib.lines as mlines

        for (mname, tag), (mean_val, ci_lo, ci_hi) in sorted(best_vals.items(), key=lambda x: _total_params(x[0])):
            key = (mname, tag)
            group = model_groups[key]
            params = _total_params(key)
            yerr = [[mean_val - ci_lo], [ci_hi - mean_val]]
            name_full, _, _ = mname_mapping_func(mname, include_tuning=False, include_data=False)
            if tag:
                name_full = f"{name_full} ({notes_name_map.get(tag, tag)})"
            ax.errorbar(params, mean_val,
                        yerr=yerr,
                        fmt=group_markers[group],
                        markersize=4,
                        capsize=3,
                        label=name_full)

        all_vals = [(mean_val, ci_lo, ci_hi) for mean_val, ci_lo, ci_hi in best_vals.values()]
        pad = 0.10 * (max(v[2] for v in all_vals) - min(v[1] for v in all_vals))
        ylim = (min(v[1] for v in all_vals) - pad, max(v[2] for v in all_vals) + pad)

        ax.set_xscale("log")
        ax.set_xlabel("Combined Model Backbone Parameters (millions, log scale)")
        ax.set_ylabel(met_label)
        ax.set_ylim(*ylim)

        # Group legend entries
        group_handles = [
            mlines.Line2D([], [], color=group_colors[g], marker=group_markers[g],
                          linestyle="None", label=group_display[g])
            for g in ("clmbr", "language", "clmbr+language")
        ]
        model_handles, _ = ax.get_legend_handles_labels()
        ax.legend(handles=model_handles + group_handles,
                  loc="upper left", fontsize="x-small")

        plt.tight_layout()
        plt.savefig(os.path.join(config.paths.plots_notes,
                                 f"{name_prefix}_scaling_{met_key}_{config.sql.name}.pdf"))
        plt.close()


def plot_horizon_metrics(config, metrics, metadata_all, metadata_configs, config_filter = None, name_prefix = "all"):

    cmap = plt.colormaps.get("journal_colormap")
    # Plot AUPRC and AUROC as a function of days
    lines = defaultdict(lambda: defaultdict(float))  # (metric, cross-task) => horizon => met_val
    dset_name = config.plot.names.get(config.sql.name, config.sql.name)
    max_len = 0
    unique_horizons = set()
    model_notes = {}
    models_with_filtered = set()
    for val in ["aurocs", "auprcs", "resampled_auprcs"]:
        if config_filter is None:
            for binary_file, met_val in metrics[val].items():
                if binary_file not in metadata_configs:
                    continue

                if "filter" in metadata_configs[binary_file]["notes"] and config_filter is None:
                    continue


                line_idxer = (val, is_zero_shot(metadata_configs[binary_file]), model_name(metadata_configs[binary_file]))

                if line_idxer in lines and metadata_configs[binary_file].horizon.upper.days in lines[line_idxer]:
                    # Keep the best AUPRC / AUROC for this horizon
                    if met_val[0] <= lines[line_idxer][metadata_configs[binary_file].horizon.upper.days]:
                        continue

                lines[line_idxer][metadata_configs[binary_file].horizon.upper.days] = met_val[0]
                model_notes[line_idxer] = metadata_configs[binary_file].get("notes", None)
                max_len = max(len(lines[line_idxer]), max_len)
                unique_horizons.add(metadata_configs[binary_file].horizon.upper.days)
        else:
            for binary_file, met_val in metrics[val].items():
                if binary_file not in metadata_configs:
                    continue

                if "filter" in metadata_configs[binary_file]["notes"]:
                    models_with_filtered.add(model_name(metadata_configs[binary_file]))

                line_idxer = (val, metadata_configs[binary_file]["notes"], model_name(metadata_configs[binary_file]))

                if line_idxer in lines and metadata_configs[binary_file].horizon.upper.days in lines[line_idxer]:
                    # Keep the best AUPRC / AUROC for this horizon
                    if met_val[0] <= lines[line_idxer][metadata_configs[binary_file].horizon.upper.days]:
                        continue

                lines[line_idxer][metadata_configs[binary_file].horizon.upper.days] = met_val[0]
                model_notes[line_idxer] = metadata_configs[binary_file].get("notes", None)
                max_len = max(len(lines[line_idxer]), max_len)
                unique_horizons.add(metadata_configs[binary_file].horizon.upper.days)

    lines = dict(sorted(lines.items()))
    horizon_counts = len(unique_horizons)

    #
    for met_sel, met_name in [("auprcs", "AUPRC"), ("aurocs", "AUROC")]:
        counter = defaultdict(int)
        plt.clf()
        fig, ax = plt.subplots(1, 1)
        #plt.suptitle(f"{met_name} vs. Prediction Horizon")
        if horizon_counts > 1:
            for (metric, zs, mname), horizons in lines.items():
                if met_sel != metric or len(horizons) < max_len:
                    continue
                #ax[ax_i].set_title("Internally Trained" if not cross_eval else "Externally Trained")
                if zs:
                    ax.set_xlabel("Horizon (months)")
                ax.set_ylabel("AUC")
                horizons_sorted = {k // 30: horizons[k] for k in sorted(horizons.keys())} # ascending
                if mname not in counter:
                    counter[mname] = len(counter)
                x, yerr = zip(*horizons_sorted.items())
                yerr = np.stack(yerr)
                if len(yerr.shape) == 1:
                    ax.errorbar(x, yerr, label=mname,
                                      color=cmap.colors[hash(mname) % len(cmap.colors)], marker="o", linestyle="-",
                                      markersize=5)
                else:
                    ymid = yerr[:, 0]
                    ybnd = (yerr[:, 2] - ymid).T # symmetrical
                    ax.errorbar(x, ymid, yerr=ybnd, label=mname, color=cmap.colors[hash(mname) % len(cmap.colors)], linestyle="-", markersize=5)
                ax.legend()
            ax.set_xticks(list(horizons_sorted.keys()))
        else:
            bars = []
            error_bars = {}
            for (metric, zs, mname), horizons in lines.items():
                if met_sel != metric or len(horizons) < max_len:
                    continue
                values = horizons[next(iter(horizons))]
                full_name, tuning, data = mname_mapping_func(mname, include_tuning=True, include_data=False)
                bars.append({
                    "Model Name": full_name,
                    "AUC": values[0],
                    "Mode": ("Zero-Shot" if zs else "Fine-Tuned") + f" ({data})"
                })
                error_bars[values[0]] = (values[1], values[2])
            bars = pd.DataFrame(bars).sort_values(by="AUC", ascending=False).drop_duplicates("Model Name", keep="first")
            sns.barplot(data=bars, x="Mode", hue="Model Name", y="AUC",
                        errorbar=lambda x: error_bars[x],
                        ax=ax, palette="journal_colormap")
            if met_sel == "aurocs":
                ax.set_ylim(0.5, 1.0)
            # Add random classifier line
        #for ax_i in [0, 1]:

        plt.savefig(os.path.join(config.paths.plots_notes, f"{name_prefix}_horizon_{met_sel}_curves_{config.sql.name}.pdf"))
        plt.close()

    # Extra for just AUPRC over baseline prevalance
    auprc_met_name = ("auprcs", "AUPRC")# if config_filter is not None else ("resampled_auprcs", "Resampled AUPRC")
    for met_sel, met_name in [auprc_met_name]:
        for cross_eval_group in [True, False]:
            counter = defaultdict(int)
            plt.clf()
            fig, ax = plt.subplots(1, 1)
            cross_eval_title = "Internally Trained" if not cross_eval_group else "Externally Trained"
            ax.set_ylabel("AUPRC")
            if horizon_counts > 1 and False:
                ax.set_xlabel("Horizon (months)")
                #plt.suptitle(f"{met_name} vs. Prediction Horizon")# ({dset_name}, {cross_eval_title})")
                for (metric, cross_eval, mname), horizons in lines.items():
                    if mname == "dcm-base-paper":
                        continue
                    if met_sel != metric or len(horizons) < max_len:
                        continue
                    if cross_eval != cross_eval_group:
                        continue
                    # ax_i = int(cross_eval)
                    # ax.set_title("$\\bf{a)}$ Internally Trained" if not cross_eval else "$\\bf{b)}$ Externally Trained")
                    horizons_sorted = {k // 30: np.array(horizons[k]) for k in sorted(horizons.keys())} # ascending
                    x, yerr = zip(*horizons_sorted.items())
                    yerr = np.stack(yerr)
                    counter[cross_eval] += 1
                    if len(yerr.shape) == 1:
                        ax.errorbar(x, yerr, label=mname,
                                          color=cmap.colors[hash(mname) % len(cmap.colors)], marker="o", linestyle="-",
                                          markersize=5)
                    else:
                        ymid = yerr[:, 0]
                        ybnd = (yerr[:, 2] - ymid).T # symmetrical
                        ax.errorbar(x, ymid, yerr=ybnd, label=mname, color=cmap.colors[hash(mname) % len(cmap.colors)], linestyle="-", markersize=5)
                baseline_1 = [1 for _ in range(len(horizons_sorted))]
                # for ax_i in [0, 1]:
                ax.plot(list(horizons_sorted.keys()), baseline_1, label="Random Classifier", color="red",
                        linestyle="--")
                ax.set_xticks(list(horizons_sorted.keys()))
                ax.legend()
            else:
                #plt.suptitle(f"{met_name} by Model Mode")# ({dset_name}, {cross_eval_title})")
                bars = []
                error_bars = {}
                for (metric, zs, mname), horizons in lines.items():
                    if met_sel != metric:
                        continue
                    if config_filter is not None and mname not in models_with_filtered:
                        continue
                    values = horizons[180]
                    full_name, tuning, data = mname_mapping_func(mname, include_tuning=True, include_data=False)
                    bar_data = {
                        "Model Name": full_name,
                        "AUC": values[0],
                        "Mode": ("Zero-Shot" if zs else "Fine-Tuned") + f" ({data})"
                    }
                    if config_filter:
                        if not isinstance(zs, str):
                            continue
                        bar_data["Mode"] = notes_name_map.get(model_notes.get((metric, zs, mname), "null"), "All")
                    bars.append(bar_data)
                    error_bars[values[0]] = (values[1], values[2])
                bars = pd.DataFrame(bars).sort_values(by="AUC", ascending=False).drop_duplicates(["Model Name", "Mode"], keep="first")
                sns.barplot(data=bars, x="Mode", hue="Model Name", y="AUC", errorbar=lambda x: error_bars[x], ax=ax, palette="journal_colormap")

            ce_suffix = "_ce" if cross_eval_group else ""
            plt.savefig(os.path.join(config.paths.plots_notes, f"{name_prefix}_bp_horizon_{met_sel}_curves_{config.sql.name}{ce_suffix}.pdf"))
            plt.close()

def plot_characteristic_categorical(config, result_selected, metadata_selected, metadata_configs_selected, pq_table, column_name, other_pq_tables):
    # Get unique values for column
    column_name = column_name.decode("utf-8")
    value_remap = None
    unk_value = "Unknown"
    if column_name == "std_insurance_type":
        # Map the insurance types:
        unk_value = "Other/Other Public/Unknown/Research/Dental"
        value_remap = {
            "DENTAL": unk_value,
            "SELFPAY": "Self Pay",
            "MEDICARE": "Medicare",
            "OTHERPUBLIC": unk_value,
            "PRIVATE": "Private",
            "OTHER": unk_value,
            "MEDICAID": "Medicaid",
            "RESEARCH": unk_value,
            "UNKNOWN": unk_value
        }
    elif column_name == "race_source_value":
        unk_value = "Unknown/Other/Unable to Answer"
        value_remap = {
            "Unable to Answer": unk_value,
            "Other": unk_value,
            "Unknown": unk_value,
            "Asian": "Asian/American Indian or Alaska Native/Other Pacific Islander",
            "American Indian or Alaska Native": "Asian/American Indian or Alaska Native/Other Pacific Islander",
            "Other Pacific Islander": "Asian/American Indian or Alaska Native/Other Pacific Islander",
            "White": "White",
            "Black or African American": "Black or African American",
        }
    elif column_name == "ethnicity_source_value":
        unk_value = "Unknown/Declined/Unable to Answer"
        value_remap = {
            "Unable to Answer": unk_value,
            "Declined": unk_value,
            "Unknown": unk_value,
            "Non-Hispanic": "Non-Hispanic",
            "Hispanic": "Hispanic",
        }
    elif column_name == "std_race":
        unk_value = "998"
        # value_remap = {
        #     "101": "White/Hispanic/Latino",
        #     "203": "African American",
        #     "462": "Asian",
        #     "613": "Hispanic/Latino",
        #     "699": unk_value,
        #     "998": unk_value
        # }
    elif column_name == "tobacco_use" and config.sql.name == "merative":
        value_remap = {
            "tobacco_passive": "Yes/Passive Yes",
            "tobacco_y": "Yes/Passive Yes",
            "tobacco_unknown": "Unknown",
            "tobacco_quit": "Quit",
            "tobacco_passive_no": "No/Passive No",
            "tobacco_n": "No/Passive No"
        }
    elif column_name == "tobacco_use" and config.sql.name == "bjc":
        value_remap = {
            "Former": "Former",
            "Unknown": "Unknown",
            "Chewing Nicotine-containing Substances Tobacco~Resolved": "Former",
            "Chews tobacco~Active": "Current",
            "Former smokeless tobacco use~Active": "Former",
            "Never": "Never",
            "Current": "Current",
            "Uses chewing tobacco~Active": "Current",
            "Uses chewing tobacco~Resolved": "Former",
            "Chewing Nicotine-containing Substances Tobacco~Active": "Current",
        }
    elif column_name == "alcohol_use":
        unk_value = "Not Asked/Defer/NS/Unknown"
        value_remap = {
           "Not Asked": unk_value,
           "Defer": unk_value,
           "NS": unk_value,
           "Yes": "Yes",
           "Not Currently": "Not Currently",
           "No": "No",
           "Never": "Never",
        }
    elif column_name == "payer_concept_name":
        value_remap = {
            "Managed Care, Unspecified": "Private",
            "Medicare": "Medicare",
            "Medicare Managed Care": "Medicare",
            "Blue Cross Managed Care": "Private",
            "Medicaid": "Medicaid",
            "Private Health Insurance": "Private",
            "Private Health Insurance - Indemnity": "Private",
            "Medicaid Managed Care": "Medicaid",
            "Managed Care Preferred Provider Organization (PPO)": "Private",
            "Medicare supplemental policy (as second payer)": "Private",
            "Managed Care Health Management Organization (HMO)": "Private",
            "Miscellaneous Program": "Other",
            "Military Treatment Facility - TRICARE For Life (TFL)": "Other Public",
            "Worker's Compensation": "Other",
            "Department of Veterans Affairs": "Other Public",
            "DoD TRICARE Prime - Health Management Organization (HMO)": "Other Public",
            "VA Civilian Health and Medical Program for the VA (CHAMPVA)": "Other Public",
        }
    elif column_name in ("std_gender", "gender_source_value", "gender"):
        unk_value = None  # Exclude patients with unknown gender rather than grouping them

    if value_remap is not None:
        pq_table = pq_table.with_columns(
            (polars.col(column_name).str.strip_chars().replace(value_remap).alias(column_name))
        )
    if unk_value is not None:
        pq_table = pq_table.with_columns(
            (polars.col(column_name).fill_null(unk_value).alias(column_name))
        )

    unique_values = pq_table[column_name].unique().to_list()
    unique_values = [x for x in unique_values if x is not None and (unk_value is not None or x != "Unknown")]
    metrics_agg = defaultdict(dict)
    result_selected_polars = polars.from_arrow(result_selected)

    if column_name == "std_insurance_type" or column_name == "payer_concept_name":
        encounter_count_polars = other_pq_tables["encounter_count.pq"]
        token_count_polars = other_pq_tables["token_count.pq"]

    sub_res = []
    whole_set_indices = pq_table.filter(polars.col(config.sql.export.patient_id).is_in(result_selected_polars["id"]))[config.sql.export.patient_id]
    pos_ids = pq_table.filter(polars.col(config.sql.export.patient_id).is_in(result_selected_polars.filter(polars.col("labels") == 1)["id"]))[config.sql.export.patient_id]
    neg_ids = pq_table.filter(polars.col(config.sql.export.patient_id).is_in(result_selected_polars.filter(polars.col("labels") == 0)["id"]))[config.sql.export.patient_id]

    for uv in unique_values:
        # Get the indices of the patients with this value
        indices = pq_table.filter(polars.col(column_name).eq(uv))[config.sql.export.patient_id]
        # Copy of results with only these indices
        result_selected_filtered = result_selected_polars.filter(polars.col("id").is_in(indices))
        if len(result_selected_filtered) == 0:
            continue
        # Compute the AUROC for this subset
        result_selected_filtered_arrow = {column_name: result_selected_filtered.to_arrow()}
        metrics = aggregate_binary_outcomes(config, result_selected_filtered_arrow, metadata_selected, metadata_configs_selected, print_table=False)
        metrics_agg["n"][uv] = len(result_selected_filtered_arrow[column_name])
        metrics_agg["prevalence"][uv] = np.sum(result_selected_filtered_arrow[column_name]["labels"])
        sub_res.append({
            "Group": f"{column_name}",
            "Subgroup": uv,
            "Overall": len(result_selected_filtered_arrow[column_name]) / len(whole_set_indices),
            "DCM+": len(result_selected_filtered.filter(polars.col("id").is_in(pos_ids))) / len(pos_ids),
            "DCM-": len(result_selected_filtered.filter(polars.col("id").is_in(neg_ids))) / len(neg_ids),
        })
        if column_name == "std_insurance_type" or column_name == "payer_concept_name":
            encounter_uv = encounter_count_polars.filter(polars.col(config.sql.export.patient_id).is_in(indices))
            encounter_counts = encounter_uv["encounter_count"].mean()
            encounter_std = encounter_uv["encounter_count"].std()
            metrics_agg["encounter_count"][uv] = f"{encounter_counts:.4g} (+/- {encounter_std:.4g})"
            oov_uv = token_count_polars.filter(polars.col(config.sql.export.patient_id).is_in(indices))
            oov_ratio = oov_uv["oov_ratio"].mean()
            oov_std = oov_uv["oov_ratio"].std()
            metrics_agg["oov_ratio"][uv] = f"{oov_ratio:.4g} (+/- {oov_std:.4g})"


        for metric in metrics:
            # Skip metrics that are not scalars
            if metric == "sample_count":
                continue
            if len(metrics[metric][column_name]) == 0:
                continue
            if isinstance(metrics[metric][column_name][0], Sequence):
                if metric in ["auprcs", "aurocs", "cal_errors"]:
                    metrics_agg[metric][uv] = metrics[metric][column_name][0][0]
                else:
                    continue
            else:
                metrics_agg[metric][uv] = metrics[metric][column_name][0]

    # Convert to DataFrame
    df = pd.DataFrame(metrics_agg).reset_index(names=[column_name])
    df.to_csv(os.path.join(config.paths.plots_notes, f"{column_name}_{config.aggregate_by_patient_characteristics}_metrics.csv"))

    # Plot each metric as a separate file matching the binned plot layout
    selected_metrics = config.plot.metrics
    color_a = "#215732"
    color_b = "#BA0C2F"
    col_name_str = config.plot.names.get(column_name, column_name)

    bar_width = 0.35
    for sel_metric in selected_metrics:
        if sel_metric not in df.columns:
            continue
        fig, ax = plt.subplots()
        sns.barplot(df, x=column_name, y="n", ax=ax, alpha=0.5, color=color_a, width=bar_width)
        for bar in ax.patches:
            bar.set_x(bar.get_x() - bar_width / 2)
        ax.set_xlabel(col_name_str)
        ax.set_ylabel(config.plot.names.get("n", "n"), color=color_a)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=90)
        ax2 = ax.twinx()
        ax2.set_ylabel(config.plot.names.get(sel_metric, sel_metric), color=color_b)
        sns.barplot(df, x=column_name, y=sel_metric, ax=ax2, alpha=0.7, color=color_b, width=bar_width)
        for bar in ax2.patches:
            bar.set_x(bar.get_x() + bar_width / 2)
        #plt.title(config_subtitle(config, metadata_configs_selected, binary_file=config.aggregate_by_patient_characteristics))
        #plt.suptitle(f"{col_name_str} vs. {config.plot.names.get(sel_metric, sel_metric)}")
        plt.tight_layout()
        plt.savefig(os.path.join(config.paths.plots_notes, f"{column_name}_{sel_metric}_{config.aggregate_by_patient_characteristics}.pdf"))
        plt.close()

    return sub_res




def plot_characteristic_set(config, result_selected, metadata_selected, metadata_configs_selected, pq_table, column_name):
    # Get unique values for column
    column_name = column_name.decode("utf-8")
    unique_values = pq_table[column_name].explode().unique().to_list()
    unique_values = [x for x in unique_values]
    metrics_agg = defaultdict(dict)
    result_selected_polars = polars.from_arrow(result_selected)
    sub_res = []
    for uv in unique_values:
        # Get the indices of the patients with this value
        indices = pq_table.filter(polars.col(column_name).list.contains(uv))[config.paths.merative_identifier]
        # Copy of results with only these indices
        result_selected_filtered = result_selected_polars.filter(polars.col("id").is_in(indices))
        if len(result_selected_filtered) == 0:
            continue
        # Compute the AUROC for this subset
        result_selected_filtered = {column_name: result_selected_filtered.to_arrow()}
        metrics = aggregate_binary_outcomes(config, result_selected_filtered, metadata_selected, metadata_configs_selected, print_table=False)
        metrics_agg["n"][uv] = len(result_selected_filtered[column_name])
        metrics_agg["prevalence"][uv] = np.sum(result_selected_filtered[column_name]["labels"]) / len(result_selected_filtered[column_name])
        sub_res.append({
            "Group": f"{column_name}",
            "Subgroup": uv,
            "Overall": len(result_selected_filtered[column_name]),
            "DCM+": np.sum(result_selected_filtered[column_name]["labels"]) / len(result_selected_filtered[column_name])
        })
        for metric in metrics:
            # Skip metrics that are not scalars
            if isinstance(metrics[metric][column_name][0], Sequence):
                if metric in ["auprcs", "aurocs", "cal_errors"]:
                    metrics_agg[metric][uv] = metrics[metric][column_name][0][0]
                else:
                    continue
            else:
                metrics_agg[metric][uv] = metrics[metric][column_name][0]

    # Convert to DataFrame
    df = pd.DataFrame(metrics_agg)
    df.to_csv(os.path.join(config.paths.plots_notes, f"{column_name}_{config.aggregate_by_patient_characteristics}_metrics.csv"))
    return sub_res


def plot_characteristic_bins(config, result_selected, metadata_selected, metadata_configs_selected, pq_table, column_name, other_pq_tables):
    # Get unique values for column
    result_selected_polars = polars.from_arrow(result_selected)
    column_name = column_name.decode("utf-8")
    if column_name == "encounter_first_neurosurgery_ts":
        return
    if pq_table[column_name].dtype == polars.Duration:
        pq_table = pq_table.with_columns(polars.col(column_name).dt.total_days().clip(1, 365 * 100)) # Clip to 100 years of data
    if pq_table[column_name].dtype == polars.String:
        # Try casting to float
        try:
            pq_table = pq_table.with_columns(polars.col(column_name).cast(polars.Float64))
        except (polars.exceptions.ComputeError, polars.exceptions.InvalidOperationError) as _:
            print(f"Skipping {column_name}")
            return
    # Assume the distribution is log-normal, find the bins

    if column_name == "bmi":
        breakpoint_upper = np.arange(17.5, 50, 2.5)
        breakpoint_lower = breakpoint_upper - 2.5
    elif column_name == "age":
        breakpoint_upper = np.arange(40, 90, 10)
        breakpoint_lower = breakpoint_upper - 10
    elif column_name == "encounter_count_neurosurgery":
        breakpoint_upper = [1, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100]
        breakpoint_lower = [0] + breakpoint_upper[:-1]
    elif column_name == "encounter_count":
        breakpoint_upper = [10, 30, 50, 100, 200, 300, 500, 1000]
        breakpoint_lower = [0] + breakpoint_upper[:-1]
    elif column_name == "token_count":
        breakpoint_upper = [10, 50, 100, 500, 1000, 5000, 10000]
        breakpoint_lower = [0] + breakpoint_upper[:-1]
    elif "note_count_neuro" in column_name:
        breakpoint_upper = [1, 5, 10, 25]
        breakpoint_lower = [0] + breakpoint_upper[:-1]
    elif "note_count" in column_name:
        breakpoint_upper = [10, 50, 100, 500, 1000]
        breakpoint_lower = [0] + breakpoint_upper[:-1]
    elif "note_length" in column_name:
        breakpoint_upper = [1000, 2500, 5000, 7500]
        breakpoint_lower = [0] + breakpoint_upper[:-1]
    elif pq_table[column_name].dtype == polars.Int64:
        # breakpoint_upper = pq_table[column_name].clip(1, sys.maxsize).log().hist(bin_count=10)[
        #     "break_point"].exp().clip(10, sys.maxsize)
        mean = pq_table[column_name].log().mean()
        std = pq_table[column_name].log().std()
        breakpoint_upper = np.logspace(mean - 2 * std, mean + 2 * std, 20).astype(np.int64)
        breakpoint_upper = breakpoint_upper.tolist()
        breakpoint_lower = [0] + breakpoint_upper[:-1]
    elif pq_table[column_name].dtype == polars.Float64:
        mean = pq_table[column_name].mean()
        std = pq_table[column_name].std()
        breakpoint_upper = np.linspace(mean - 2 * std, mean + 2 * std, 20)
        breakpoint_upper = list(breakpoint_upper)
        breakpoint_lower = [0] + breakpoint_upper[:-1]

    pos_values = result_selected_polars.filter(polars.col("labels") == 1)["id"]
    neg_values = result_selected_polars.filter(polars.col("labels") == 0)["id"]
    pos_ratio = pq_table.filter(polars.col(config.sql.export.patient_id).is_in(pos_values))[column_name]
    neg_ratio = pq_table.filter(polars.col(config.sql.export.patient_id).is_in(neg_values))[column_name]
    pos_ratio_mean = pos_ratio.mean()
    neg_ratio_mean = neg_ratio.mean()
    overall_mean = pq_table[column_name].mean()
    overall_std = pq_table[column_name].std()
    pos_ci = scipy.stats.t.interval(0.95, len(pos_ratio) - 1, loc=pos_ratio_mean, scale=scipy.stats.sem(pos_ratio))
    neg_ci = scipy.stats.t.interval(0.95, len(neg_ratio) - 1, loc=neg_ratio_mean, scale=scipy.stats.sem(neg_ratio))
    overall_ci = scipy.stats.t.interval(0.95, len(pq_table) - 1, loc=overall_mean, scale=scipy.stats.sem(pq_table[column_name]))
    ttest = scipy.stats.ttest_ind(pos_ratio, neg_ratio)
    if "note" in column_name:

        print(f"| Overall  {column_name} nobs: {len(pq_table)} mean: {overall_mean} std: {overall_std} ci: {overall_ci}")
        print(f"| Positive {column_name} nobs: {len(pos_ratio)} mean: {pos_ratio_mean} std: {pos_ratio.std()} ci: ({pos_ci})")
        print(f"| Negative {column_name} nobs: {len(neg_ratio)} mean: {neg_ratio_mean} std: {neg_ratio.std()} ci: ({neg_ci})")
        print(f"| p-value: {ttest.pvalue}")
        pass

    # if column_name in ["token_count"]:
    #     # Count the number above the context length:
    #     context_length = 5952
    #     percent_pos = sum(pq_table.filter(polars.col(config.sql.export.patient_id).is_in(pos_values))[column_name] > context_length) / len(pos_values)
    #     percent_neg = sum(pq_table.filter(polars.col(config.sql.export.patient_id).is_in(neg_values))[column_name] > context_length) / len(neg_values)
    #     percent_tot = sum(pq_table[column_name] > context_length) / len(pq_table)
    #     print(f"Percent of positive notes above context length: {percent_pos}")
    #     print(f"Percent of negative notes above context length: {percent_neg}")
    #     print(f"Percent of all notes above context length: {percent_tot}")

    sub_res = [{
        "Group": column_name,
        "Subgroup": "All",
        "Overall": f"{overall_mean:.4g} ({overall_ci[0]:.4g}, {overall_ci[1]:.4g})",
        "DCM+": f"{pos_ratio_mean:.4g} ({pos_ci[0]:.4g}, {pos_ci[1]:.4g})",
        "DCM-": f"{neg_ratio_mean:.4g} ({neg_ci[0]:.4g}, {neg_ci[1]:.4g})",
        "p": ttest.pvalue
    }]


    metrics_agg = defaultdict(dict)


    for uv in zip(breakpoint_lower, breakpoint_upper):
        # Get the indices of the patients with this value
        indices = pq_table.filter(polars.col(column_name).is_between(*uv, closed="right"))[config.sql.export.patient_id]
        # Copy of results with only these indices
        result_selected_filtered = result_selected_polars.filter(polars.col("id").is_in(indices))

        if len(result_selected_filtered) == 0 or result_selected_filtered["labels"].sum() == 0:
            continue
        # Compute the AUROC for this subset
        result_selected_filtered = {column_name: result_selected_filtered.to_arrow()}
        metrics = aggregate_binary_outcomes(config, result_selected_filtered, metadata_selected, metadata_configs_selected, print_table=False)
        metrics_agg["n"][uv] = len(result_selected_filtered[column_name])
        metrics_agg["prevalence"][uv] = np.sum(result_selected_filtered[column_name]["labels"]) / len(result_selected_filtered[column_name])

        for metric in metrics:
            # Skip metrics that are not scalars
            if metric == "sample_count":
                continue
            if isinstance(metrics[metric][column_name][0], Sequence):
                if metric in ["auprcs", "aurocs", "cal_errors"]:
                    metrics_agg[metric][uv] = metrics[metric][column_name][0][0]
                else:
                    continue
            else:
                metrics_agg[metric][uv] = metrics[metric][column_name][0]

    if len(metrics_agg) == 0:
        return sub_res

    # Convert to DataFrame
    df = pd.DataFrame(metrics_agg)
    # Rename index columns
    df = df.reset_index(names=["lower", "upper"])
    df.to_csv(os.path.join(config.paths.plots_notes, f"{column_name}_{config.aggregate_by_patient_characteristics}_metrics.csv"))

    # Plot the metrics side by side in a bar chart
    selected_metrics = config.plot.metrics
    cmap = plt.colormaps.get("tab10")
    color_a = "#215732"
    color_b = "#BA0C2F"

    if "note" in column_name:
        col_name_str = col_name_to_nice_name(column_name, postfix_only=False)
    else:
        col_name_str = config.plot.names.get(column_name, column_name)
    for sel_metric in selected_metrics:
        fig, ax = plt.subplots()
        sns.barplot(df, x="upper", y="n", ax=ax, alpha=0.5, color=color_a)
        ax.set_xlabel(f"{col_name_str}")
        ax.set_ylabel(config.plot.names.get("n", "n"), color=color_a)
        # Set x-ticks to two significant figures
        ax.set_xticklabels([f"({l:.3g}, {u:.4g}]" for l, u in zip(df["lower"], df["upper"])], rotation=90)
        ax2 = ax.twinx()
        ax2.set_ylabel(config.plot.names.get(sel_metric, sel_metric), color=color_b)
        sns.lineplot(df[sel_metric], ax=ax2, marker="o", sort=False, color=color_b)
        #plt.title(config_subtitle(config, metadata_configs_selected, binary_file=config.aggregate_by_patient_characteristics))
        #plt.suptitle(f"{col_name_str} vs. {config.plot.names.get(sel_metric, sel_metric)}")
        plt.tight_layout()
        plt.savefig(os.path.join(config.paths.plots_notes, f"{column_name}_{sel_metric}_{config.aggregate_by_patient_characteristics}.pdf"))

    return sub_res

def plot_feature_importance(config, feature_attributions, name_scorings, metadata_all, metadata_configs, config_filter = None, name_prefix = "all", ontology=None):
    if config_filter is not None:
        metadata_configs = {k: v for k, v in metadata_configs.items() if config_filter(v)}

    feature_attributions = {k: (k, polars.read_parquet(os.path.join(config.paths.results_notes, k))) for k, v in feature_attributions}
    name_scorings = {k: (k, polars.read_parquet(os.path.join(config.paths.results_notes, k))) for k, v in name_scorings}


    # Plot tables of most important features
    def get_desc(code):
        res = ontology.get_description(code)
        if res is None:
            return code
        return str(res)

    if os.path.exists(os.path.join(config.paths.plots_notes, f"feature_importance.xlsx")):
        os.remove(os.path.join(config.paths.plots_notes, f"feature_importance.xlsx"))

    seen_workbooks = set()
    with xlsxwriter.Workbook(os.path.join(config.paths.plots_notes, f"feature_importance.xlsx"), {'nan_inf_to_errors': True}) as workbook:
        for (fa_metadata, feature_attribution) in feature_attributions.values():
            # Join the two tables by the feature name
            #feature_attribution = feature_attribution.filter(polars.col("n+") > 100)
            # Add column of prevalance compared to the total population
            if "n+" in feature_attribution.columns and "n-" in feature_attribution.columns:
                feature_attribution = feature_attribution.with_columns(
                    (polars.col("n+") / polars.col("n-")).alias("prevalence")
                )
                # if config.sql.name == "merative":
                #     feature_attribution = feature_attribution.filter((polars.col("prevalence") >= 0.01) & (polars.col("n+") > 10))
                # elif config.sql.name == "bjc":
                #     feature_attribution = feature_attribution.filter((polars.col("prevalence") >= 0.001) & (polars.col("n+") > 1))
                feature_attribution = feature_attribution.sort("attrib_1_mean", descending=True)
                # Map the remaining features to their names
            else:
                #feature_attribution = feature_attribution.sort("attrib_1_mean", descending=True)
                continue
            try:
                if ontology is not None:
                    feature_attribution = feature_attribution.with_columns(
                        (polars.col("code").map_elements(get_desc).alias("name"))
                    )
            except polars.exceptions.ComputeError as _: # TODO: Remove
                print(f"Broken attribution at {fa_metadata}")
            except polars.exceptions.ShapeError as _:
                print("Shape error")

            mdata_name = fa_metadata.replace("_attributions", "_eval")
            if mdata_name not in metadata_configs:
                continue
            mdata = metadata_configs[mdata_name]
            mdata_subtitle = config_subtitle(config, mdata, no_dataset=True)# Save

            if len(feature_attribution) == 0:
                continue

            # Barchart plot
            # plt.clf()
            # plt.rcParams["savefig.dpi"] = 300
            # plt.rcParams["figure.figsize"] = (8, 6)
            # fig, ax = plt.subplots()
            # n_plot_feats = 20
            # if "name" in feature_attribution:
            #     names = feature_attribution["name"].to_list()
            # else:
            #     names = feature_attribution["code"].to_list()
            # attrs = feature_attribution["attrib_1_mean"].to_list()
            # names, attrs = zip(*filter(lambda x: x[1] != 0, zip(names, attrs)))
            # # Escape latex characters
            # names = [re.sub(r"([_&%$#])", r"\\\1", x).strip() for x in names]
            # # Truncate names
            # names = [(f"{x[:30]}..." if len(x) > 30 else x) for x in names]
            # y_vals = np.arange(len(names[:n_plot_feats]))
            # y_text = names[:n_plot_feats][::-1]
            # x_values = attrs[:n_plot_feats][::-1]
            # ax.barh(y_vals, x_values)
            # ax.set_yticks(y_vals)
            # ax.set_yticklabels(y_text)
            # ax.set_xlabel("Mean Feature Importance")
            # ax.set_ylabel("Feature Name")
            # ax_title = f"Feature Importance ({config_subtitle(config, mdata, no_dataset=False).replace(' - ', ', ')})"
            # ax.set_title(ax_title)
            # plt.tight_layout()
            # plt.savefig(os.path.join(config.paths.plots_notes, f"{fa_metadata}_feature_importance.pdf"))
            table_name = mdata_subtitle.replace(r" ", "") + "_" + str(len(seen_workbooks))
            seen_workbooks.add(table_name)

            feature_attribution.write_csv(os.path.join(config.paths.plots_notes, f"{table_name}_feature_importance.csv"))

            # Print the top 10 features
            with polars.Config(tbl_rows=30, tbl_width_chars=300, fmt_str_lengths=150, float_precision=3, tbl_formatting="ASCII_HORIZONTAL_ONLY"):
                print(mdata_subtitle)
                print(feature_attribution.head(40))



    # Iterate through all permutations
    # for (fa_name, feature_attribution), (ns_name, name_scoring) in itertools.product(feature_attributions.values(), name_scorings.values()):
    #     # Join the two tables by the feature name
    #     transposed_name_scoring = name_scoring.transpose(header_name="code", include_header=True).rename({"column_0": "code_score"})
    #     joined_table = feature_attribution.join(transposed_name_scoring, on="code", how="inner")
    #
    #     # Plot the feature importance as a function of the feature score
    #     plt.clf()
    #     fig, ax = plt.subplots()
    #     attributions = scipy.stats.zscore(joined_table["attrib_1_mean"].to_numpy())
    #     name_score_standard = scipy.stats.zscore(joined_table["code_score"].to_numpy())
    #     ax.scatter(name_score_standard, attributions)
    #     ax.set_ylabel("Standardized Ablation Score")
    #     ax.set_xlabel("Standardized LM Name Score")
    #     ax.axhline(0, color="black", linestyle="--")
    #     ax.axvline(0, color="black", linestyle="--")
    #     nice_model_name = fa_name.replace("_attributions.parquet", "")
    #     nice_score_name = ns_name.replace("_feature_score.parquet", "")
    #     plt.title(f"{nice_model_name} Feature Importance vs. {nice_score_name} Name Score")
    #     plt.savefig(os.path.join(config.paths.plots_notes, f"{nice_model_name}_feature_importance_{nice_score_name}.png"))
    #     plt.close(fig)


def plot_note_statistics(config, pq_tables, pq_table_metas):
    note_stats_labels = polars.DataFrame(pq_tables["note_statistics.pq"]).join(polars.DataFrame(pq_tables["label_condensed.pq"]), on="person_id")

    # Box plot on note_count, note_count_6mo, note_count_1yr, note_count_after
    def box_plot(group_name, group):
        count_frame = note_stats_labels.select(group + ["label"])
        count_frame = count_frame.rename(col_name_to_nice_name)
        count_frame = count_frame.unpivot(
            on = [col_name_to_nice_name(x) for x in group],
            index = ["label"],
            variable_name = "note_time",
            value_name = "note_count"
        ).filter(polars.col("note_count") > 0)
        plt.clf()
        fig, ax = plt.subplots(figsize=(10, 10))
        sns.violinplot(count_frame.to_pandas(), x="note_count", y="note_time", ax=ax, hue="label", log_scale=True, inner="quart")
        ax.set_ylabel("Note Time Window")
        ax.set_xlabel("Number of Notes")
        ax.set_yticklabels([textwrap.fill(t.get_text(), width=15) for t in ax.get_yticklabels()])
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles=handles, labels=["Negative", "Positive"], title="CSM Status")
        #plt.title(f"Distribution of {col_name_to_nice_name(group_name, postfix_only=False)} by Time Window and Label")
        plt.savefig(os.path.join(config.paths.plots_notes, f"{group_name}_barplot_{config.sql.name}.pdf"))

    box_plot("note_count", ["note_count_before", "note_count_6mo", "note_count_1yr", "note_count_2yr", "note_count_after", "note_count_neuro", "note_count_neuro_6mo"])
    box_plot("note_length_words_tot", ["note_length_words_6mo_tot", "note_length_words_1yr_tot", "note_length_words_2yr_tot", "note_length_words_after_tot", "note_length_words_neuro_tot", "note_length_words_neuro_6mo_tot"])
    box_plot("note_length_words_avg", ["note_length_words_6mo_avg", "note_length_words_1yr_avg", "note_length_words_2yr_tot", "note_length_words_after_avg", "note_length_words_neuro_avg", "note_length_words_neuro_6mo_avg"])
    # box_plot("note_count", ["note_count", "note_count_6mo", "note_count_1yr", "note_count_2yr", "note_count_after"])
    # box_plot("note_length_words_tot", ["note_length_words_tot", "note_length_words_6mo_tot", "note_length_words_1yr_tot", "note_length_words_2yr_tot", "note_length_words_after_tot"])
    # box_plot("note_length_words_avg", ["note_length_words_avg", "note_length_words_6mo_avg", "note_length_words_1yr_avg", "note_length_words_2yr_tot", "note_length_words_after_avg"])

    # Iterate through all statistics, calculate confidence intervals.
    output_rows = []
    output_refs = []
    output_refs.extend([
        ("n_overall", f"{len(note_stats_labels['label']):n}"),
        ("n_csm_positive", f"{sum(note_stats_labels['label'] == 1):n}"),
        ("n_csm_negative", f"{sum(note_stats_labels['label'] == 0):n}"),
        ("pct_csm_positive", f"{(sum(note_stats_labels['label'] == 1) * 100 / len(note_stats_labels['label'])):.2f}\%"),
    ])
    for col in note_stats_labels.columns:
        if col == "person_id" or col == "label":
            continue
        series = note_stats_labels[col].drop_nans()
        all_mean = series.mean()
        all_ci = scipy.stats.t.interval(0.95, len(series) - 1, loc=all_mean, scale=scipy.stats.sem(series))
        pos_series = note_stats_labels[col].filter(note_stats_labels["label"] == 1).drop_nans()
        pos_mean = pos_series.mean()
        pos_ci = scipy.stats.t.interval(0.95, len(pos_series) - 1,
                                               loc=pos_series.mean(),
                                               scale=scipy.stats.sem(pos_series))
        neg_series = note_stats_labels[col].filter(note_stats_labels["label"] == 0).drop_nans()
        if len(neg_series) > 0:
            neg_mean = neg_series.mean()
            neg_ci = scipy.stats.t.interval(0.95, len(neg_series) - 1,
                                                   loc=neg_series.mean(),
                                                   scale=scipy.stats.sem(neg_series))
            p_value = scipy.stats.ttest_ind(pos_series, neg_series).pvalue
        else:
            neg_mean = float("nan")
            neg_ci = (float("nan"), float("nan"))
            p_value = float("nan")
        output_rows.append(
            {"Measure": col_name_to_nice_name(col, postfix_only=False),
             "All": f"{ltxf(all_mean)} ({ltxf(all_ci[0])}, {ltxf(all_ci[1])})",
             "CSM+": f"{ltxf(pos_mean)} ({ltxf(pos_ci[0])}, {ltxf(pos_ci[1])})",
             "CSM-": f"{ltxf(neg_mean)} ({ltxf(neg_ci[0])}, {ltxf(neg_ci[1])})",
             "p": ltxf(p_value, sig=True)
        })
        output_refs.extend([
            (f"{col}_mean", f"{all_mean:.2f}"),
            (f"{col}_ci", f"(95\% CI: {all_ci[0]:.2f}, {all_ci[1]:.2f})"),
            (f"{col}_pos_mean", f"{pos_mean:.3f}"),
            (f"{col}_pos_ci", f"(95\% CI: {pos_ci[0]:.2f}, {pos_ci[1]:.2f})"),
            (f"{col}_neg_mean", f"{neg_mean:.3f}"),
            (f"{col}_neg_ci", f"(95\% CI: {neg_ci[0]:.2f}, {neg_ci[1]:.2f})"),
            (f"{col}_p_value", f"$p = ${ltxf(p_value)}")
        ])
    # Write output
    with open(os.path.join(config.paths.plots_notes, "note_statistics_constsants.tex"), "w") as f:
        f.write(f"% --- Output Date: {datetime.date.today()} ---\n")
        for ref in output_refs:
            f.write(f"\\declconst{{{ref[0]}}}{{{ref[1]}}}\n")

    # Write table
    pd.DataFrame(output_rows).to_latex(
        header=True, label="Statistics of notes of patients in the BJC dataset.",
        buf=os.path.join(config.paths.plots_notes, "note_statistics.tex"),
        longtable=True,
        escape=False,
        index=False,
    )
    pass


def plot_notes_misclassified(config, results, metrics, metadata_all, metadata_configs, tgt_sensitivity):
    # Get the best clmbr + notes model
    best_auprc = 0
    best_model = None
    clmbr_model = None
    for model in metrics["auprcs"]:
        if metrics["auprcs"][model][0][0] > best_auprc and "filter" not in model:
            best_auprc = metrics["auprcs"][model][0][0]
            best_model = model
    clmbr_model = [x for x in metrics["auprcs"] if "clmbr-t-" in x][0]
    best_notes_only_model = [x for x in metrics["auprcs"] if best_model.split("_")[0].replace("clmbr", "notes-only") in x and "zero_shot" not in x][0]
    def misclassified(row, tgt_sensitivity=0.5):
        loss, labels, id, logit_0, logit_1, *representation = row
        logits = torch.Tensor([logit_0, logit_1]).T
        probs = torch.softmax(logits, dim=0)[1].numpy()
        clf = (probs >= tgt_sensitivity).astype(int)
        return (clf != labels) & (labels == 1)

    # Apply softmax to logits_0, logits_1
    best_results = polars.DataFrame(results[best_model])
    best_results = best_results.with_columns(best_results.map_rows(misclassified, return_dtype=polars.Int64)).rename({"map": "misclassified"})
    best_notes_only_results = polars.DataFrame(results[best_notes_only_model])
    best_notes_only_results = best_notes_only_results.with_columns(best_notes_only_results.map_rows(misclassified, return_dtype=polars.Int64)).rename({"map": "misclassified"})
    best_ehr_only_results = polars.DataFrame(results[clmbr_model])
    best_ehr_only_results = best_ehr_only_results.with_columns(best_ehr_only_results.map_rows(misclassified, return_dtype=polars.Int64)).rename({"map": "misclassified"})

    confusing_both = best_results.filter(polars.col("misclassified") == 1)
    confusing_notes_only = best_notes_only_results.filter(polars.col("misclassified") == 1)
    confusing_ehr_only = best_ehr_only_results.filter(polars.col("misclassified") == 1)

    ehr_missed = confusing_ehr_only.filter(~polars.col("id").is_in(confusing_notes_only["id"]))["id"].to_list()
    notes_missed = confusing_notes_only.filter(~polars.col("id").is_in(confusing_ehr_only["id"]))["id"].to_list()
    both_missed = confusing_both["id"].to_list()

    with open(os.path.join(config.paths.results_notes, "best_model_missed.pkl"), "wb") as f:
        pickle.dump(
            {"ehr_missed_ids": ehr_missed,
             "notes_missed_ids": notes_missed,
             "both_missed": both_missed,
             "all": set(ehr_missed + notes_missed + both_missed),
             "model": best_model,},
            f
        )

    with open(os.path.join(config.paths.plots_notes, "best_missed_count.tex"), "w") as f:
        f.write("\\declconst{ehr_missed_count}{" + str(len(ehr_missed)) + "}\n")
        f.write("\\declconst{notes_missed_count}{" + str(len(notes_missed)) + "}\n")
        f.write("\\declconst{both_missed_count}{" + str(len(both_missed)) + "}\n")
        f.write("% From " + best_model + "\n")

    pass

def wandb_plots(config):
    # Iterate through each wandb plot
    wandb_data = sorted([x for x in os.listdir(os.path.join(config.paths.plots_notes, "wandb_data")) if ("wandb" in x and "._" not in x and ".~" not in x)], reverse=True)
    wandb_data = [polars.read_csv(os.path.join(config.paths.plots_notes, "wandb_data", x)) for x in wandb_data]

    fig, ax = plt.subplots(1, 1)
    metric_names = {"val/ppl_epoch": "Validation Perplexity"}
    for ax_i, data in enumerate(wandb_data):
        # Drop any columns with _MIN, _MAX, _step
        data = data.drop([x for x in data.columns if ("ppl_epoch" not in x)])
        # Iterate and plot each relevant col
        metric_name = None
        for col in data.iter_columns():
            name_parts = [x.strip() for x in col.name.split(" - ")]
            if len(name_parts) < 2:
                continue
            checkpoint_parts = name_parts[0].split("_")
            checkpoint_name = checkpoint_parts[2]

            points = [float(x) for x in col.to_list() if x != '']
            # ewm_points = polars.Series(points).ewm_mean(alpha=1 - 0.99).to_list()
            x = list(range(len(points)))
            ax.plot(x, points, alpha=1, label=checkpoint_name)
            break
        #title_idx = "$\\bf{"  + string.ascii_lowercase[ax_i] + "})$ "
        #ax[ax_i].set_title(metric_name)
        ax.set_ylabel("Perplexity")
        ax.set_xlabel("Epoch")
        ax.legend()
        # handles, labels = ax[ax_i].get_legend_handles_labels()
        # sorted_hl = sorted(zip(handles, labels), key=lambda h: int(h[1]) if h[1] != "None" else 1e6)
        # sorted_l, sorted_h = zip(*sorted_hl)
        # ax[ax_i].legend(sorted_l, sorted_h)

    #plt.suptitle(f"Further Pretraining Perplexity")
    plt.tight_layout()
    plt.savefig(os.path.join(config.paths.plots_notes, "further_pretraining.pdf"))
    print("Saved pretraining plot")
    pass

def visualize_embeddings(config, results, metadata_all, metadata_configs):
    import sklearn
    # import matplotlib.colors as mcolors
    # main_colors = list(mcolors.TABLEAU_COLORS.values())

    for binary_file, table in tqdm(results.items()):
        if "representation" not in table.column_names:
            continue
        mname = model_name(metadata_configs[binary_file])
        model_name_str, tuning, data = mname_mapping_func(mname, include_tuning=True, include_data=True, include_notes=metadata_configs[binary_file].get("notes", None))
        notes = metadata_configs[binary_file]["notes"].replace(";", "_")
        # train_ids = original_data.filter(polars.col("val_or_test") == 0)["record_id"].unique()
        # train_ids_in_embeddings = set(table.filter(polars.col("record_id").is_in(train_ids))["record_id"].unique())
        # source_train_embeddings = np.vstack(table.filter(polars.col("record_id").is_in(train_ids))["hidden_states"].to_list())

        source_embeddings = np.array(table[b"representation"].to_pylist())
        if source_embeddings.shape[-1] == 0:
            continue
        #out_embeddings = sklearn.manifold.TSNE(n_components=2).fit_transform(source_embeddings)
        if np.all(np.isnan(source_embeddings)):
            continue
        out_embeddings = sklearn.decomposition.PCA(n_components=2).fit(source_embeddings).transform(source_embeddings)
        plt.clf()
        group_embeddings = defaultdict(list)
        group_colors = defaultdict(list)
        # record_to_group = {k: v for k, v in original_data["record_id", label_names].iter_rows()}
        # record_to_stratification = {k: v for k, v in original_data["record_id", "val_or_test"].iter_rows()}
        logits = torch.Tensor([table[b"logit_0"].to_numpy(), table[b"logit_1"].to_numpy()]).T
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        labels = table[b"labels"].to_numpy()
        for label, embedding, probs in zip(labels, out_embeddings, probs):
            label_name = "CSM+" if label == 1 else "CSM-"
            group_embeddings[label_name].append(embedding)
            group_colors[label_name].append(probs)
            #group_colors[myelopathy_names[label_names][g]].append(mcolors.to_rgba(main_colors[g], 1))
        sil_coef = sklearn.metrics.silhouette_score(out_embeddings, labels)
        for group, embeddings in group_embeddings.items():
            embeddings = np.array(embeddings)
            kwargs = {}
            if group == "CSM+":
                kwargs["c"] = group_colors["CSM+"]
                kwargs["cmap"] = "RdYlGn"
            else:
                kwargs["c"] = group_colors["CSM-"]
                kwargs["cmap"] = "Blues"
            plt.scatter(embeddings[:, 0], embeddings[:, 1], label=group, **kwargs)#, color=group_colors[group])
            plt.colorbar(label=f"Predicted Probability for " + ("True Positive" if group == "CSM+" else "False Positive"))

        #plt.suptitle(f"{model_name_str} PCA")
        plt.title(f"Silhouette Coefficient: {sil_coef:.4f}")
        plt.savefig(os.path.join(config.paths.plots_notes, f"{mname}_{notes}_hidden_state_PCA.png"))


def plot_overall_characteristics(config, pq_tables, pq_table_metas):
    """Write overall_characteristics.xlsx from ground-truth labels only.

    Uses label_condensed.pq for DCM+/DCM- splits instead of a model result
    file, so this is decoupled from any specific prediction run.
    """
    pid_col = config.sql.export.patient_id
    label_df = pq_tables["label_condensed.pq"]
    all_ids  = set(label_df[pid_col].to_list())
    pos_ids  = set(label_df.filter(polars.col("label") == 1)[pid_col].to_list())
    neg_ids  = set(label_df.filter(polars.col("label") == 0)[pid_col].to_list())

    # Value remaps mirroring plot_characteristic_categorical
    _REMAPS = {
        "std_insurance_type": {
            "DENTAL": "Other/Other Public/Unknown/Research/Dental",
            "SELFPAY": "Self Pay", "MEDICARE": "Medicare",
            "OTHERPUBLIC": "Other/Other Public/Unknown/Research/Dental",
            "PRIVATE": "Private", "OTHER": "Other/Other Public/Unknown/Research/Dental",
            "MEDICAID": "Medicaid", "RESEARCH": "Other/Other Public/Unknown/Research/Dental",
            "UNKNOWN": "Other/Other Public/Unknown/Research/Dental",
        },
        "race_source_value": {
            "Unable to Answer": "Unknown/Other/Unable to Answer",
            "Other": "Unknown/Other/Unable to Answer",
            "Unknown": "Unknown/Other/Unable to Answer",
            "Asian": "Asian/American Indian or Alaska Native/Other Pacific Islander",
            "American Indian or Alaska Native": "Asian/American Indian or Alaska Native/Other Pacific Islander",
            "Other Pacific Islander": "Asian/American Indian or Alaska Native/Other Pacific Islander",
            "White": "White", "Black or African American": "Black or African American",
        },
        "ethnicity_source_value": {
            "Unable to Answer": "Unable to Answer",
            "Declined": "Declined",
            "Unknown": "Unknown",
            "Non-Hispanic": "Non-Hispanic",
            "Hispanic": "Hispanic",
        },
        "alcohol_use": {
            "Not Asked": "Not Asked/Defer/NS/Unknown",
            "Defer":     "Not Asked/Defer/NS/Unknown",
            "NS":        "Not Asked/Defer/NS/Unknown",
            "Unknown":   "Not Asked/Defer/NS/Unknown",
            "Yes": "Yes",
            "Not Currently": "Not Currently",
            "No": "No",
            "Never": "Never",
        },
        "payer_concept_name": {
            "Managed Care, Unspecified": "Private", "Medicare": "Medicare",
            "Medicare Managed Care": "Medicare", "Blue Cross Managed Care": "Private",
            "Medicaid": "Medicaid", "Private Health Insurance": "Private",
            "Private Health Insurance - Indemnity": "Private",
            "Medicaid Managed Care": "Medicaid",
            "Managed Care Preferred Provider Organization (PPO)": "Private",
            "Medicare supplemental policy (as second payer)": "Private",
            "Managed Care Health Management Organization (HMO)": "Private",
            "Miscellaneous Program": "Other",
            "Military Treatment Facility - TRICARE For Life (TFL)": "Other Public",
            "Worker's Compensation": "Other",
            "Department of Veterans Affairs": "Other Public",
            "DoD TRICARE Prime - Health Management Organization (HMO)": "Other Public",
            "VA Civilian Health and Medical Program for the VA (CHAMPVA)": "Other Public",
        },
    }
    if config.sql.name == "bjc":
        _REMAPS["tobacco_use"] = {
            "Former": "Former",
            "Unknown": "Unknown",
            "Chewing Nicotine-containing Substances Tobacco~Resolved": "Former",
            "Chews tobacco~Active": "Current",
            "Former smokeless tobacco use~Active": "Former",
            "Never": "Never",
            "Current": "Current",
            "Uses chewing tobacco~Active": "Current",
            "Uses chewing tobacco~Resolved": "Former",
            "Chewing Nicotine-containing Substances Tobacco~Active": "Current",
        }
    elif config.sql.name == "merative":
        _REMAPS["tobacco_use"] = {
            "tobacco_passive": "Yes/Passive Yes",
            "tobacco_y": "Yes/Passive Yes",
            "tobacco_unknown": "Unknown",
            "tobacco_quit": "Quit",
            "tobacco_passive_no": "No/Passive No",
            "tobacco_n": "No/Passive No",
        }

    overall_table_results = []

    for fn, pq_table in pq_tables.items():
        if fn == "label_condensed.pq":
            continue
        pq_table_meta = pq_table_metas[fn]
        # Restrict to cohort patients
        cohort = pq_table.filter(polars.col(pid_col).is_in(all_ids))

        for col_name_bytes, col_type in pq_table_meta.metadata.items():
            if b"ARROW" in col_name_bytes:
                continue
            col_name = col_name_bytes.decode("utf-8")
            if col_name not in pq_table.columns:
                continue

            if col_type == b"list":
                continue  # skip for now

            elif col_type == b"categorical":
                tbl = cohort
                remap = _REMAPS.get(col_name)
                if remap is not None:
                    tbl = tbl.with_columns(
                        polars.col(col_name).str.strip_chars().replace(remap).fill_null(remap.get("Unknown", "Unknown")).alias(col_name)
                    )
                tbl = tbl.with_columns(polars.col(col_name).fill_null("Unknown").alias(col_name))

                overall_n = len(tbl)
                pos_n     = len(tbl.filter(polars.col(pid_col).is_in(pos_ids)))
                neg_n     = len(tbl.filter(polars.col(pid_col).is_in(neg_ids)))
                if overall_n == 0:
                    continue

                for uv in tbl[col_name].unique().to_list():
                    mask    = polars.col(col_name) == uv
                    overall_uv = len(tbl.filter(mask))
                    if overall_uv == 0:
                        continue
                    pos_uv     = len(tbl.filter(mask & polars.col(pid_col).is_in(pos_ids)))
                    neg_uv     = len(tbl.filter(mask & polars.col(pid_col).is_in(neg_ids)))
                    overall_table_results.append({
                        "Group":    col_name,
                        "Subgroup": uv,
                        "Overall":  f"{100 * overall_uv / overall_n:.1f}%",
                        "DCM+":     f"{100 * pos_uv / pos_n:.1f}%" if pos_n > 0 else "nan",
                        "DCM-":     f"{100 * neg_uv / neg_n:.1f}%" if neg_n > 0 else "nan",
                    })

            elif col_type in (b"int", b"timestamp", b"float"):
                tbl = cohort
                if tbl[col_name].dtype == polars.Datetime:
                    continue
                if tbl[col_name].dtype == polars.Duration:
                    tbl = tbl.with_columns(
                        polars.col(col_name).dt.total_days().clip(1, 365 * 100).alias(col_name)
                    )
                if tbl[col_name].dtype == polars.String:
                    try:
                        tbl = tbl.with_columns(polars.col(col_name).cast(polars.Float64))
                    except (polars.exceptions.ComputeError, polars.exceptions.InvalidOperationError):
                        continue

                overall_vals = tbl[col_name].drop_nans().drop_nulls()
                pos_vals     = tbl.filter(polars.col(pid_col).is_in(pos_ids))[col_name].drop_nans().drop_nulls()
                neg_vals     = tbl.filter(polars.col(pid_col).is_in(neg_ids))[col_name].drop_nans().drop_nulls()
                if len(overall_vals) < 2:
                    continue

                overall_mean = overall_vals.mean()
                pos_mean     = pos_vals.mean() if len(pos_vals) > 0 else float("nan")
                neg_mean     = neg_vals.mean() if len(neg_vals) > 0 else float("nan")
                overall_ci   = scipy.stats.t.interval(0.95, len(overall_vals) - 1, loc=overall_mean, scale=scipy.stats.sem(overall_vals))
                pos_ci       = scipy.stats.t.interval(0.95, len(pos_vals) - 1,     loc=pos_mean,     scale=scipy.stats.sem(pos_vals)) if len(pos_vals) > 1 else (float("nan"), float("nan"))
                neg_ci       = scipy.stats.t.interval(0.95, len(neg_vals) - 1,     loc=neg_mean,     scale=scipy.stats.sem(neg_vals)) if len(neg_vals) > 1 else (float("nan"), float("nan"))
                p_value      = scipy.stats.ttest_ind(pos_vals, neg_vals).pvalue if (len(pos_vals) > 1 and len(neg_vals) > 1) else float("nan")
                overall_table_results.append({
                    "Group":    col_name,
                    "Subgroup": "All",
                    "Overall":  f"{overall_mean:.4g} ({overall_ci[0]:.4g}, {overall_ci[1]:.4g})",
                    "DCM+":     f"{pos_mean:.4g} ({pos_ci[0]:.4g}, {pos_ci[1]:.4g})",
                    "DCM-":     f"{neg_mean:.4g} ({neg_ci[0]:.4g}, {neg_ci[1]:.4g})",
                    "p":        f"{p_value:.3f}" if p_value > 0.001 else "<0.001",
                })

    out_df = polars.DataFrame(overall_table_results)
    out_df.write_excel(
        os.path.join(config.paths.plots_notes, "overall_characteristics.xlsx")
    )
    out_df.to_pandas().to_latex(
        buf=os.path.join(config.paths.plots_notes, "overall_characteristics.tex"),
        index=False,
        longtable=True,
        escape=True,
        na_rep="",
        caption="Patient characteristics stratified by DCM status.",
        label="tab:overall_characteristics",
    )


@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig):
    lightning.seed_everything(config.seed)
    global test_set_prevalance, test_set_total, date_after

    # Iterate through and read all of the metadata for the parquet files
    cand_files = [x for x in os.listdir(config.paths.results_notes) if x.endswith(".parquet")]
    binary_files = []
    _date_after_str = config.get("date_after", None)
    date_after = datetime.datetime.strptime(_date_after_str, "%Y-%m-%d") if _date_after_str else datetime.datetime.min
    _whitelist = {
        "clmbr-t-5k-dcm_180_knn-embed_2026-03-27_eval.parquet",
        "clmbr-t-base_180_knn-embed_2026-03-27_eval.parquet",
        "gpt-embeds-small-notes-only-sts-it_180_knn-embed_2025-04-06_eval.parquet",
        "gpt-4o-128k-notes-only-sts-it_180_knn-embed_2025-04-17_eval.parquet",
        "meditron-7b-notes-only-sts_180_knn-embed_2025-11-23_zero_shot_eval.parquet",
        "meditron-70b-notes-only-sts_180_knn-embed_2025-11-22_zero_shot_eval.parquet",
        "Llama-3.2-1B-notes-only-sts_180_knn-embed_2025-11-22_zero_shot_eval.parquet",
        "Llama-3.1-8B-notes-only-sts_180_knn-embed_2025-11-25_zero_shot_eval.parquet",
    }
    for cand in cand_files:
        if cand.endswith("_attributions.parquet") or cand.endswith("_feature_score.parquet"):
            continue
        if ("sts" not in cand) and cand not in _whitelist:
            continue
        if cand not in _whitelist:
            if os.path.getmtime(os.path.join(config.paths.results_notes, cand)) < date_after.timestamp():
                continue
        # Read the metadata
        metadata = pq.read_metadata(os.path.join(config.paths.results_notes, cand))
        checkpoint_date = metadata.metadata[b"checkpoint"].decode("utf-8").split("_")[-1].replace(".ckpt", "")
        checkpoint_date = "-".join(checkpoint_date.split("-")[:3])
        checkpoint_date = datetime.datetime.strptime(checkpoint_date, "%Y-%m-%d")
        if checkpoint_date < date_after and cand not in _whitelist:
            continue

        if b"task" in metadata.metadata and metadata.metadata[b"task"] == b"binary":
            binary_files.append((cand, metadata))


    # Iterate through and read all the feature attributions
    attribution_files = [x for x in os.listdir(config.paths.results_notes) if x.endswith("_attributions.parquet")]
    attributions = []
    for cand in attribution_files:
        # Read the metadata
        metadata = pq.read_metadata(os.path.join(config.paths.results_notes, cand))
        attributions.append((cand, metadata))

    # Iterate through and read all the feature attributions
    feature_score_files  = [x for x in os.listdir(config.paths.results_notes) if x.endswith("_feature_score.parquet")]
    feature_scores = []
    for cand in feature_score_files:
        # Read the metadata
        metadata = pq.read_metadata(os.path.join(config.paths.results_notes, cand))
        feature_scores.append((cand, metadata))

    with open(config.paths.omop_ontology, "rb") as f:
        ontology = pickle.load(f)

    # Set resolution to 300 dpi
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["figure.figsize"] = (8, 6)
    #plt.rcParams['font.size'] = 20
    #plt.rcParams["font.family"] = "serif"
    import matplotlib.font_manager
    matplotlib.font_manager.fontManager.addfont("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf")
    matplotlib.font_manager.fontManager.addfont("/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf")
    plt.rcParams["font.family"] = "Arial"
    #colormap = ListedColormap(["#374E55", "#DF8F44", "#00A1D5", "#B24745", "#79AF97", "#6A6599", "#80796B"])
    colormap = plt.colormaps["tab10_r"]
    plt.colormaps.register(cmap=colormap, name="journal_colormap")
    # plt.set_cmap(colormap)
    #plt.rc('text', usetex=True)

    # Collate the results
    results = {}
    metadata_all = {}
    metadata_configs = {}
    for binary_file, metadata in binary_files:
        # Read the parquet file
        table = pq.read_table(os.path.join(config.paths.results_notes, binary_file))
        results[binary_file] = table
        metadata_all[binary_file] = metadata
        if b"config" in metadata.metadata:
            metadata_configs[binary_file] = OmegaConf.create(metadata.metadata[b"config"].decode("utf-8"))
        else:
            metadata_configs[binary_file] = config

    # Used to resample notes-model AUPRC so its prevalence matches the EHR test-set
    # prevalence (the EHR and notes cohorts differ in size). Update the key if the
    # reference EHR checkpoint changes.
    test_set_total = len(results['clmbr-t-5k-dcm_180_knn-embed_2026-03-27_eval.parquet']["labels"].to_pylist())
    test_set_prevalance = sum(results['clmbr-t-5k-dcm_180_knn-embed_2026-03-27_eval.parquet']["labels"].to_pylist()) / test_set_total

    # Aggregate by patient characteristics.
    patient_characteristic_tables = os.listdir(config.paths.characteristics)
    pq_tables = {}
    pq_table_metas = {}
    overall_table_results = []
    for table in patient_characteristic_tables:
        if ".pq" not in table:
            continue
        pq_table = polars.read_parquet(os.path.join(config.paths.characteristics, table))
        pq_table_meta = pq.read_metadata(os.path.join(config.paths.characteristics, table))
        pq_tables[table] = pq_table
        pq_table_metas[table] = pq_table_meta

    plot_overall_characteristics(config, pq_tables, pq_table_metas)

    if config.get("aggregate_by_patient_characteristics", None) is not None:
        # Only results for one model outcome.
        result_selected = results[config.aggregate_by_patient_characteristics]
        metadata_selected = metadata_all[config.aggregate_by_patient_characteristics]
        metadata_configs_selected = metadata_configs[config.aggregate_by_patient_characteristics]

        sub_res = []
        for fn in pq_tables.keys():
            pq_table = pq_tables[fn]
            pq_table_meta = pq_table_metas[fn]
            for col_name, col_type in pq_table_meta.metadata.items():
                if b"ARROW" in col_name:
                    continue
                # elif b"note" not in col_name:
                #     continue
                elif col_name.decode("utf-8") not in pq_table.columns:
                    continue
                elif col_type == b"list":
                    continue # skip for now
                    sub_res = plot_characteristic_set(config, result_selected, metadata_selected, metadata_configs_selected, pq_table, col_name, pq_tables) # For now
                elif col_type == b"categorical":
                    #continue # skip for now
                    sub_res = plot_characteristic_categorical(config, result_selected, metadata_selected, metadata_configs_selected, pq_table, col_name, pq_tables)
                elif col_type == b"int" or col_type == b"timestamp" or col_type == b"float":
                    sub_res = plot_characteristic_bins(config, result_selected, metadata_selected, metadata_configs_selected, pq_table, col_name, pq_tables)
                if sub_res is not None:
                    overall_table_results.extend(sub_res)

        # overall_table_results = polars.DataFrame(overall_table_results)
        # overall_table_results.write_excel(os.path.join(config.paths.plots_notes, "overall_characteristics.xlsx"))

        # Plot the statistical averages
    metrics = aggregate_binary_outcomes(config, results, metadata_all, metadata_configs, tgt_sensitivity=None)
    plot_notes_misclassified(config, results, metrics, metadata_all, metadata_configs, tgt_sensitivity=None)

    wandb_plots(config)

    plot_note_statistics(config, pq_tables, pq_table_metas)

    plot_feature_importance(config, attributions, feature_scores, metadata_all, metadata_configs, ontology=ontology, config_filter=None)

    plot_horizon_metrics(config, metrics, metadata_all, metadata_configs, config_filter=None, name_prefix="all_horizon_metrics")
    plot_horizon_metrics(config, metrics, metadata_all, metadata_configs, config_filter=lambda config: "filtered" in config.notes, name_prefix="filtered_horizon_metrics")

    # Plot
    zero_shot_filter = lambda config: "zero_shot" in config and config.zero_shot
    no_zero_shot_filter = lambda config: "zero_shot" not in config or not config.zero_shot


    plot_binary_outcomes(config, metrics, metadata_all, metadata_configs, zero_shot_filter, "zero_shot", "Zero-Shot") # Zero-shot only
    plot_binary_outcomes(config, metrics, metadata_all, metadata_configs, no_zero_shot_filter, "fine_tune", "Fine-Tuned") # No zero-shot

    plot_binary_outcomes(config, metrics, metadata_all, metadata_configs, None) # Everything

    plot_calibration_curves(config, metrics, metadata_all, metadata_configs, no_zero_shot_filter, "fine_tune", "Fine-Tuned")
    plot_calibration_curves(config, metrics, metadata_all, metadata_configs, None, "all", "All")

    plot_decision_curves(config, metrics, metadata_all, metadata_configs, no_zero_shot_filter, "fine_tune", "Fine-Tuned")
    plot_decision_curves(config, metrics, metadata_all, metadata_configs, None, "all", "All")

    plot_grouped_auprc_curves(config, metrics, metadata_all, metadata_configs, no_zero_shot_filter, "fine_tune", "Fine-Tuned")
    plot_grouped_auprc_curves(config, metrics, metadata_all, metadata_configs, None, "all", "All")

    plot_grouped_auprc_curves_by_lm(config, metrics, metadata_all, metadata_configs, no_zero_shot_filter, "fine_tune", "Fine-Tuned")
    plot_grouped_auprc_curves_by_lm(config, metrics, metadata_all, metadata_configs, None, "all", "All")

    plot_scaling_with_model_size(config, metrics, metadata_all, metadata_configs, config_filter=no_zero_shot_filter, name_prefix="fine_tune", plot_name="Fine-Tuned")

    visualize_embeddings(config, results, metadata_all, metadata_configs)
    # model_types = set([v.model.get("model_name_nice", v.model.get("pretrained_model_name", None)) for k, v in metadata_configs.items()])
    # for model_type in model_types:
    #     if model_type is None:
    #         continue
    #     model_save_prefix = model_type.replace("/", "_")
    #     if model_save_prefix == "clmbr-t-5k-dcm":
    #         model_save_prefix = "clmbr-t-5k-csm"
    #     plot_binary_outcomes(config, metrics, metadata_all, metadata_configs, lambda config: config.model.get("model_name_nice", config.model.get("pretrained_model_name", None)) == model_type, name_prefix=model_save_prefix)
    #


if __name__ == "__main__":
    main()
