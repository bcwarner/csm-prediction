import datetime
import itertools
import pickle
import re
import string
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

# P(y^=1|y) / P(y^=0|y)
# logit_1

baseline_prevalance = None
test_set_prevalance = None
test_set_total = None

class BinaryLikelihoodRatio(Metric):
    def __init__(self, **kwargs):
        super().__init__()
        self.add_state("tpos_dpos", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("tpos_dneg", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("tneg_dpos", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("tneg_dneg", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("d_neg", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("d_pos", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        # Get the labels that were positive
        pos = target == 1
        neg = target == 0
        self.d_neg += neg.sum()
        self.d_pos += pos.sum()
        self.tpos_dpos += (preds[pos] > 0.5).sum() # P(y^=1|y=1)
        self.tneg_dpos += (preds[pos] <= 0.5).sum()  # P(y^=0|y=1)
        self.tpos_dneg += (preds[neg] > 0.5).sum() # P(y^=1|y=0)
        self.tneg_dneg += (preds[neg] <= 0.5).sum() # P(y^=0|y=0)

    def compute(self):
        lr_pos = (self.tpos_dpos / self.d_pos) / (self.tpos_dneg / self.d_neg)
        lr_neg = (self.tneg_dpos / self.d_pos) / (self.tneg_dneg / self.d_neg)
        return lr_pos, lr_neg

def is_cross_eval(model_config):
    # Check if the config is cross task
    if "cross_eval" in model_config.get("notes", "") or model_config.get("cross_eval", False):
        return True
    return False

def config_name(model_config, display_ce=False):
    horizon = get_horizon(model_config)
    # config_details = "ZS" if "zero_shot" in model_config else None
    # filter = model_config.filters.name if "filters" in model_config else None
    cross_eval = "Cross-Dataset" if is_cross_eval(model_config) and display_ce else None
    name_parts = [horizon, cross_eval]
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

def config_subtitle(config, model_config, no_dataset=False):
    sql_name = model_config.sql.get("name", config.sql.name)
    dataset = config.plot.names.get(sql_name, sql_name)
    if no_dataset:
        dataset = ""
    horizon = get_horizon(model_config)
    if "new_model_name" in model_config.model and model_config.model.new_model_name != "":
        model = model_config.model.new_model_name
    else:
        model = model_config.model.model_name_nice
    return f"{dataset} - {model} - {horizon}"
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

def _horizon_days(h):
    import re as _re
    m = _re.search(r'(\d+)', str(h))
    return int(m.group(1)) * 30 if m else 0


def _prep_metrics_section(df, cross_eval):
    import re as _re
    mask = (
        (df["Cross Eval"] == cross_eval) &
        (~df["Model"].str.contains("screened-clmbr-t-base", case=False, na=False))
    )
    out = (
        df[mask]
        .sort_values(by=["Date", "AUROC", "AUPRC"], ascending=False)
        .drop_duplicates(subset=["Model", "Horizon", "Zero-Shot", "Filter", "Notes"], keep="first")
    )
    out = out.assign(_horizon_days=out["Horizon"].map(_horizon_days))
    out = (
        out.sort_values(by=["_horizon_days", "AUPRC"], ascending=[True, False])
        .drop(columns=["_horizon_days"])
        .reset_index(drop=True)
    )
    return out


def _fmt_horizon(h):
    import re as _re
    s = str(h).strip()
    m = _re.fullmatch(r'(\d+) m - (\d+) m', s)
    if m:
        return f"{int(m.group(1)) * 30} - {int(m.group(2)) * 30} days"
    m = _re.fullmatch(r'(\d+) m', s)
    if m:
        return f"{int(m.group(1)) * 30} days"
    return s


def write_metrics_html(df, path):
    _COLS = [
        ("Model",                    "Model"),
        ("Horizon",                  "Horizon"),
        ("AUROC 95% CI",             "AUROC (95% CI)"),
        ("AUPRC 95% CI",             "AUPRC (95% CI)"),
        ("Calibration Error 95% CI", "Calibration Error (95% CI)"),
        ("PPV",                      "PPV"),
        ("Sensitivity",              "Sensitivity"),
        ("Specificity",              "Specificity"),
        ("LR+",                      "LR+"),
    ]

    def _fmt(val, col):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return ""
        if col == "Horizon":
            return _fmt_horizon(val)
        if col in ("PPV", "Sensitivity", "Specificity"):
            return f"{val:.3f}"
        if col == "LR+":
            return f"{val:.2f}"
        return str(val)

    tbl_style  = "border-collapse:collapse;font-size:11px;font-family:Arial;width:100%"
    cell_style = "border:1px solid black;padding:4px"
    hdr_style  = f"{cell_style};font-weight:bold;background:#f2f2f2"

    blocks = []
    for ce, heading in [(False, "Internally Trained"), (True, "Externally Trained")]:
        df_s = _prep_metrics_section(df, ce)
        if df_s.empty:
            continue
        best_idx = set(df_s.groupby("Horizon")["AUPRC"].idxmax())
        headers = "".join(f"<th style='{hdr_style}'>{hdr}</th>" for _, hdr in _COLS)
        rows = []
        for idx, row in df_s.iterrows():
            is_best = idx in best_idx
            cells = "".join(
                f"<td style='{cell_style};{'font-weight:bold' if is_best and src == 'Model' else ''}'>{_fmt(row.get(src, ''), src)}</td>"
                for src, _ in _COLS
            )
            rows.append(f"<tr>{cells}</tr>")
        blocks.append(
            f"<h2>{heading}</h2>"
            f"<table style='{tbl_style}'>"
            f"<thead><tr>{headers}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody>"
            f"</table><br/>"
        )

    with open(path, "w") as f:
        f.write(f"<html><body>{''.join(blocks)}</body></html>")


def write_metrics_docx(df, path):
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.section import WD_ORIENT

    _COLS = [
        ("Model",                    "Model",                     1.30),
        ("Horizon",                  "Horizon",                   0.65),
        ("AUROC 95% CI",             "AUROC (95% CI)",            1.25),
        ("AUPRC 95% CI",             "AUPRC (95% CI)",            1.25),
        ("Calibration Error 95% CI", "Calibration Error (95% CI)",1.25),
        ("PPV",                      "PPV",                       0.55),
        ("Sensitivity",              "Sensitivity",               0.75),
        ("Specificity",              "Specificity",               0.75),
        ("LR+",                      "LR+",                       0.55),
    ]

    def _fmt(val, col):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return ""
        if col == "Horizon":
            return _fmt_horizon(val)
        if col in ("PPV", "Sensitivity", "Specificity"):
            return f"{val:.3f}"
        if col == "LR+":
            return f"{val:.2f}"
        return str(val)

    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width

    first = True
    for ce, heading in [(False, "Internally Trained"), (True, "Externally Trained")]:
        df_s = _prep_metrics_section(df, ce)
        if df_s.empty:
            continue
        best_idx = set(df_s.groupby("Horizon")["AUPRC"].idxmax())

        if not first:
            doc.add_paragraph()
        first = False

        doc.add_heading(heading, level=1)
        table = doc.add_table(rows=1 + len(df_s), cols=len(_COLS))
        table.style = "Table Grid"

        for ci, (_, header, width) in enumerate(_COLS):
            cell = table.rows[0].cells[ci]
            cell.text = header
            cell.paragraphs[0].runs[0].bold = True
            cell.paragraphs[0].runs[0].font.size = Pt(8)
            cell.width = Inches(width)

        for ri, (idx, row) in enumerate(df_s.iterrows(), start=1):
            is_best = idx in best_idx
            for ci, (src_col, _, width) in enumerate(_COLS):
                cell = table.rows[ri].cells[ci]
                cell.text = _fmt(row.get(src_col, ""), src_col)
                if cell.paragraphs[0].runs:
                    run = cell.paragraphs[0].runs[0]
                    run.font.size = Pt(8)
                    run.bold = is_best and src_col == "Model"
                cell.width = Inches(width)

    doc.save(path)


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
    prevalances = defaultdict(list)
    confusion_matrix = defaultdict(dict)
    cal_errors = defaultdict(list)
    improve_random = defaultdict(list)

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
            logits = torch.Tensor([np.array(table[b"logit_0"].to_pylist()).flatten(),
                                   np.array(table[b"logit_1"].to_pylist()).flatten()]).T
            labels = torch.Tensor(table[b"labels"].to_pylist()).flatten().int()
        else:
            # test_step saves logits as {task}_logit_0/{task}_logit_1, not clf_logit_*.
            task = np.array(table.column("current_task").to_pylist()).flatten()[0]
            logits = torch.Tensor([np.array(table[f"{task}_logit_0"].to_pylist()).flatten(),
                                   np.array(table[f"{task}_logit_1"].to_pylist()).flatten()]).T
            labels = torch.Tensor(table[b"labels"].to_pylist()).flatten().int()

        logits_soft = torch.nn.functional.softmax(logits, dim=1)
        preds = logits_soft[:, 1]

        # # Plot the logits, colored by the true label
        # plt.clf()
        # fig, ax = plt.subplots()
        # ax.violinplot([preds[labels == 0], preds[labels == 1]], showmeans=True, showextrema=True, vert=False)
        # ax.set_yticks([1, 2])
        # ax.set_yticklabels(["DCM-", "DCM+"])
        # ax.legend()
        # plt.savefig(os.path.join(config.paths.results, f"{binary_file}_logits.png"))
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

        prevalances[binary_file].append(labels.float().mean().item())
        if ".parquet" in binary_file:
            improve_random[binary_file].append([aurpc_val["mean"].item() / baseline_prevalance[binary_file], *(auprc_ci[0] / baseline_prevalance[binary_file], auprc_ci[1] / baseline_prevalance[binary_file])])

        ce_val = cal_error.compute()
        ce_ci = scipy.stats.t.interval(0.95, len(ce_val["raw"]) - 1, loc=ce_val["mean"], scale=scipy.stats.sem(ce_val["raw"]))
        cal_errors[binary_file].append([ce_val["mean"].item(), *ce_ci])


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
            logits = torch.Tensor([np.array(table[b"logit_0"].to_pylist()).flatten(),
                                   np.array(table[b"logit_1"].to_pylist()).flatten()]).T
            labels = torch.Tensor(table[b"labels"].to_pylist()).flatten().int()
        else:
            # test_step saves logits as {task}_logit_0/{task}_logit_1, not clf_logit_*.
            task = np.array(table.column("current_task").to_pylist()).flatten()[0]
            logits = torch.Tensor([np.array(table[f"{task}_logit_0"].to_pylist()).flatten(),
                                   np.array(table[f"{task}_logit_1"].to_pylist()).flatten()]).T
            labels = torch.Tensor(table[b"labels"].to_pylist()).flatten().int()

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

    if print_table:
        for binary_file, table in results.items():
            if table.num_rows == 0:
                continue
            if "current_task" not in table.column_names:
                _cm_labels = torch.Tensor(table[b"labels"].to_pylist()).flatten().int()
                _cm_logits = torch.Tensor([np.array(table[b"logit_0"].to_pylist()).flatten(),
                                           np.array(table[b"logit_1"].to_pylist()).flatten()]).T
            else:
                _cm_task = np.array(table.column("current_task").to_pylist()).flatten()[0]
                _cm_logits = torch.Tensor([np.array(table[f"{_cm_task}_logit_0"].to_pylist()).flatten(),
                                           np.array(table[f"{_cm_task}_logit_1"].to_pylist()).flatten()]).T
                _cm_labels = torch.Tensor(table[b"labels"].to_pylist()).flatten().int()
            _cm_preds = torch.nn.functional.softmax(_cm_logits, dim=1)[:, 1]
            confusion_matrix[binary_file] = ConfusionMatrixDisplay.from_predictions(
                _cm_labels, _cm_preds > 0.5, colorbar=False
            )
            plt.close()  # close the figure ConfusionMatrixDisplay just created

    if print_table:
        # Print tableb
        df_rows = []
        confusion_mtx_path = os.path.join(config.paths.plots, "confusion_mtx")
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
            row["AUROC"] = aurocs[binary_file][0][0]
            row["AUROC 95% CI"] = f"{aurocs[binary_file][0][0]:.3f} ({aurocs[binary_file][0][1]:.3f}-{aurocs[binary_file][0][2]:.3f})"
            row["AUPRC"] = auprcs[binary_file][0][0]
            row["AUPRC 95% CI"] = f"{auprcs[binary_file][0][0]:.3f} ({auprcs[binary_file][0][1]:.3f}-{auprcs[binary_file][0][2]:.3f})"
            row["Calibration Error"] = cal_errors[binary_file][0][0]
            row["Calibration Error 95% CI"] = f"{cal_errors[binary_file][0][0]:.3f} ({cal_errors[binary_file][0][1]:.3f}-{cal_errors[binary_file][0][2]:.3f})"
            row["Improvement over Random 95% CI"] = f"{improve_random[binary_file][0][0]:.2f} ({improve_random[binary_file][0][1]:.2f}-{improve_random[binary_file][0][2]:.2f})"
            row["PPV"] = ppvs[binary_file][0]
            row["Sensitivity"] = sensitivities[binary_file][0]
            row["Specificity"] = specificities[binary_file][0]
            row[f"Sensitivity at Fixed Specificity"] = sens_at_spec[binary_file][0]
            row[f"Specificity at Fixed Specificity"] = spec_at_sens[binary_file][0]
            row[f"PPV at Fixed Sensitivity"] = ppv_at_sens[binary_file][0]
            row[f"PPV at Fixed Specificity"] = ppv_at_spec[binary_file][0]
            row["LR+"] = lr_pos[binary_file][0]
            row["LR-"] = lr_neg[binary_file][0]
            row["Cross Eval"] = is_cross_eval(model_config)
            df_rows.append(row)

            # Plot the confusion matrix and save
            # plt.clf()
            # confusion_matrix[binary_file].plot(colorbar=False, cmap=grad_cmap)
            # plt.title(f"Confusion Matrix ({config_subtitle(config, model_config)})")
            #
            # plt.savefig(os.path.join(confusion_mtx_path, f"confusion_matrix_{config_subtitle(config, model_config)}.svg"))

        df = pd.DataFrame(df_rows)
        df_ouptput_path = os.path.join(config.paths.plots, "binary_metrics.xlsx")
        # if os.path.exists(df_ouptput_path):
        #     os.remove(df_ouptput_path)
        todays_date = f"{pd.Timestamp.now().year}-{pd.Timestamp.now().month:02d}-{pd.Timestamp.now().day:02d}"
        with pd.ExcelWriter(os.path.join(config.paths.plots, f"binary_metrics_{todays_date}.xlsx")) as writer:
            for horizon, df_horizon in df.groupby("Horizon"):
                df_horizon.sort_values(by=["Date", "AUROC", "AUPRC"], ascending=False, inplace=True)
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

        write_metrics_docx(df, os.path.join(config.paths.plots, f"binary_metrics_{todays_date}.docx"))
        write_metrics_html(df, os.path.join(config.paths.plots, f"binary_metrics_{todays_date}.html"))


    metrics = {
        "rocs": rocs,
        "aurocs": aurocs,
        "prcs": prcs,
        "auprcs": auprcs,
        "ppvs": ppvs,
        "cal_errors": cal_errors,
        "sensitivities": sensitivities,
        "specificities": specificities,
        "spec_at_sens": spec_at_sens,
        "sens_at_spec": sens_at_spec,
        "ppv_at_sens": ppv_at_sens,
        "ppv_at_spec": ppv_at_spec,
        "lr_pos": lr_pos,
        "lr_neg": lr_neg,
        "prevalances": prevalances,
    }
    return metrics



def plot_binary_outcomes(config, metrics, metadata_all, metadata_configs, config_filter = None, name_prefix = "all"):
    if config_filter is not None:
        metadata_configs = {k: v for k, v in metadata_configs.items() if config_filter(v)}

    cmap = plt.colormaps.get("journal_colormap")


    plt.clf()
    fig, ax = plt.subplots(1, 2)
    dset_name = config.plot.names.get(config.sql.name, config.sql.name)
    plt.suptitle(f"{name_prefix} ({dset_name}) ROC Curves")

    for ax_i, cross_eval_filter in enumerate([False, True]):
        counter = defaultdict(int)
        for binary_file, roc in dict(sorted(metrics["rocs"].items())).items():
            if binary_file not in metadata_configs:
                continue
            ice = is_cross_eval(metadata_configs[binary_file])
            if ice != cross_eval_filter:
                continue
            fpr, tpr, _ = roc[0]
            auroc = metrics["aurocs"][binary_file][0]
            model_config = metadata_configs[binary_file]
            ax[ax_i].plot(fpr, tpr, label=f"{config_name(model_config)}", color=cmap.colors[counter[ice] % len(cmap.colors)])# (AUC={auroc:.2f})")
            counter[ice] += 1
        ax[ax_i].plot([0, 1], [0, 1], linestyle="--", color="black")
        ax[ax_i].set_xlabel("False Positive Rate")
        ax[ax_i].set_ylabel("True Positive Rate")
        ax[ax_i].set_title("$\\bf{a)}$ Internally Trained" if not cross_eval_filter else "$\\bf{b)}$ Externally Trained")
        ax[ax_i].legend(loc="lower right")
        ax[ax_i].legend()

    plt.savefig(os.path.join(config.paths.plots, f"{name_prefix}_binary_roc_curves_{config.sql.name}.svg"))
    plt.close()

    plt.clf()
    fig, ax = plt.subplots(1, 2)
    plt.suptitle(f"{name_prefix} ({dset_name}) Precision-Recall Curves")
    for ax_i, cross_eval_filter in enumerate([False, True]):
        counter = defaultdict(int)
        for binary_file, prc in dict(sorted(metrics["prcs"].items())).items():
            if binary_file not in metadata_configs:
                continue
            ice = is_cross_eval(metadata_configs[binary_file])
            if ice != cross_eval_filter:
                continue
            precision, recall, _ = prc[0]
            auprc = metrics["auprcs"][binary_file][0]
            model_config = metadata_configs[binary_file]
            ax[ax_i].plot(recall, precision, label=f"{config_name(model_config)}", color=cmap.colors[counter[ice] % len(cmap.colors)])#  (AUC={auprc:.2f})")
            counter[ice] += 1
        ax[ax_i].set_xlabel("Recall")
        ax[ax_i].set_ylabel("Precision")
        ax[ax_i].set_title("$\\bf{a)}$ Internally Trained" if not cross_eval_filter else "$\\bf{b)}$ Externally Trained")
        ax[ax_i].legend(loc="upper right")
    plt.savefig(os.path.join(config.paths.plots, f"{name_prefix}_binary_prc_curves_{config.sql.name}.svg"))
    plt.close()

_SUMMARY_MODELS = [
    ("clmbr-t-base",         "clmbr-t-base"),
    ("clmbr-t-5k-csm",       "clmbr-t-5k-CSM"),
    ("simple-mamba",         "simple-mamba"),
    ("simple-ff",            "simple-ff"),
    ("simple-ff-count-only", "simple-ff-count-only"),
]

def plot_summary_panel(config, metrics, metadata_all, metadata_configs,
                       cross_eval_group=False, name_prefix="summary_panel"):
    """Six-panel summary figure (one version per cross_eval_group).

    Panels a-e: each subdivided into AUROC (left) and AUPRC (right) subpanels.
                Each subpanel shows the actual ROC / PR curve at every time horizon,
                one curve per horizon with its own color.
    Panel f: AUPRC/prevalence ratio horizon lines (mean ± CI) for all target models.
    """
    from matplotlib import gridspec as mgs
    from matplotlib.gridspec import GridSpecFromSubplotSpec

    cmap = plt.colormaps.get("journal_colormap")
    target_keys = {k for k, _ in _SUMMARY_MODELS}

    # ------------------------------------------------------------------ #
    # Select the best-AUPRC binary file per (model, horizon) pair         #
    # ------------------------------------------------------------------ #
    best_files: dict[tuple, str] = {}   # (mkey, horizon_days) → bf
    for bf, met_val in metrics["auprcs"].items():
        if bf not in metadata_configs:
            continue
        mc = metadata_configs[bf]
        mkey = model_name(mc)
        if mkey not in target_keys:
            continue
        if is_cross_eval(mc) != cross_eval_group:
            continue
        horizon = mc.horizon.upper.days
        key = (mkey, horizon)
        if key not in best_files or met_val[0][0] > metrics["auprcs"][best_files[key]][0][0]:
            best_files[key] = bf

    # ------------------------------------------------------------------ #
    # Build prevalances_lines for panel f (mirrors plot_horizon_metrics)  #
    # Includes _SUMMARY_MODELS plus CoreBEHRT / CEHRBERT.                 #
    # ------------------------------------------------------------------ #
    _panel_f_keys = target_keys | {"corebehrt", "cehrbert"}
    lines_prev = defaultdict(lambda: defaultdict(float))
    prevalances_lines = defaultdict(lambda: defaultdict(float))
    max_len_prev = 0
    for bf, met_val in metrics["auprcs"].items():
        if bf not in metadata_configs:
            continue
        mc = metadata_configs[bf]
        mkey = model_name(mc)
        if mkey not in _panel_f_keys or is_cross_eval(mc) != cross_eval_group:
            continue
        key = (mkey,)
        horizon = mc.horizon.upper.days
        lines_prev[key][horizon] = met_val[0]
        if metrics.get("prevalances", {}).get(bf):
            prevalances_lines[key][horizon] = metrics["prevalances"][bf][0]
        max_len_prev = max(len(lines_prev[key]), max_len_prev)

    cross_title = "Externally Trained" if cross_eval_group else "Internally Trained"

    fig = plt.figure(figsize=(18, 10))
    gs = mgs.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.20)

    _TICK_FS  = 6   # axis tick label font size
    _LABEL_FS = 7   # axis label font size
    _MODEL_FS = 11  # outer model-name title font size
    _PANEL_FS = 11  # panel letter font size

    # ------------------------------------------------------------------ #
    # Panels a–e: actual ROC and PR curves, one per horizon               #
    # ------------------------------------------------------------------ #
    for panel_i, (mkey, mnice) in enumerate(_SUMMARY_MODELS):
        row, col = divmod(panel_i, 3)
        gs_inner = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[row, col], wspace=0.30)
        ax_roc = fig.add_subplot(gs_inner[0, 0])
        ax_prc = fig.add_subplot(gs_inner[0, 1])

        model_horizons = sorted(h for (mn, h) in best_files if mn == mkey)
        horizon_colors = {h: cmap.colors[i % len(cmap.colors)]
                          for i, h in enumerate(model_horizons)}

        for horizon in model_horizons:
            bf = best_files[(mkey, horizon)]
            color = horizon_colors[horizon]
            label = f"{horizon // 30} m"

            if bf in metrics["rocs"]:
                fpr, tpr, _ = metrics["rocs"][bf][0]
                fpr_np = fpr.cpu().numpy() if hasattr(fpr, "cpu") else np.asarray(fpr)
                tpr_np = tpr.cpu().numpy() if hasattr(tpr, "cpu") else np.asarray(tpr)
                ax_roc.plot(fpr_np, tpr_np, color=color, linewidth=1.5, label=label)

            if bf in metrics["prcs"]:
                precision, recall, _ = metrics["prcs"][bf][0]
                recall_np  = recall.cpu().numpy()    if hasattr(recall,    "cpu") else np.asarray(recall)
                prec_np    = precision.cpu().numpy() if hasattr(precision, "cpu") else np.asarray(precision)
                ax_prc.plot(recall_np, prec_np, color=color, linewidth=1.5, label=label)

        for ax, xlabel, ylabel, leg_loc in [
            (ax_roc, "FPR",    "TPR",       "lower right"),
            (ax_prc, "Recall", "Precision", "upper right"),
        ]:
            ax.margins(x=0.02, y=0.02)
            ax.set_xlabel(xlabel, fontsize=_LABEL_FS)
            ax.set_ylabel(ylabel, fontsize=_LABEL_FS)
            ax.tick_params(labelsize=_TICK_FS)
            ax.set_title("")
            if model_horizons:
                ax.legend(fontsize=_TICK_FS, loc=leg_loc)

        # Panel letter outside the top-left corner of the AUROC subpanel
        ax_roc.text(-0.18, 1.02, f"{chr(ord('a') + panel_i)})",
                    transform=ax_roc.transAxes, fontsize=_PANEL_FS, fontweight="bold",
                    va="bottom", ha="left", clip_on=False)

        # Unified model-name title centered above both subpanels
        subpos = gs[row, col].get_position(fig)
        fig.text((subpos.x0 + subpos.x1) / 2, subpos.y1 + 0.005,
                 mnice, ha="center", va="bottom",
                 fontsize=_MODEL_FS, fontweight="bold")

    # ------------------------------------------------------------------ #
    # Panel f: AUPRC / prevalence horizon lines (mean ± CI)               #
    # ------------------------------------------------------------------ #
    ax6 = fig.add_subplot(gs[1, 2])
    counter = defaultdict(int)
    horizons_sorted_last = {}
    for (mkey,), horizons in sorted(lines_prev.items(), key=lambda kv: kv[0][0]):
        if len(horizons) < max_len_prev:
            continue
        key = (mkey,)
        horizons_sorted = {
            k // 30: np.array(horizons[k]) / prevalances_lines[key][k]
            for k in sorted(horizons)
            if prevalances_lines[key].get(k, 0) > 0
        }
        if not horizons_sorted:
            continue
        x, yerr = zip(*horizons_sorted.items())
        yerr = np.stack(yerr)
        counter[True] += 1
        color = cmap.colors[counter[True] % len(cmap.colors)]
        mlabel = config.plot.names.get(mkey, mkey)
        if len(yerr.shape) == 1:
            ax6.errorbar(x, yerr, label=mlabel, color=color, linestyle="-")
        else:
            ymid = yerr[:, 0]
            ybnd = (yerr[:, 2] - ymid).T
            ax6.errorbar(x, ymid, yerr=ybnd, label=mlabel,
                         color=color, linestyle="-")
        horizons_sorted_last = horizons_sorted

    if horizons_sorted_last:
        baseline_1 = [1] * len(horizons_sorted_last)
        ax6.plot(list(horizons_sorted_last.keys()), baseline_1,
                 label="Random Classifier", color="red", linestyle="--")
        ax6.set_xticks(list(horizons_sorted_last.keys()))

    ax6.set_xlabel("Horizon (months)", fontsize=_LABEL_FS)
    ax6.set_ylabel("AUPRC / Prevalence", fontsize=_LABEL_FS)
    ax6.tick_params(labelsize=_TICK_FS)
    ax6.set_title(f"Improvement over Random\n({cross_title})", fontsize=_MODEL_FS, fontweight="bold")
    ax6.legend(ncol=2, loc="upper right", fontsize=_TICK_FS)
    ax6.text(-0.18, 1.02, "f)", transform=ax6.transAxes,
             fontsize=_PANEL_FS, fontweight="bold", va="bottom", ha="left", clip_on=False)

    ce_suffix = "_ce" if cross_eval_group else ""
    for ext in ("svg", "png"):
        kw = {"bbox_inches": "tight"} if ext == "svg" else {"bbox_inches": "tight", "dpi": 300}
        plt.savefig(os.path.join(config.paths.plots,
                                 f"{name_prefix}_{config.sql.name}{ce_suffix}.{ext}"), **kw)
    plt.close()


def plot_horizon_metrics(config, metrics, metadata_all, metadata_configs, config_filter = None, name_prefix = "all"):
    cmap = plt.colormaps.get("journal_colormap")
    # Plot AUPRC and AUROC as a function of days
    lines = defaultdict(lambda: defaultdict(float))  # (metric, cross-task) => horizon => met_val
    prevalances_lines = defaultdict(lambda: defaultdict(float))  # same keys => horizon => prevalance
    dset_name = config.plot.names.get(config.sql.name, config.sql.name)
    max_len = 0
    for val in ["aurocs", "auprcs"]:
        for binary_file, met_val in metrics[val].items():
            if binary_file not in metadata_configs:
                continue
            key = (val, is_cross_eval(metadata_configs[binary_file]), model_name(metadata_configs[binary_file]))
            horizon = metadata_configs[binary_file].horizon.upper.days
            lines[key][horizon] = met_val[0]
            if binary_file in metrics.get("prevalances", {}) and metrics["prevalances"][binary_file]:
                prevalances_lines[key][horizon] = metrics["prevalances"][binary_file][0]
            max_len = max(len(lines[key]), max_len)

    lines = dict(sorted(lines.items()))

    #
    for met_sel, met_name in [("auprcs", "AUPRC"), ("aurocs", "AUPRC")]:
        counter = defaultdict(int)
        plt.clf()
        fig, ax = plt.subplots(2, 1)
        plt.suptitle(f"{met_name} vs. Prediction Horizon ({dset_name})")
        for (metric, cross_eval, mname), horizons in lines.items():
            if met_sel != metric or len(horizons) < max_len:
                continue
            ax_i = int(cross_eval)
            ax[ax_i].set_title("Internally Trained" if not cross_eval else "Externally Trained")
            if cross_eval:
                ax[ax_i].set_xlabel("Horizon (months)")
            ax[ax_i].set_ylabel("AUC")
            horizons_sorted = {k // 30: horizons[k] for k in sorted(horizons.keys())} # ascending
            counter[cross_eval] += 1
            x, yerr = zip(*horizons_sorted.items())
            yerr = np.stack(yerr)
            if len(yerr.shape) == 1:
                ax[ax_i].errorbar(x, yerr, label=mname,
                                  color=cmap.colors[counter[cross_eval] % len(cmap.colors)], marker="o", linestyle="-",
                                  markersize=5)
            else:
                ymid = yerr[:, 0]
                ybnd = (yerr[:, 2] - ymid).T # symmetrical
                ax[ax_i].errorbar(x, ymid, yerr=ybnd, label=mname, color=cmap.colors[counter[cross_eval] % len(cmap.colors)], linestyle="-", markersize=5)
            ax[ax_i].legend()
        for ax_i in [0, 1]:
            ax[ax_i].set_xticks(list(horizons_sorted.keys()))
        plt.savefig(os.path.join(config.paths.plots, f"{name_prefix}_horizon_{met_sel}_curves_{config.sql.name}.svg"))
        plt.close()

    # Extra for just AUPRC over baseline prevalance
    for met_sel, met_name in [("auprcs", "AUPRC")]:
        for cross_eval_group in [True, False]:
            counter = defaultdict(int)
            plt.clf()
            fig, ax = plt.subplots(1, 1)
            cross_eval_title = "Internally Trained" if not cross_eval_group else "Externally Trained"
            plt.suptitle(f"{met_name} / Prevalence Ratio  vs. Prediction Horizon ({dset_name}, {cross_eval_title})")
            ax.set_xlabel("Horizon (months)")
            ax.set_ylabel("AUC / Prevalence Ratio")
            for (metric, cross_eval, mname), horizons in lines.items():
                # if mname == "dcm-base-paper":
                #     continue
                if met_sel != metric or len(horizons) < max_len:
                    continue
                if cross_eval != cross_eval_group:
                    continue
                # ax_i = int(cross_eval)
                # ax.set_title("$\\bf{a)}$ Internally Trained" if not cross_eval else "$\\bf{b)}$ Externally Trained")
                key = (met_sel, cross_eval, mname)
                horizons_sorted = {k // 30: np.array(horizons[k]) / prevalances_lines[key][k] for k in sorted(horizons.keys())} # ascending
                x, yerr = zip(*horizons_sorted.items())
                yerr = np.stack(yerr)
                counter[cross_eval] += 1
                if len(yerr.shape) == 1:
                    ax.errorbar(x, yerr, label=mname,
                                      color=cmap.colors[counter[cross_eval] % len(cmap.colors)], marker="o", linestyle="-",
                                      markersize=5)
                else:
                    ymid = yerr[:, 0]
                    ybnd = (yerr[:, 2] - ymid).T # symmetrical
                    ax.errorbar(x, ymid, yerr=ybnd, label=mname, color=cmap.colors[counter[cross_eval] % len(cmap.colors)], linestyle="-", markersize=5)
            baseline_1 = [1 for _ in range(len(horizons_sorted))]
            # for ax_i in [0, 1]:
            ax.plot(list(horizons_sorted.keys()), baseline_1, label="Random Classifier", color="red", linestyle="--")
            ax.set_xticks(list(horizons_sorted.keys()))
            ax.legend(ncol=2, loc="upper right")
            ce_suffix = "_ce" if cross_eval_group else ""
            plt.savefig(os.path.join(config.paths.plots, f"{name_prefix}_bp_horizon_{met_sel}_curves_{config.sql.name}{ce_suffix}.svg"))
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
            "Asian": "Asian/American Indian",
            "American Indian or Alaska Native": "Asian/American Indian",
            "Other Pacific Islander": "Asian/American Indian",
            "White": "White",
            "Black or African American": "Black or African American",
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

    if value_remap is not None:
        pq_table = pq_table.with_columns(
            (polars.col(column_name).str.strip_chars().replace(value_remap).alias(column_name))
        )
    # Remap nulls to "Unknown"
    pq_table = pq_table.with_columns(
        (polars.col(column_name).fill_null(unk_value).alias(column_name))
    )

    unique_values = pq_table[column_name].unique().to_list()
    unique_values = [x for x in unique_values]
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
    df.to_csv(os.path.join(config.paths.plots, f"{column_name}_{config.aggregate_by_patient_characteristics}_metrics.csv"))
    # Plot the metrics side by side in a bar chart
    selected_metrics = [column_name] + config.plot.metrics
    df_sel = df[selected_metrics].melt(id_vars=[column_name], value_name="value")
    try:
        sns.catplot(df_sel, hue=column_name, col="variable", y="value", kind="bar")
        plt.suptitle(f"{config.plot.names.get(column_name, column_name)} Metrics \n {config_subtitle(config, metadata_configs_selected)}")
        plt.tight_layout()
        plt.savefig(os.path.join(config.paths.plots, f"{column_name}_{config.aggregate_by_patient_characteristics}_metrics.svg"))
    except:
        pass # Didn't end up using these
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
    df.to_csv(os.path.join(config.paths.plots, f"{column_name}_{config.aggregate_by_patient_characteristics}_metrics.csv"))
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
        breakpoint_upper = np.arange(35, 85, 5)
        breakpoint_lower = breakpoint_upper - 5
    elif column_name == "encounter_count_neurosurgery":
        breakpoint_upper = [1, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100]
        breakpoint_lower = [0] + breakpoint_upper[:-1]
    elif column_name == "encounter_count":
        breakpoint_upper = [10, 30, 50, 100, 200, 300, 500, 1000]
        breakpoint_lower = [0] + breakpoint_upper[:-1]
    elif column_name == "token_count":
        breakpoint_upper = [10, 50, 100, 500, 1000, 5000, 10000]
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
    if column_name in ["oov_ratio", "inv_count", "oov_count", "extended_oov_count", "extended_inv_count", "extended_oov_ratio", "token_count", "extended_token_count", "note_length_words_tot", "note_count", "note_length_chars_tot"]:
        if config.get("no_notes") and column_name in ["note_length_words_tot", "note_count", "note_length_chars_tot"]:
            return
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

        if len(result_selected_filtered) == 0:
            continue
        # Compute the AUROC for this subset
        result_selected_filtered = {column_name: result_selected_filtered.to_arrow()}
        metrics = aggregate_binary_outcomes(config, result_selected_filtered, metadata_selected, metadata_configs_selected, print_table=False)
        metrics_agg["n"][uv] = len(result_selected_filtered[column_name])
        metrics_agg["prevalence"][uv] = np.sum(result_selected_filtered[column_name]["labels"]) / len(result_selected_filtered[column_name])

        for metric in metrics:
            # Skip metrics that are not scalars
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
    df.to_csv(os.path.join(config.paths.plots, f"{column_name}_{config.aggregate_by_patient_characteristics}_metrics.csv"))

    # Plot the metrics side by side in a bar chart
    selected_metrics = config.plot.metrics
    cmap = plt.colormaps.get("journal_colormap")
    color_a = cmap.colors[1]
    color_b = cmap.colors[2]
    for sel_metric in selected_metrics:
        fig, ax = plt.subplots()
        sns.barplot(df, x="upper", y="n", ax=ax, alpha=0.5, color=color_a)
        ax.set_xlabel(f"{config.plot.names.get(column_name, column_name)}")
        ax.set_ylabel(config.plot.names.get("n", "n"), color=color_a)
        # Set x-ticks to two significant figures
        ax.set_xticklabels([f"({l:.3g}, {u:.4g}]" for l, u in zip(df["lower"], df["upper"])], rotation=90)
        ax2 = ax.twinx()
        ax2.set_ylabel(config.plot.names.get(sel_metric, sel_metric), color=color_b)
        sns.lineplot(df[sel_metric], ax=ax2, marker="o", sort=False, color=color_b)
        plt.title(config_subtitle(config, metadata_configs_selected))
        plt.suptitle(f"{config.plot.names.get(column_name, column_name)} vs. {config.plot.names.get(sel_metric, sel_metric)}")
        plt.tight_layout()
        plt.savefig(os.path.join(config.paths.plots, f"{column_name}_{sel_metric}_{config.aggregate_by_patient_characteristics}.svg"))

    return sub_res


def _subgroup_auprc(config, result_polars, col_name, group_ids, metadata_selected, metadata_configs_selected):
    """Return (auprc, n) for a patient subgroup, or (None, 0) if not computable."""
    filtered = result_polars.filter(polars.col("id").is_in(group_ids))
    n = len(filtered)
    if n == 0:
        return None, 0
    metrics = aggregate_binary_outcomes(
        config, {col_name: filtered.to_arrow()},
        metadata_selected, metadata_configs_selected, print_table=False,
    )
    vals = metrics.get("auprcs", {}).get(col_name, [])
    if not vals:
        return None, n
    auprc = vals[0][0] if isinstance(vals[0], Sequence) else vals[0]
    return auprc, n


def plot_characteristics_panel(config, pq_tables, result_selected, metadata_selected, metadata_configs_selected):
    from matplotlib import gridspec as mgs

    cmap = plt.colormaps.get("journal_colormap")
    result_polars = polars.from_arrow(result_selected)
    agg_key = config.aggregate_by_patient_characteristics

    fig = plt.figure(figsize=(16, 10))
    gs = mgs.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    _PANEL_FS  = 11
    _TICK_FS   = 8
    _LABEL_FS  = 9
    _AMBER     = (230/255, 159/255,   0/255)   # AUPRC markers
    _TEAL      = (  0/255, 128/255, 128/255)   # patient-count bars

    def _find_col(col_candidates):
        for col_name in col_candidates:
            for tbl in pq_tables.values():
                if col_name in tbl.columns:
                    return col_name, tbl
        return None, None

    panels = [
        ("a", ["age"],                                        True),
        ("b", ["std_gender", "gender_source_value"],          False),
        ("c", ["race_source_value", "std_race"],              False),
        ("d", ["std_insurance_type", "payer_concept_name"],   False),
        ("e", ["encounter_count"],                            True),
        ("f", ["encounter_count_neurosurgery"],               True),
    ]

    _BIN_BREAKPOINTS = {
        "age": (
            list(np.arange(30, 80, 5)),
            list(np.arange(35, 85, 5)),
        ),
        "encounter_count": (
            [0,  10,  30,  50, 100, 200, 300,  500],
            [10, 30,  50, 100, 200, 300, 500, 1000],
        ),
        "encounter_count_neurosurgery": (
            [0,  1,  5, 10, 15, 20, 25, 30, 40,  50,  75],
            [1,  5, 10, 15, 20, 25, 30, 40, 50,  75, 100],
        ),
    }

    _INSURANCE_UNK = "Other"
    _RACE_UNK      = "Unknown/Other/Unable to Answer"
    _STD_RACE_UNK  = "Unknown/Other"

    _CATEGORICAL_REMAP = {
        "std_gender": (
            "Unknown",
            {"1": "Male", "2": "Female"},
        ),
        "gender_source_value": (
            "Unknown",
            {"M": "Male", "F": "Female", "Male": "Male", "Female": "Female",
             "m": "Male", "f": "Female"},
        ),
        "std_insurance_type": (
            _INSURANCE_UNK,
            {"DENTAL": _INSURANCE_UNK, "SELFPAY": "Self Pay", "MEDICARE": "Medicare",
             "OTHERPUBLIC": "Other Public", "PRIVATE": "Private", "OTHER": _INSURANCE_UNK,
             "MEDICAID": "Medicaid", "RESEARCH": _INSURANCE_UNK, "UNKNOWN": _INSURANCE_UNK},
        ),
        "race_source_value": (
            _RACE_UNK,
            {"Unable to Answer": _RACE_UNK, "Other": _RACE_UNK, "Unknown": _RACE_UNK,
             "Asian": "Asian/American Indian",
             "American Indian or Alaska Native": "Asian/American Indian",
             "Other Pacific Islander": "Asian/American Indian",
             "White": "White", "Black or African American": "Black or African American"},
        ),
        "std_race": (
            _STD_RACE_UNK,
            {"101": "Caucasian",
             "203": "African American",
             "462": "Asian", "431": "Asian", "547": "Asian",
             "421": "Asian", "466": "Asian", "411": "Asian",
             "613": "Hispanic/Latino", "615": "Hispanic/Latino",
             "511": "Pacific Islander", "501": "Pacific Islander",
             "M41": "Native American/Alaskan Native",
             "676": _STD_RACE_UNK,
             "699": _STD_RACE_UNK, "997": _STD_RACE_UNK, "998": _STD_RACE_UNK},
        ),
        "payer_concept_name": (
            _INSURANCE_UNK,
            {"Managed Care, Unspecified": "Private", "Medicare": "Medicare",
             "Medicare Managed Care": "Medicare", "Blue Cross Managed Care": "Private",
             "Medicaid": "Medicaid", "Private Health Insurance": "Private",
             "Private Health Insurance - Indemnity": "Private", "Medicaid Managed Care": "Medicaid",
             "Managed Care Preferred Provider Organization (PPO)": "Private",
             "Medicare supplemental policy (as second payer)": "Private",
             "Managed Care Health Management Organization (HMO)": "Private",
             "Miscellaneous Program": _INSURANCE_UNK,
             "Military Treatment Facility - TRICARE For Life (TFL)": _INSURANCE_UNK,
             "Worker's Compensation": _INSURANCE_UNK, "Department of Veterans Affairs": _INSURANCE_UNK,
             "DoD TRICARE Prime - Health Management Organization (HMO)": _INSURANCE_UNK,
             "VA Civilian Health and Medical Program for the VA (CHAMPVA)": _INSURANCE_UNK},
        ),
    }

    for panel_i, (letter, col_candidates, is_bins) in enumerate(panels):
        row, col_idx = divmod(panel_i, 3)
        ax = fig.add_subplot(gs[row, col_idx])
        ax.set_title(f"$\\bf{{{letter})}}$", fontsize=_PANEL_FS, loc="left")

        col_name, pq_table = _find_col(col_candidates)
        if col_name is None:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        labels, values, counts = [], [], []

        if is_bins:
            if pq_table[col_name].dtype == polars.Duration:
                pq_table = pq_table.with_columns(
                    polars.col(col_name).dt.total_days().clip(1, 365 * 100)
                )
            bp_lo, bp_hi = _BIN_BREAKPOINTS.get(col_name, ([], []))
            for lo, hi in zip(bp_lo, bp_hi):
                ids = pq_table.filter(
                    polars.col(col_name).is_between(lo, hi, closed="right")
                )[config.sql.export.patient_id]
                auprc, n = _subgroup_auprc(config, result_polars, col_name, ids,
                                           metadata_selected, metadata_configs_selected)
                if auprc is not None:
                    labels.append(f"({lo:.3g}, {hi:.4g}]")
                    values.append(auprc)
                    counts.append(n)
        else:
            unk_val = "Unknown"
            vr = None
            if col_name in _CATEGORICAL_REMAP:
                unk_val, vr = _CATEGORICAL_REMAP[col_name]
            if pq_table[col_name].dtype != polars.String:
                pq_table = pq_table.with_columns(polars.col(col_name).cast(polars.String))
            if vr is not None:
                pq_table = pq_table.with_columns(
                    polars.col(col_name).str.strip_chars().replace(vr).alias(col_name)
                )
            pq_table = pq_table.with_columns(polars.col(col_name).fill_null(unk_val).alias(col_name))
            for uv in sorted(pq_table[col_name].unique().to_list(), key=str):
                ids = pq_table.filter(polars.col(col_name).eq(uv))[config.sql.export.patient_id]
                auprc, n = _subgroup_auprc(config, result_polars, col_name, ids,
                                           metadata_selected, metadata_configs_selected)
                if auprc is not None:
                    labels.append(str(uv))
                    values.append(auprc)
                    counts.append(n)

        if not labels:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        x_pos = list(range(len(labels)))

        # Primary y-axis: patient count bars (teal bars, black axis)
        ax.bar(x_pos, counts, color=_TEAL, alpha=0.85)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=_TICK_FS, rotation=45, ha="right")
        ax.set_ylabel("Patient Count", fontsize=_LABEL_FS)
        ax.tick_params(axis="y", labelsize=_TICK_FS)

        # Twin y-axis: AUPRC line + markers (amber)
        ax2 = ax.twinx()
        ax2.plot(x_pos, values, color=_AMBER, linewidth=1.2, zorder=2)
        ax2.scatter(x_pos, values, color=_AMBER, zorder=3, s=20, marker="D")
        ax2.set_ylabel("AUPRC", fontsize=_LABEL_FS, color=_AMBER)
        ax2.tick_params(axis="y", labelsize=_TICK_FS, colors=_AMBER)
        ax2.spines["right"].set_color(_AMBER)
        ax2.set_ylim(bottom=0)

    fig.savefig(os.path.join(config.paths.plots, f"characteristics_panel_{agg_key}.svg"))
    fig.savefig(os.path.join(config.paths.plots, f"characteristics_panel_{agg_key}.png"), dpi=150)
    plt.close(fig)


def plot_feature_importance(config, feature_attributions, name_scorings, metadata_all, metadata_configs, config_filter = None, name_prefix = "all", ontology=None):
    if config_filter is not None:
        metadata_configs = {k: v for k, v in metadata_configs.items() if config_filter(v)}

    feature_attributions = {k: (k, polars.read_parquet(os.path.join(config.paths.results, k))) for k, v in feature_attributions}
    name_scorings = {k: (k, polars.read_parquet(os.path.join(config.paths.results, k))) for k, v in name_scorings}


    # Plot tables of most important features
    def get_desc(code):
        res = ontology.get_description(code)
        if res is None:
            return code
        return str(res)

    if os.path.exists(os.path.join(config.paths.plots, f"feature_importance.xlsx")):
        os.remove(os.path.join(config.paths.plots, f"feature_importance.xlsx"))

    seen_workbooks = set()
    with xlsxwriter.Workbook(os.path.join(config.paths.plots, f"feature_importance.xlsx"), {'nan_inf_to_errors': True}) as workbook:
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
            plt.clf()
            plt.rcParams["savefig.dpi"] = 300
            plt.rcParams["figure.figsize"] = (8, 6)
            fig, ax = plt.subplots()
            n_plot_feats = 20
            if "name" in feature_attribution:
                names = feature_attribution["name"].to_list()
            else:
                names = feature_attribution["code"].to_list()
            attrs = feature_attribution["attrib_1_mean"].to_list()
            names, attrs = zip(*filter(lambda x: x[1] != 0, zip(names, attrs)))
            # Escape latex characters
            names = [re.sub(r"([_&%$#])", r"\\\1", x).strip() for x in names]
            # Truncate names
            names = [(f"{x[:30]}..." if len(x) > 30 else x) for x in names]
            y_vals = np.arange(len(names[:n_plot_feats]))
            y_text = names[:n_plot_feats][::-1]
            x_values = attrs[:n_plot_feats][::-1]
            ax.barh(y_vals, x_values)
            ax.set_yticks(y_vals)
            ax.set_yticklabels(y_text)
            ax.set_xlabel("Mean Feature Importance")
            ax.set_ylabel("Feature Name")
            ax_title = f"Feature Importance ({config_subtitle(config, mdata, no_dataset=False).replace(' - ', ', ')})"
            ax.set_title(ax_title)
            plt.tight_layout()
            plt.savefig(os.path.join(config.paths.plots, f"{fa_metadata}_feature_importance.svg"))
            table_name = mdata_subtitle.replace(r" ", "") + "_" + str(len(seen_workbooks))
            seen_workbooks.add(table_name)

            feature_attribution.write_excel(workbook=workbook, worksheet=table_name[:31])
            feature_attribution.write_csv(os.path.join(config.paths.plots, f"{table_name}_feature_importance.csv"))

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
    #     plt.savefig(os.path.join(config.paths.plots, f"{nice_model_name}_feature_importance_{nice_score_name}.png"))
    #     plt.close(fig)


def wandb_plots(config):
    # Iterate through each wandb plot
    wandb_data = [x for x in os.listdir(config.paths.results) if ("wandb" in x and "._" not in x and ".~" not in x)]
    data = polars.read_csv(os.path.join(config.paths.results, wandb_data[0]))

    fig, ax = plt.subplots()
    # Drop any columns with _MIN, _MAX, _step
    data = data.drop([x for x in data.columns if ("_MIN" in x or "_MAX" in x or "_step" in x or len(x.split(" - ")) < 2)])
    # Iterate and plot each relevant col
    color_ct = 0
    cmap = plt.colormaps.get("journal_colormap")
    for col in data.iter_columns():
        name_parts = [x.strip() for x in col.name.split(" - ")]
        if len(name_parts) < 2:
            continue
        uratio = name_parts[0].split()[-1]
        uratio = "None" if uratio == "none" else uratio
        points = [float(x) for x in col.to_list() if x != '']
        x = list(range(len(points)))
        ax.plot(x, points, label=uratio, color=cmap.colors[color_ct], marker="o", markersize=5)
        color_ct += 1
    ax.set_ylabel("Validation Loss")
    ax.set_xlabel("Epoch")
    handles, labels = ax.get_legend_handles_labels()
    sorted_hl = sorted(zip(handles, labels), key=lambda h: int(h[1]) if h[1] != "None" else 1e6)
    sorted_l, sorted_h = zip(*sorted_hl)
    ax.legend(sorted_l, sorted_h)

    plt.suptitle(f"Undersampling Ratio Performance ({config.plot.names.get(config.sql.name, config.sql.name)}) - clmbr-t-base")
    plt.tight_layout()
    plt.savefig(os.path.join(config.paths.plots, "undersampling.png"))
    pass


def load_results_dir(results_dir, date_after, date_before, no_notes, cross_eval_only=False):
    """Scan results_dir for binary parquet files, applying the standard date/checkpoint filters.

    cross_eval_only=True restricts to files whose name or embedded config marks them as cross-eval,
    which keeps the scan narrow when loading the sibling dataset directory.
    Returns list of (filename, metadata) pairs; filenames are relative to results_dir.
    """
    if not os.path.isdir(results_dir):
        return []
    binary_files = []
    for cand in os.listdir(results_dir):
        if not cand.endswith(".parquet"):
            continue
        if cand.endswith("_attributions.parquet") or cand.endswith("_feature_score.parquet"):
            continue
        if cross_eval_only and "cross_eval" not in cand:
            continue
        cand_path = os.path.join(results_dir, cand)
        if os.path.getmtime(cand_path) < date_after.timestamp():
            continue
        if os.path.getmtime(cand_path) > date_before.timestamp():
            continue
        metadata = pq.read_metadata(cand_path)
        if "dcm-base-paper" not in cand and "cross_eval" not in cand:
            try:
                checkpoint_date = metadata.metadata[b"checkpoint"].decode("utf-8").split("_")[-1].replace(".ckpt", "")
                checkpoint_date = "-".join(checkpoint_date.split("-")[:3])
                checkpoint_date = datetime.datetime.strptime(checkpoint_date, "%Y-%m-%d")
                if checkpoint_date < date_after or checkpoint_date > date_before:
                    continue
            except Exception:
                pass
        if b"task" in metadata.metadata and metadata.metadata[b"task"] == b"binary":
            binary_files.append((cand, metadata))
    return binary_files


def plot_generalization_gap(config, internal_metrics, internal_metadata_configs,
                            cross_metrics, cross_metadata_configs,
                            name_prefix="generalization_gap"):
    """Line plot of internal minus cross-eval AUROC/AUPRC gap vs. prediction horizon.

    One line per _SUMMARY_MODELS model, two subplots: AUROC gap (left) and AUPRC gap (right).
    Positive gap means the model loses performance when transferring to the other dataset.
    Error bars propagate bootstrap CIs as sqrt(CI_A^2 + CI_B^2).
    """
    cmap = plt.colormaps.get("journal_colormap")
    target_keys = {k for k, _ in _SUMMARY_MODELS}

    def _best_per_horizon(metrics_dict, metadata_configs_dict, cross_eval_flag):
        """Return {(mkey, horizon_days): (mean, ci_lo, ci_hi)} for the given metric dict."""
        best_files = {}
        for bf, val_list in metrics_dict.items():
            if bf not in metadata_configs_dict:
                continue
            mc = metadata_configs_dict[bf]
            mkey = model_name(mc)
            if mkey not in target_keys:
                continue
            if is_cross_eval(mc) != cross_eval_flag:
                continue
            try:
                horizon = mc.horizon.upper.days
            except Exception:
                continue
            key = (mkey, horizon)
            if key not in best_files or val_list[0][0] > metrics_dict[best_files[key]][0][0]:
                best_files[key] = bf
        return {
            key: metrics_dict[bf][0]  # [mean, ci_lo, ci_hi]
            for key, bf in best_files.items()
        }

    internal_auroc = _best_per_horizon(internal_metrics["aurocs"], internal_metadata_configs, False)
    internal_auprc = _best_per_horizon(internal_metrics["auprcs"], internal_metadata_configs, False)
    cross_auroc    = _best_per_horizon(cross_metrics["aurocs"],    cross_metadata_configs,    True)
    cross_auprc    = _best_per_horizon(cross_metrics["auprcs"],    cross_metadata_configs,    True)

    _TICK_FS  = 6
    _LABEL_FS = 7
    _MODEL_FS = 11

    _DATASET_PAIR = {"bjc": "merative", "merative": "bjc"}
    _other_sql_name = _DATASET_PAIR.get(config.sql.name, "")
    other_name = config.plot.names.get(_other_sql_name, _other_sql_name) if _other_sql_name else "Other Dataset"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    #fig.suptitle(
    #    f"Generalization Gap: {config.plot.names.get(config.sql.name, config.sql.name)} Internal to {other_name} External",
    #    fontsize=_MODEL_FS,
    #)

    for ax, (int_vals, ce_vals, metric_label, panel_letter) in zip(axes, [
        (internal_auroc, cross_auroc, "AUROC Gap (Internal − Cross-Eval)", "a"),
        (internal_auprc, cross_auprc, "AUPRC Gap (Internal − Cross-Eval)", "b"),
    ]):
        plotted_any = False
        for color_i, (mkey, mnice) in enumerate(_SUMMARY_MODELS):
            horizons = sorted({h for (mk, h) in int_vals if mk == mkey} & {h for (mk, h) in ce_vals if mk == mkey})
            if not horizons:
                continue

            x, ymid, yerr_lo, yerr_hi = [], [], [], []
            for h in horizons:
                iv = int_vals.get((mkey, h))
                cv = ce_vals.get((mkey, h))
                if iv is None or cv is None:
                    continue
                gap = iv[0] - cv[0]
                # Propagate CI half-widths in quadrature
                iv_hw = (iv[2] - iv[1]) / 2
                cv_hw = (cv[2] - cv[1]) / 2
                gap_hw = np.sqrt(iv_hw ** 2 + cv_hw ** 2)
                x.append(h // 30)
                ymid.append(gap)
                yerr_lo.append(gap_hw)
                yerr_hi.append(gap_hw)

            if not x:
                continue
            color = cmap.colors[color_i % len(cmap.colors)]
            mlabel = config.plot.names.get(mkey, mnice)
            ax.errorbar(x, ymid, yerr=[yerr_lo, yerr_hi],
                        label=mlabel, color=color, marker="o", linestyle="-",
                        markersize=4, linewidth=1.5, capsize=3)
            plotted_any = True

        ax.axhline(0, color="red", linestyle="--", linewidth=1, label="No gap")
        ax.set_xlabel("Horizon (months)", fontsize=_LABEL_FS)
        ax.set_ylabel(metric_label, fontsize=_LABEL_FS)
        ax.tick_params(labelsize=_TICK_FS)
        if plotted_any:
            ax.legend(fontsize=_TICK_FS, loc="upper left")
        ax.text(-0.12, 1.02, f"{panel_letter})", transform=ax.transAxes,
                fontsize=_MODEL_FS, fontweight="bold", va="bottom", ha="left", clip_on=False)

    plt.tight_layout()
    for ext in ("svg", "png"):
        kw = {"bbox_inches": "tight"} if ext == "svg" else {"bbox_inches": "tight", "dpi": 300}
        plt.savefig(os.path.join(config.paths.plots, f"{name_prefix}_{config.sql.name}_to_{other_name}.{ext}"), **kw)
    plt.close()


@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig):
    lightning.seed_everything(config.seed)
    global baseline_prevalance, test_set_prevalance, test_set_total

    no_notes = config.get("no_notes", False)
    date_after = datetime.datetime.strptime(config.get("date_after"), "%Y-%m-%d")
    date_before = datetime.datetime.strptime(config.get("date_before"), "%Y-%m-%d")

    # Iterate through and read all of the metadata for the parquet files
    binary_files = load_results_dir(config.paths.results, date_after, date_before, no_notes)




    # Iterate through and read all the feature attributions
    attribution_files = [x for x in os.listdir(config.paths.results) if x.endswith("_attributions.parquet")]
    attributions = []
    for cand in attribution_files:
        # Read the metadata
        metadata = pq.read_metadata(os.path.join(config.paths.results, cand))
        attributions.append((cand, metadata))

    # Iterate through and read all the feature attributions
    feature_score_files  = [x for x in os.listdir(config.paths.results) if x.endswith("_feature_score.parquet")]
    feature_scores = []
    for cand in feature_score_files:
        # Read the metadata
        metadata = pq.read_metadata(os.path.join(config.paths.results, cand))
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
    colormap = ListedColormap(["#374E55", "#DF8F44", "#00A1D5", "#B24745", "#79AF97", "#6A6599", "#80796B"])
    plt.colormaps.register(cmap=colormap, name="journal_colormap")
    # plt.set_cmap(colormap)
    #plt.rc('text', usetex=True)

    if config.sql.name == "bjc":
        wandb_plots(config)

    # Collate the results
    # TODO: remove once CEHRBERT/CoreBEHRT have valid positive results
    _SKIP_MODELS = {} # {"cehrbert", "corebehrt"}

    results = {}
    metadata_all = {}
    metadata_configs = {}
    for binary_file, metadata in binary_files:
        # Read the parquet file
        table = pq.read_table(os.path.join(config.paths.results, binary_file))
        if table.shape[0] == 0:
            continue
        if b"config" in metadata.metadata:
            file_config = OmegaConf.create(metadata.metadata[b"config"].decode("utf-8"))
        else:
            file_config = config
        if any(s in model_name(file_config).lower() for s in _SKIP_MODELS):
            continue
        results[binary_file] = table
        metadata_all[binary_file] = metadata
        metadata_configs[binary_file] = file_config

    baseline_prevalance = {
        bf: np.array(t.column("labels").to_pylist()).flatten().mean()
        for bf, t in results.items()
    }



    if config.get("aggregate_by_patient_characteristics", None) is not None:
        # Only results for one model outcome.
        result_selected = results[config.aggregate_by_patient_characteristics]
        metadata_selected = metadata_all[config.aggregate_by_patient_characteristics]
        metadata_configs_selected = metadata_configs[config.aggregate_by_patient_characteristics]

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

        _PANEL_COLS = {
            "age", "std_gender", "gender_source_value",
            "race_source_value", "std_race",
            "std_insurance_type", "payer_concept_name",
            "encounter_count", "encounter_count_neurosurgery",
        }

        sub_res = []
        for fn in pq_tables.keys():
            if "label_condensed" in fn or "note" in fn:
                continue
            pq_table = pq_tables[fn]
            pq_table_meta = pq_table_metas[fn]
            for col_name, col_type in pq_table_meta.metadata.items():
                if b"ARROW" in col_name:
                    continue
                if col_name.decode("utf-8") not in _PANEL_COLS:
                    continue
                elif col_type == b"list":
                    sub_res = plot_characteristic_set(config, result_selected, metadata_selected, metadata_configs_selected, pq_table, col_name, pq_tables)
                elif col_type == b"categorical":
                    sub_res = plot_characteristic_categorical(config, result_selected, metadata_selected, metadata_configs_selected, pq_table, col_name, pq_tables)
                elif col_type == b"int" or col_type == b"timestamp" or col_type == b"float":
                    sub_res = plot_characteristic_bins(config, result_selected, metadata_selected, metadata_configs_selected, pq_table, col_name, pq_tables)
                if sub_res is not None:
                    overall_table_results.extend(sub_res)

        overall_table_results = polars.DataFrame(overall_table_results)
        overall_table_results.write_excel(os.path.join(config.paths.plots, "overall_characteristics.xlsx"))

        plot_characteristics_panel(config, pq_tables, result_selected, metadata_selected, metadata_configs_selected)

        # Plot the statistical averages

    plot_feature_importance(config, attributions, feature_scores, metadata_all, metadata_configs, ontology=ontology, config_filter=None)

    metrics = aggregate_binary_outcomes(config, results, metadata_all, metadata_configs, tgt_sensitivity=None)

    # Load cross-eval results from sibling dataset directory for generalization gap plot
    results_root = os.path.dirname(config.paths.results)
    _DATASET_PAIR = {"bjc": "merative", "merative": "bjc"}
    other_sql_name = _DATASET_PAIR.get(config.sql.name)
    cross_metrics = None
    cross_metadata_configs = None
    if other_sql_name is not None:
        other_results_dir = os.path.join(results_root, other_sql_name)
        cross_binary_files = load_results_dir(other_results_dir, date_after, date_before, no_notes, cross_eval_only=True)
        cross_results = {}
        cross_metadata_all = {}
        cross_metadata_configs = {}
        for binary_file, metadata in cross_binary_files:
            table = pq.read_table(os.path.join(other_results_dir, binary_file))
            if table.shape[0] == 0:
                continue
            file_config = OmegaConf.create(metadata.metadata[b"config"].decode("utf-8")) if b"config" in metadata.metadata else config
            cross_results[binary_file] = table
            cross_metadata_all[binary_file] = metadata
            cross_metadata_configs[binary_file] = file_config
        if cross_results:
            _orig_prev = baseline_prevalance.copy()
            baseline_prevalance.update({
                bf: np.array(t.column("labels").to_pylist()).flatten().mean()
                for bf, t in cross_results.items()
            })
            cross_metrics = aggregate_binary_outcomes(config, cross_results, cross_metadata_all, cross_metadata_configs, print_table=False)
            baseline_prevalance.clear()
            baseline_prevalance.update(_orig_prev)

    plot_horizon_metrics(config, metrics, metadata_all, metadata_configs, config_filter=None, name_prefix="all_horizon_metrics")
    plot_summary_panel(config, metrics, metadata_all, metadata_configs, cross_eval_group=False, name_prefix="summary_panel")
    plot_summary_panel(config, metrics, metadata_all, metadata_configs, cross_eval_group=True, name_prefix="summary_panel")
    if cross_metrics is not None:
        plot_generalization_gap(config, metrics, metadata_configs, cross_metrics, cross_metadata_configs)

    # Plot
    zero_shot_filter = lambda config: "zero_shot" in config and config.zero_shot
    no_zero_shot_filter = lambda config: "zero_shot" not in config or not config.zero_shot
    # plot_binary_outcomes(config, metrics, metadata_all, metadata_configs, zero_shot_filter, "zero_shot") # Zero-shot only
    # plot_binary_outcomes(config, metrics, metadata_all, metadata_configs, no_zero_shot_filter, "fine_tune") # No zero-shot
    # plot_binary_outcomes(config, metrics, metadata_all, metadata_configs, None) # Everything
    model_types = set([v.model.get("model_name_nice", v.model.get("pretrained_model_name", None)) for k, v in metadata_configs.items()])
    for model_type in model_types:
        if model_type is None:
            continue
        model_save_prefix = model_type.replace("/", "_")
        if model_save_prefix == "clmbr-t-5k-dcm":
            model_save_prefix = "clmbr-t-5k-csm"
        plot_binary_outcomes(config, metrics, metadata_all, metadata_configs, lambda config: config.model.get("model_name_nice", config.model.get("pretrained_model_name", None)) == model_type, name_prefix=model_save_prefix)



if __name__ == "__main__":
    main()
