import datetime
import os
from collections import defaultdict

import pyarrow.parquet as pq
import pandas as pd
import rootutils
from tqdm import tqdm

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

import hydra
from omegaconf import DictConfig, OmegaConf

from structured.plot.plot import is_cross_eval, model_name, get_horizon


def get_horizon_days(config):
    if "upper" in config.horizon:
        return config.horizon.upper.days
    return config.horizon.days


def load_binary_files(results_dir, date_after, date_before, no_notes, eval_dataset):
    if not os.path.isdir(results_dir):
        return []
    binary_files = []
    for cand in os.listdir(results_dir):
        if not cand.endswith(".parquet"):
            continue
        if cand.endswith("_attributions.parquet") or cand.endswith("_feature_score.parquet"):
            continue
        if ("Llama" in cand or "gpt" in cand or "meditron" in cand or "maxsample" in cand or "annotated" in cand) and no_notes:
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
            binary_files.append((cand_path, metadata, eval_dataset))
    return binary_files


@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig):
    no_notes = config.get("no_notes", False)
    date_after = datetime.datetime.strptime(config.get("date_after"), "%Y-%m-%d")
    date_before = datetime.datetime.strptime(config.get("date_before"), "%Y-%m-%d")

    results_root = os.path.dirname(config.paths.results)
    all_datasets = sorted([d for d in os.listdir(results_root) if os.path.isdir(os.path.join(results_root, d))])

    binary_files = []
    for ds in all_datasets:
        binary_files.extend(load_binary_files(os.path.join(results_root, ds), date_after, date_before, no_notes, ds))

    records = []
    patient_sets = {}  # (model, eval_dataset, cross_eval) -> set of patient IDs
    cross_eval_id_sets = defaultdict(lambda: defaultdict(set))  # eval_dataset -> model -> set of IDs

    for cand_path, metadata, eval_dataset in tqdm(binary_files, desc="Processing results"):
        if b"config" in metadata.metadata:
            model_config = OmegaConf.create(metadata.metadata[b"config"].decode("utf-8"))
        else:
            model_config = config

        try:
            mname = model_name(model_config)
        except Exception:
            mname = os.path.basename(cand_path)
        ice = is_cross_eval(model_config)
        try:
            horizon_label = get_horizon(model_config)
            horizon_days = get_horizon_days(model_config)
        except Exception:
            horizon_label = "unknown"
            horizon_days = -1

        if "knn-embed" not in cand_path:
            continue

        table = pq.read_table(cand_path, columns=["id", "labels"])
        ids_raw = table["id"].to_pylist()
        ids = [x for item in ids_raw for x in (item if isinstance(item, list) else [item])]
        labels = table["labels"].to_pylist()
        labels = [x for item in labels for x in (item if isinstance(item, list) else [item])]
        prevalence = sum(l == 1 for l in labels) / len(labels) if labels else float("nan")

        key = (mname, eval_dataset, ice)
        if key not in patient_sets:
            patient_sets[key] = set()
        patient_sets[key].update(ids)

        if ice:
            cross_eval_id_sets[eval_dataset][mname].update(ids)

        records.append({
            "Model": mname,
            "Dataset": eval_dataset,
            "Cross-Eval": ice,
            "Horizon": horizon_label,
            "Horizon_Days": horizon_days,
            "N": metadata.num_rows,
            "Prevalence": prevalence,
        })

    if not records:
        print("No binary result files found.")
        return

    df = pd.DataFrame(records)
    df["Unique_Pts"] = df.apply(
        lambda row: len(patient_sets[(row["Model"], row["Dataset"], row["Cross-Eval"])]), axis=1
    )

    group_stats = df.groupby(["Model", "Dataset", "Cross-Eval", "Horizon", "Horizon_Days"]).agg(
        Prevalence=("Prevalence", "mean"),
        Unique_Pts=("Unique_Pts", "first"),
    ).reset_index()
    group_stats["Summary"] = group_stats.apply(
        lambda r: f"{int(r['Unique_Pts']):,} ({r['Prevalence']:.2%})" if pd.notna(r["Unique_Pts"]) else "",
        axis=1,
    )

    with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 300):
        for (horizon_label, horizon_days), grp in group_stats.groupby(["Horizon", "Horizon_Days"], sort=True):
            days_str = f"{horizon_days}d" if horizon_days >= 0 else "unknown days"
            print(f"\n=== Time Horizon: {horizon_label} ({days_str}) ===")
            pivot = grp.pivot(
                index="Model",
                columns=["Dataset", "Cross-Eval"],
                values="Summary",
            )
            pivot.columns = [f"{ds} / {'Cross-Eval' if ce else 'Internal'}" for ds, ce in pivot.columns]
            pivot = pivot.reset_index().fillna("")
            print(pivot.to_string(index=False))

    # Within-dataset cross-eval intersections (across models), grouped by horizon
    print("\n--- Cross-Eval Patient ID Set Intersections (within eval dataset, across models) ---")
    horizon_per_file = {
        (row["Model"], row["Dataset"], row["Cross-Eval"]): (row["Horizon"], row["Horizon_Days"])
        for _, row in df.drop_duplicates(subset=["Model", "Dataset", "Cross-Eval"]).iterrows()
    }
    horizons_seen = sorted({v for v in horizon_per_file.values()}, key=lambda x: x[1])
    for horizon_label, horizon_days in horizons_seen:
        days_str = f"{horizon_days}d" if horizon_days >= 0 else "unknown days"
        print(f"\n=== Time Horizon: {horizon_label} ({days_str}) ===")
        for eval_ds, model_id_sets in sorted(cross_eval_id_sets.items()):
            models_in_horizon = [
                m for m in sorted(model_id_sets.keys())
                if horizon_per_file.get((m, eval_ds, True)) == (horizon_label, horizon_days)
            ]
            if not models_in_horizon:
                continue
            print(f"\n  Eval dataset: {eval_ds}")
            for m in models_in_horizon:
                print(f"    {m}: {len(model_id_sets[m]):,} unique patients")
            if len(models_in_horizon) >= 2:
                intersection = set.intersection(*[model_id_sets[m] for m in models_in_horizon])
                union = set.union(*[model_id_sets[m] for m in models_in_horizon])
                print(f"    Intersection (all {len(models_in_horizon)} models): {len(intersection):,}")
                print(f"    Union (all {len(models_in_horizon)} models): {len(union):,}")
                print(f"    Jaccard similarity: {len(intersection) / len(union):.4f}")

    # Cross-dataset overlap: do bjc and merative cross_eval results share patient IDs?
    print("\n--- Cross-Dataset Patient ID Overlap (cross_eval results only) ---")
    dataset_ids = {
        ds: set.union(*model_id_sets.values()) if model_id_sets else set()
        for ds, model_id_sets in cross_eval_id_sets.items()
    }
    ds_names = sorted(dataset_ids.keys())
    for i, ds_a in enumerate(ds_names):
        for ds_b in ds_names[i + 1:]:
            ids_a, ids_b = dataset_ids[ds_a], dataset_ids[ds_b]
            overlap = ids_a & ids_b
            print(f"\n  {ds_a} ({len(ids_a):,} unique) vs {ds_b} ({len(ids_b):,} unique)")
            print(f"  Overlap: {len(overlap):,}")
            if ids_a:
                print(f"  Overlap / {ds_a}: {len(overlap) / len(ids_a):.4f}")
            if ids_b:
                print(f"  Overlap / {ds_b}: {len(overlap) / len(ids_b):.4f}")


if __name__ == "__main__":
    main()
