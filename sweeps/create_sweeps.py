"""Create one W&B sweep per model from a multi-model sweep YAML.

The source YAML should have a `parameters.model.values` list.  This script
splits it into N independent sweeps — one per model — so each model gets its
own Bayesian surrogate rather than sharing one across architectures.

Usage:
    python sweeps/create_sweeps.py sweeps/lm_lora_convergence_sweep.yaml
    python sweeps/create_sweeps.py sweeps/lm_combined_sweep.yaml --project dcm-modeling
    python sweeps/create_sweeps.py sweeps/lm_lora_convergence_sweep.yaml --models notes/Llama-3.2-1B-notes-only-sts notes/Llama-3.1-8B-notes-only-sts
"""

import argparse
import copy
import sys

import wandb
import yaml


def create_per_model_sweeps(
    config_path: str,
    project: str | None = None,
    entity: str | None = None,
    models: list[str] | None = None,
) -> dict[str, str]:
    """Create one sweep per model.  Returns {model_name: sweep_id}."""
    with open(config_path) as f:
        base = yaml.safe_load(f)

    sweep_project = project or base.get("project")
    if not sweep_project:
        sys.exit("No project specified — pass --project or add 'project:' to the YAML.")

    model_param = base.get("parameters", {}).get("model", {})
    all_models = model_param.get("values") or (
        [model_param["value"]] if "value" in model_param else []
    )
    if not all_models:
        sys.exit("No models found under parameters.model in the YAML.")

    selected = models if models else all_models

    sweep_ids: dict[str, str] = {}
    for model in selected:
        cfg = copy.deepcopy(base)
        # Fix the model to a single value and remove the values list.
        cfg["parameters"]["model"] = {"value": model}
        # Use the model name as a human-readable sweep name.
        model_short = model.split("/")[-1]
        cfg["name"] = f"{model_short}"

        sweep_id = wandb.sweep(cfg, project=sweep_project, entity=entity)
        sweep_ids[model] = sweep_id
        print(f"{model}: {sweep_id}")

    return sweep_ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="Path to the sweep YAML (e.g. sweeps/lm_lora_convergence_sweep.yaml)")
    parser.add_argument("--project", help="W&B project (overrides 'project:' in the YAML)")
    parser.add_argument("--entity", help="W&B entity/team")
    parser.add_argument("--models", nargs="+", metavar="MODEL",
                        help="Subset of models to create sweeps for (default: all in YAML)")
    args = parser.parse_args()

    create_per_model_sweeps(
        config_path=args.config,
        project=args.project,
        entity=args.entity,
        models=args.models,
    )
