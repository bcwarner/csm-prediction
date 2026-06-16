# Predicting Cervical Spondylotic Myelopathy with EHRs

[![ACL 2025 Findings](https://img.shields.io/badge/npj_Digit._Med.-s41746--026--02337--7-ed1c24.svg)](https://www.nature.com/articles/s41746-026-02337-7)
[![PyPI - License](https://img.shields.io/pypi/l/sts-select)](https://pypi.org/project/sts-select/)

This repository contains code for our paper [*Clinically-guided models or foundation models? predicting cervical spondylotic myelopathy from electronic health records*](https://www.nature.com/articles/s41746-026-02337-7).

Package management is managed with `uv sync`. Certain packages involve dependency conflicts, please see `pyproject.toml` for details about how to install them.

To train models with your own MEDS dataset:

`uv run train.py model=baselines/clmbr horizon=6-mo sql=[dataset_config]`

The training code is compatible with the [MEDS standard](https://github.com/Medical-Event-Data-Standard/meds) and is compatible with any classification task (in this case CSM prediction). `etl/export_all.py` with a matching config can be used to convert your own Databricks or Postgres dataset to MEDS.


Portions of this codebase were generated with GitHub Copilot/Claude Code, and have been manually verified by [@bcwarner](https://github.com/bcwarner/).

## Citation

If you found this work to be helpful, please cite our paper:

```
 @article{yakdan2026clinically, 
 title={Clinically-guided models or foundation models? predicting cervical spondylotic myelopathy from electronic health records}, 
 volume={9}, 
 doi={10.1038/s41746-026-02337-7}, 
 journal={npj Digital Medicine}, 
 author={Yakdan, Salim and Warner, Ben and Ghogawala, Zoher and Ray, Wilson Z. and Bydon, Mohamad and Steinmetz, Michael P. and Griffey, Richard T. and Foraker, Randi and Wilcox, Adam and Lu, Chenyang and Greenberg, Jacob K.}, 
 year={2026}
 }

```
