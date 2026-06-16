# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

# Imports all CSV files from the directory into our DB.
import os
import sys
import rootutils
import hydra
import numpy as np
import psycopg as db
from multiprocessing import Queue, Process, Manager
import meds
import femr
from datetime import datetime
from collections import defaultdict
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
import polars

from joblib import Parallel, delayed
from omegaconf import DictConfig, OmegaConf

import rootutils
from tqdm import tqdm

from etl.dbutils import new_conn

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

# Get three pieces of data.
# The control patient ID
# The cohort patient ID
# The primary care visit where they were matched.

@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig) -> None:
    conn = new_conn(config)
    cursor = conn.cursor()
    if config.sql.connector == "postgres":
        cursor.execute("SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL READ UNCOMMITTED;")

    columns = [config.sql.cohort_control_matching_list.cohort_id, config.sql.cohort_control_matching_list.control_id, config.sql.cohort_control_matching_list.matched_date]
    cursor.execute(f"SELECT {','.join(columns)} FROM {config.sql.cohort_control_matching_list.table};")
    results = cursor.fetchall()

    # # Serialize the results into a Parquet file.
    # results_table = polars.from_pandas(pd.DataFrame(results))
    # results_table = results_table.rename({k: v for k, v in zip(results_table.columns, columns)})
    # if results_table[config.sql.cohort_control_matching_list.matched_date].dtype != polars.datatypes.Datetime:
    #     results_table = results_table.with_columns(polars.col(config.sql.cohort_control_matching_list.matched_date).cast(polars.Datetime))
    # pq.write_table(results_table.to_arrow(), config.sql.cohort_control_matching_list_path)
    #
    # # Determine which patients only showed up in the single diagnosis table.
    # columns = [config.sql.single_diagnosis_patients.patient_id]
    # cursor.execute(config.sql.single_diagnosis_patients.statement)
    # results = cursor.fetchall()
    # results_table = polars.DataFrame(results).transpose()
    # results_table = results_table.rename({k: v for k, v in zip(results_table.columns, columns)})
    # pq.write_table(results_table.to_arrow(), config.sql.single_diagnosis_patients_path)

    slt = config.sql.simplified_label_table
    columns = [slt.patient_id, slt.label, slt.prediction_date]
    cursor.execute(f"SELECT {','.join(columns)} FROM {slt.table};")
    results = cursor.fetchall()
    results_table = polars.from_pandas(pd.DataFrame(results))
    results_table = results_table.rename({k: v for k, v in zip(results_table.columns, columns)})
    if results_table[slt.prediction_date].dtype != polars.datatypes.Datetime:
        results_table = results_table.with_columns(polars.col(slt.prediction_date).cast(polars.Datetime))
    pq.write_table(results_table.to_arrow(), config.sql.simplified_label_table_path)


if __name__ == "__main__":
    main()