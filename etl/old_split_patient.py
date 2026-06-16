# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

# Splits source files by patient ID into subdirectories for faster loading.
from pyspark.sql import SparkSession
import os
import sys
import rootutils
import hydra
from joblib import Parallel, delayed
import polars as pl


import hydra
from omegaconf import DictConfig, OmegaConf

import rootutils
from tqdm import tqdm

rootutils.setup_root(__file__, pythonpath=True)

@hydra.main(config_path=os.path.join(os.path.dirname(os.getcwd()), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig) -> None:
    # Load a Spark session
    #spark = SparkSession.builder.appName("SplitPatient").getOrCreate()

    # Print Spark session URL
    #print(f"Spark session URL: {spark.sparkContext.uiWebUrl}")

    original_dir = os.path.join(config["data"]["original"])
    split_dir = os.path.join(config["data"]["patient_split"])

    # Load the DFs
    dataframes = []
    destinations = []
    sizes = []
    for file in os.listdir(original_dir):
        if file.startswith("."):
            continue
        path = os.path.join(original_dir, file)
        #dataframes.append(spark.read.csv(path, header=True))
        dataframes.append(pl.scan_csv(path,
                                      truncate_ragged_lines=True,
                                      null_values=["NULL", r"\\N"],
                                      infer_schema_length=0, # Don't infer schema
                                      ignore_errors=True,
                                      ))
        destination = file #os.path.join(config["data"]["patient_split"], file)
        destinations.append(destination)
        sizes.append(os.path.getsize(path))

    # Sort by size, smallest first
    dataframes = [df for _, df in sorted(zip(sizes, dataframes))]
    #destinations = [dest for _, dest in sorted(zip(sizes, destinations))]

    patient_id_col = config["data"]["schema"]["patient_id"]

    # Get the patient IDs in the smallest file with the patient ID column
    for df in dataframes:
        if patient_id_col in df.columns:
            patient_ids = df.select(patient_id_col).unique().collect().to_dict()[patient_id_col].to_list()
            break

    # Split the DF by patient ID and save as Parquet
    def partition_by_patient(df, destination):
        # Test if the DF has a patient ID column
        if config["data"]["schema"]["patient_id"] not in df.columns:
            print(f"Skipping {destination} as it does not have a patient ID column.")
            return
        # Partition by patient ID
        print(f"Partitioning {destination} by patient ID.")
        #df.write.partitionBy(patient_id_col).task("overwrite").format("parquet").save(destination)
        # Save each patient ID as a separate file
        for patient_id in tqdm(patient_ids):
            try:
                patient_df = df.filter(pl.col(patient_id_col) == patient_id)
                os.makedirs(os.path.join(split_dir, str(patient_id)), exist_ok=True)
                patient_df.sink_csv(os.path.join(split_dir, str(patient_id), f"{destination}.csv"))
            except Exception as e:
                print(f"Error saving {destination} for patient {patient_id}: {e}")
                sys.exit(1)

    n_jobs = 1 if not (hasattr(sys, "gettrace") and sys.gettrace() is not None) else 1

    Parallel(n_jobs=n_jobs, verbose=2)(delayed(partition_by_patient)(df, df_name) for df, df_name in zip(dataframes, destinations))

if __name__ == "__main__":
    main()