# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

# Count records and unique patients per source table in Databricks.
import os

import hydra
import polars
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import DictConfig
from tqdm import tqdm

import rootutils

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

from etl.dbutils import new_conn


def count_table_records(cursor, table_name: str, patient_id_col: str) -> dict:
    """Count total records and unique patients for a table."""
    # Total record count
    cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
    total_records = cursor.fetchone()[0]

    # Unique patient count
    cursor.execute(f"SELECT COUNT(DISTINCT {patient_id_col}) FROM {table_name}")
    unique_patients = cursor.fetchone()[0]

    return {
        "table_name": table_name,
        "total_records": total_records,
        "unique_patients": unique_patients,
    }


@hydra.main(
    config_path=os.path.join(os.getcwd(), "conf"),
    config_name="config",
    version_base="1.1",
)
def main(config: DictConfig) -> None:
    conn = new_conn(config)
    cursor = conn.cursor()

    patient_id_col = config.sql.export.patient_id
    tables = config.sql.export.tables

    results = []
    for table in tqdm(tables, desc="Counting records"):
        table_name = table.name
        table_type = table.type
        try:
            counts = count_table_records(cursor, table_name, patient_id_col)
            counts["table_type"] = table_type
            results.append(counts)
            print(f"{table_name}: {counts['total_records']:,} records, {counts['unique_patients']:,} patients")
        except Exception as e:
            print(f"Error querying {table_name}: {e}")
            results.append({
                "table_name": table_name,
                "table_type": table_type,
                "total_records": None,
                "unique_patients": None,
            })

    # Create output directory if needed
    output_dir = config.paths.results_new
    # Write results to parquet
    output_path = os.path.join(output_dir, f"{config.sql.name}_record_counts.parquet")
    df = polars.DataFrame(results)
    table = df.to_arrow()
    pq.write_table(table, output_path)
    print(f"Results saved to {output_path}")

    cursor.close()
    conn.close()


if __name__ == "__main__":
    main()
