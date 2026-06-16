# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

# Imports all CSV files from the directory into our DB.
# Test if mariadb is installed
import sys
import time

import psycopg as db
import os
import rootutils
import hydra
import csv
import pandas as pd
from joblib import Parallel, delayed

from omegaconf import DictConfig, OmegaConf

import rootutils
from tqdm import tqdm

rootutils.setup_root(__file__, pythonpath=True)

from etl.dbutils import new_conn

@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig) -> None:

    # Iterate through each of the files in the main directory and tell MariaDB to import them
    original_path = config["sql"]["import_path"]
    print(f"Original path: {original_path}")

    # Get size of all eligible files
    total_size = sum([os.path.getsize(os.path.join(original_path, file)) for file in os.listdir(original_path) if file.startswith("v_")])
    global_pbar = tqdm(os.listdir(original_path), desc="Importing files", total=total_size)
    import_schema_prefix = config.sql.import_schema_prefix

    def import_file(file, pbar_idx):
        print(f"Importing {file}...")

        if not file.startswith("v_"):
            return
        # Get a cursor
        conn = new_conn(config)

        cur = conn.cursor()

        path = os.path.join(original_path, file)
        # Read the first 20 lines to determine the column types
        df = pd.read_csv(path, nrows=20, escapechar="\\", quoting=csv.QUOTE_MINIMAL)
        # Get the column names
        columns = df.columns
        indices = []
        types = {}

        # Iterate through the columns and determine the type
        ts_locs = []
        for idx, col in enumerate(columns):
            name_lower = col.lower()
            dtype = df[col].dtype
            if "loinc" in name_lower or "std_" in name_lower:
                types[col] = "STRING"
            elif "_id" in name_lower:
                indices.append(col)
                types[col] = "BIGINT"
            elif "_date" in name_lower:
                types[col] = "TIMESTAMP"
                ts_locs.append(idx)
            #elif "int" in str(dtype):
            #    types[col] = "BIGINT"
            elif "float" in str(dtype):
                types[col] = "FLOAT"
            elif name_lower[:2] == "is_":
                types[col] = "BOOLEAN"
            else:
                types[col] = "STRING"

        columns = ["row_num"] + list(columns)
        types["row_num"] = "BIGINT"

        # Check if table is already created
        cur.execute(f"SHOW TABLES IN {import_schema_prefix};")
        tables = [x["tableName"] for x in cur.fetchall()]
        last_row = None
        if f"{file}" in tables:
            # Determine last inserted row
            cur.execute(f"SELECT MAX(row_num) FROM {import_schema_prefix}.{file};")
            last_row = cur.fetchone()[0]
            print(f"Last row: {last_row}")
        else:
            # Create the table with index columns
            statement = f"CREATE TABLE {import_schema_prefix}.{file} ({', '.join([f'{col} {types[col]}' for col in columns])});"
            #print(statement)
            cur.execute(statement)

        # Turn off logging for the COPY operation
        # cur.execute(f"ALTER TABLE {file} SET UNLOGGED;")

        # Create indices
        # Skip!
        #for index in indices:
        #    cur.execute(f"CREATE INDEX {file}_{index} ON {file} ({index}) INCLUDE (row_num);")

        conn.commit()
        # Delete row_num from columns
        #columns = columns[1:]

        # Perform the COPY operation, with path as the source, include details about column mappings
        #statement = f"COPY {file} ({', '.join(columns)}) FROM '{path}' WITH (FORMAT CSV, NULL '\\\\N', HEADER TRUE);"
        #print(statement)
        #cur.execute(statement)
        try:
            # Asynchronously load the data line-by-line
            with open(path, "r") as f:
                csv_reader = csv.reader(f, delimiter=",", quotechar='"', escapechar="\\", quoting=csv.QUOTE_MINIMAL)
                csv.field_size_limit(sys.maxsize)
                # Skip the header
                next(csv_reader)
                data = enumerate(csv_reader)
                pbar = tqdm([], desc=f"Loading {file}", total=os.path.getsize(path), position=pbar_idx)
                print(f"Loading {file}")
                statement = f"INSERT INTO {import_schema_prefix}.{file} VALUES ({', '.join([':' + c for c in columns])});"
                queue = []
                bytes_queue = 0
                byte_max = 1024 #1 * 1024 * 1024
                ct1 = time.time()
                last_line_c = 0
                for line_count, line in data:
                    if last_row is not None and line_count <= last_row:
                        continue
                    # Split the line, with \, as escape character
                    bytes_read = sum(len(val) for val in line)
                    bytes_queue += bytes_read
                    values = [None if val == "\\N" else val for val in line]
                    # Iterate through the values and convert dates to ISO-8601
                    values = [line_count] + values
                    if len(values) != len(columns):
                        print(f"Too many values at {line_count} in {file}: {len(values)}")
                        continue
                    queue.append({k: v for k, v in zip(columns, values)})
                    if bytes_queue > byte_max:
                        try:
                            t1 = time.time()
                            cur.executemany(statement, queue)
                            conn.commit()
                            t2 = time.time()
                            rate = line_count - last_line_c
                            pbar.update(bytes_queue)
                            #pbar.set_postfix({"tran_speed": (t2 - t1) / rate , "read_speed": (t1 - ct1) / rate})
                            bytes_queue = 0
                            queue = []
                            ct1 = time.time()
                            last_line_c = line_count
                        except Exception as e:
                            print(f"Error: {e} on line {line_count} in {file}: {e}")
                            # conn.rollback()
                            last_line_c = line_count
                            queue = []
                cur.executemany(statement, queue)
                bytes_queue = 0
                conn.commit()
                pbar.update(bytes_queue)
                pbar.set_postfix({"Done": "True"})
                print(f"Done loading {file}!")
            # Add hashtable indexes
            for index in indices:
                # Check if not exists.
                index_name = f"{file}_{index}_index"
                cur.execute(f"CREATE INDEX IF NOT EXISTS {index_name} ON {file} USING hash ({index});")

            # Test if row_num already is the primary key
            # cur.execute(f"SELECT * FROM information_schema.table_constraints WHERE table_name = '{file}' AND constraint_type = 'PRIMARY KEY';")
            # if not cur.fetchone():
            #     cur.execute(f"ALTER TABLE {file} ADD CONSTRAINT {file}_pk PRIMARY KEY (row_num);")
            # conn.commit()

            # Add the file to the done list
            cur.execute(f"INSERT INTO done VALUES ('{file}');")
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"Error: {e} on file {file}:")
            # Print stack trace
            import traceback

            traceback.print_exc()
            conn.close()

    conn = new_conn(config)
    cur = conn.cursor()

    # Create a done table
    cur.execute(f"CREATE TABLE IF NOT EXISTS {import_schema_prefix}.done (file STRING);")
    conn.commit()
    # Get all files that have been imported
    cur.execute(f"SELECT file FROM {import_schema_prefix}.done;")
    done_files = cur.fetchall()
    done_files = [file[0] for file in done_files]
    conn.close()

    files = os.listdir(original_path)
    files = [file for file in files if file.startswith("v_") and file not in done_files]
    n_jobs = 1
    Parallel(n_jobs=n_jobs)(delayed(import_file)(file, idx) for idx, file in enumerate(files))

if __name__ == "__main__":
    main()