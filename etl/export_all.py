# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

# Imports all CSV files from the directory into our DB.
import os
import re
import sys
from typing import Any

import hydra
import numpy as np
import psycopg as postgres
import urllib3

import json
import meds
from datetime import datetime
from datetime import date
from collections import defaultdict
import pyarrow as pa
import pyarrow.parquet as pq
import polars

from joblib import Parallel, delayed
from omegaconf import DictConfig

import rootutils
from tqdm import tqdm
import pickle
import shutil

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

from dbutils import new_conn

# MEDS 0.4.0 flat data schema (one row per measurement)
data_schema = meds.DataSchema.schema()
label_schema = meds.LabelSchema.schema()

class DatasetToMEDS:
    def __init__(self, config: DictConfig, conn: postgres.Connection):
        self.config = config
        if conn is None:
            # Connect to the database
            conn = new_conn(config)
        self.conn = conn
        self.static_tables = {table.name: table for table in self.config.sql.export.tables if table.type == "static"}
        self.events_tables = {table.name: table for table in self.config.sql.export.tables if table.type == "events"}
        self.notes_tables = {table.name: table for table in self.config.sql.export.tables if table.type == "notes"}

        # Load the ontology
        with open(config.paths.omop_ontology, "rb") as f:
            self.ontology = pickle.load(f)

        # Load Athena concepts

        self.concepts_dict = defaultdict(tuple)
        if os.path.exists(config.paths.concepts_dict):
            self.concepts_dict = dict(pickle.load(open(config.paths.concepts_dict, "rb")))
        else:
            concepts_table = polars.read_csv(os.path.join(config.paths.omop_concepts, "CONCEPT.csv"), separator="\t",
                                             ignore_errors=True)
            for concept in concepts_table.iter_rows(named=True):
                self.concepts_dict[concept["concept_id"]] = (concept["vocabulary_id"], concept["concept_code"])

            # Save
            pickle.dump(self.concepts_dict, open(config.paths.concepts_dict, "wb"))

    def load_tables(self, patient_ids, cursor: postgres.cursor = None):
        static_tables = {}
        events_tables = {}
        notes_tables = {}
        patient_ids_str = "(" + ",".join([str(x) for x in patient_ids]) + ")"
        labels = None
        for table in self.static_tables.values():
            table_name = table.name
            table_codes = table.code
            col_names = [self.config.sql.export.patient_id] + table_codes
            if "custom_query" in table:
                query = table.custom_query.format(patient_ids_str=patient_ids_str)
            else:
                query = f"SELECT %s FROM %s WHERE %s IN %s" % (','.join(col_names), table_name, self.config.sql.export.patient_id, patient_ids_str)
            cursor.execute(query)
            data = cursor.fetchall()
            static_tables[table_name] = polars.DataFrame(data, schema=col_names, orient="row").partition_by([self.config.sql.export.patient_id], as_dict=True)

        for table in self.events_tables.values():
            # Serialize all temporal features, bin by time.
            code_column = table.code
            time = table.time
            col_names = [self.config.sql.export.patient_id, code_column, time]
            if "vocab" in table:
                col_names.append(table.vocab)
            if "value" in table:
                col_names += [table.value]
            if "unit" in table:
                col_names += [table.unit]
            if "metadata" in table:
                col_names += list(table.metadata.values())
            columns = ", ".join(col_names)

            if "custom_query" in table:
                patient_query_fmt_string = table.custom_query.format(patient_ids_str=patient_ids_str)
            else:
                patient_query_fmt_string = "SELECT %s FROM %s WHERE %s IN %s" % (columns, table.name, self.config.sql.export.patient_id, patient_ids_str)
            cursor.execute(patient_query_fmt_string)
            data = cursor.fetchall()
            events_tables[table.name] = polars.DataFrame(data, schema=col_names, orient="row").partition_by([self.config.sql.export.patient_id], as_dict=True)

        for table in self.notes_tables.values():
            text_column = table.text
            note_id_column = table.note_id
            line_id_column = table.line_id
            time_column = table.time
            metadata = [x for x in table.metadata.values()]
            columns = [text_column, time_column, self.config.sql.export.patient_id] + metadata
            other_columns = ", ".join([f"last({x})" for x in metadata])
            if "custom_query" in table:
                patient_query_fmt_string = table.custom_query.format(patient_ids_str=patient_ids_str)
            else:
                patient_query_fmt_string = f"select array_join(collect_list({text_column}), ' '), last({time_column}), {self.config.sql.export.patient_id}, {other_columns} from {table.name} where {self.config.sql.export.patient_id} in {patient_ids_str}  group by {note_id_column}, {self.config.sql.export.patient_id}"
            cursor.execute(patient_query_fmt_string)
            data = cursor.fetchall()
            # Funnel notes into events
            notes_tables[table.name] = polars.DataFrame(data, schema=columns, orient="row").partition_by([self.config.sql.export.patient_id], as_dict=True)

        if self.config["sql"]["export"].get("label_table", {}).get("mode") == "present":
            # Check if patient exists in the label table
            col_names = [self.config.sql.export.patient_id, self.config.sql.export.label_table.time]
            cursor.execute(f"SELECT %s FROM %s WHERE %s IN %s;"
                           % (",".join(col_names),
                              self.config.sql.export.label_table.name,
                              self.config.sql.export.patient_id,
                              patient_ids_str))
            data = cursor.fetchall()
            labels = polars.DataFrame(data, schema=col_names, orient="row").partition_by([self.config.sql.export.patient_id], as_dict=True)


        return static_tables, events_tables, notes_tables, labels

    def convert_patient(self, subject_id, static_tables, events_tables, notes_tables, labels):
        # MEDS 0.4.0: flat rows instead of nested Patient/Event/Measurement
        rows = []  # List of flat measurement dicts
        label = None


        def fixed_mapper(table_config):
            code_version_column = self.events_tables[table_name].code_version
            code_type, code_version = code_version_column.split("/")
            def _mapper(subject_id, code, date, *args):
                # MEDS 0.4.0: return flat dict instead of meds.Measurement
                return {"code": f"{code_version}/{code}"}

            return _mapper

        def convert_mapper(table_config):
            # Get conversion from source to target vocab
            origin_vocab = table_config.origin_vocab
            code_match_order = set(self.config.sql.export.code_match_order)
            target_code = table_config.code_version.split("/")[-1]
            def _mapper(subject_id, code, date, *args):
                # Find the parent
                parents = self.ontology.get_parents(f"{origin_vocab}/{code}")
                if len(parents) == 0:
                    return None
                new_codes = [x for x in self.ontology.get_children(next(iter(parents))) if x.split("/")[0] in code_match_order]
                if len(new_codes) == 0:
                    return None
                # MEDS 0.4.0: return flat dict instead of meds.Measurement
                return {"code": target_code + "/" + new_codes[0]}

            return _mapper

        def mixed_mapper(table_config):
            code_version_column = self.events_tables[table_name].code_version
            code_match_order = set(self.config.sql.export.code_match_order)
            def _mapper(subject_id, code, date, vocab, *args):
                # Is the code in the target vocab already?
                if vocab in code_match_order:
                    # MEDS 0.4.0: return flat dict instead of meds.Measurement
                    return {"code": f"{vocab}/{code}"}

                # Find the parent
                parents = self.ontology.get_parents(f"{vocab}/{code}")
                if len(parents) == 0:
                    return None
                # Find the first parent with a valid code
                for parent in parents:
                    if parent.split("/")[0] in code_match_order:
                        return {"code": parent}

                # Find the first valid child.
                new_codes = [x for x in self.ontology.get_children(next(iter(parents))) if x.split("/")[0] in code_match_order]
                if len(new_codes) == 0:
                    return None
                # MEDS 0.4.0: return flat dict instead of meds.Measurement
                return {"code": new_codes[0]}

            return _mapper

        def athena_mapper(table_config):
            mm = mixed_mapper(table_config)
            def _mapper(subject_id, code, date, vocab, *args):
                if code not in self.concepts_dict:
                    return None
                vocab, code = self.concepts_dict[int(code)]
                res = mm(subject_id, code, date, vocab)
                return res
            return _mapper


        def mimic_icd_mapper(table_config):
            # icd_version column contains 9 or 10 (int); map to standard vocab via ontology
            code_match_order = set(self.config.sql.export.code_match_order)
            def _mapper(subject_id, code, date, icd_version, *args):
                if code is None:
                    return None
                code = str(code).strip()
                vocab = "ICD9CM" if icd_version == 9 else "ICD10CM"
                full_code = f"{vocab}/{code}"
                parents = self.ontology.get_parents(full_code)
                if len(parents) == 0:
                    return None
                for parent in parents:
                    if parent.split("/")[0] in code_match_order:
                        return {"code": parent}
                new_codes = [x for x in self.ontology.get_children(next(iter(parents))) if x.split("/")[0] in code_match_order]
                if len(new_codes) == 0:
                    return None
                return {"code": new_codes[0]}
            return _mapper

        def value_one_column(value_column):
            value_regex = re.compile(r"(\d+\.?\d+)\s*([a-zA-Z]*)")
            def _mapper(measurement, unused, column_value):
                # Split the value and unit
                if column_value is None:
                    return measurement
                match = value_regex.match(str(column_value))
                if match is not None:
                    value = match.group(1)
                    # unit = match.group(2) # Not supported
                    measurement["numeric_value"] = np.float32(value)
                return measurement
            return _mapper

        def value_two_column(value_column, unit_column):
            def _mapper(measurement, column_value, column_unit):
                if column_value is not None:
                    measurement["numeric_value"] = np.float32(column_value)
                return measurement
            return _mapper

        birth_time = None
        for table_name, tables in static_tables.items():
            table_codes = self.static_tables[table_name].code
            # Get the DF for the patient, merge to last row
            table = static_tables[table_name][(subject_id,)]
            data = [pa.NA for _ in range(len(table_codes))]
            for row in table.select(polars.col(table_codes)).iter_rows():
                for idx, col in enumerate(row):
                    if col is not None:
                        data[idx] = col

            birth_year_idx = table_codes.index(self.static_tables[table_name].birth_time)

            # Determine birth_time first (needed for static measurement timestamps)
            if isinstance(data[birth_year_idx], int):
                birth_time = datetime(data[birth_year_idx], 1, 1)
            elif isinstance(data[birth_year_idx], str) and data[birth_year_idx].isnumeric():
                birth_time = datetime(int(data[birth_year_idx]), 1, 1)
            else:
                birth_time = data[birth_year_idx]

            # Convert each column using mapping - MEDS 0.4.0: flat rows
            for column, value in zip(table_codes, data):
                if column in self.config.sql.code_maps:
                    if value not in self.config.sql.code_maps[column].map:
                        code_val = str(None)
                    else:
                        code_val = str(self.config.sql.code_maps[column].map[value])
                    rows.append({
                        "subject_id": subject_id,
                        "time": birth_time,  # Static measurements at birth time
                        "code": self.config.sql.code_maps[column].name + "/" + code_val,
                        "numeric_value": None,
                        "text_value": None,
                    })

            # Add the birth event - MEDS 0.4.0: flat row with meds.birth_code
            rows.append({
                "subject_id": subject_id,
                "time": birth_time,
                "code": meds.birth_code,
                "numeric_value": None,
                "text_value": None,
            })

        # Serialize all temporal features.
        for table_name, tables in events_tables.items():
            # Serialize all temporal features, bin by time.
            code_column = self.events_tables[table_name].code
            code_version_column = self.events_tables[table_name].code_version
            time = self.events_tables[table_name].time
            code_type, code_version = code_version_column.split("/")

            mapper = None

            if code_type == "fixed":
                mapper = fixed_mapper(self.events_tables[table_name])
            elif code_type == "mixed":
                mapper = mixed_mapper(self.events_tables[table_name])
            elif code_type == "convert":
                mapper = convert_mapper(self.events_tables[table_name])
            elif code_type == "athena":
                mapper = athena_mapper(self.events_tables[table_name])
            elif code_type == "mimic_icd":
                mapper = mimic_icd_mapper(self.events_tables[table_name])
            elif code_type == "notes":
                continue
            else:
                raise ValueError(f"Unknown code type {code_type} for table {table_name}")

            value_mapper = None
            if "value" in self.events_tables[table_name]:
                if "unit" not in self.events_tables[table_name]: # Value and unit in same column
                    value_mapper = value_one_column(self.events_tables[table_name].value)
                else:
                    value_mapper = value_two_column(self.events_tables[table_name].value, self.events_tables[table_name].unit)

            if (subject_id,) not in tables.keys():
                continue

            # Determine metadata column positions if present
            table_config = self.events_tables[table_name]
            has_metadata = "metadata" in table_config
            if has_metadata:
                metadata_keys = list(table_config.metadata.keys())
                metadata_start = 3  # after patient_id, code, time
                if "vocab" in table_config:
                    metadata_start += 1
                if "value" in table_config:
                    metadata_start += 1
                if "unit" in table_config:
                    metadata_start += 1

            for row_tup in tables[(subject_id,)].iter_rows():
                row_date = row_tup[2] # Double check this

                if isinstance(row_date, str):
                    row_date = datetime.strptime(row_date, self.config.sql.export.strptime_format)

                if row_date is not None:
                    row_date = row_date.replace(hour=0, minute=0, second=0, microsecond=0)
                else:
                    row_date = datetime.min

                code_val = row_tup[1]
                measurement = mapper(*row_tup)
                # Extract numeric value if present
                if value_mapper and measurement is not None:
                    measurement = value_mapper(measurement, *row_tup[-2:])

                if measurement is not None:
                    # MEDS 0.4.0: build flat row
                    rows.append({
                        "subject_id": subject_id,
                        "time": row_date,
                        "code": measurement["code"],
                        "numeric_value": measurement.get("numeric_value"),
                        "text_value": None,
                    })
                elif has_metadata and (code_val is None or code_val == 0 or code_val == "No matching concept"):
                    # Code is null/0 — serialize non-null metadata as text_value
                    meta_dict = {}
                    for i, key in enumerate(metadata_keys):
                        val = row_tup[metadata_start + i]
                        if val is not None:
                            meta_dict[key] = val
                    if meta_dict:
                        rows.append({
                            "subject_id": subject_id,
                            "time": row_date,
                            "code": f"None/0",
                            "numeric_value": None,
                            "text_value": str(meta_dict),
                        })

        for table_name, tables in notes_tables.items():
            if (subject_id,) not in tables.keys():
                continue
            for row_tup in tables[(subject_id,)].iter_rows(named=True):
                row_date = row_tup[self.notes_tables[table_name].time]
                if isinstance(row_date, str):
                    row_date = datetime.strptime(row_date, self.config.sql.export.strptime_format)
                if row_date is not None:
                    row_date = row_date.replace(hour=0, minute=0, second=0, microsecond=0)
                else:
                    row_date = datetime.min

                meta = {k: row_tup[v] for k, v in self.notes_tables[table_name].metadata.items()}
                text = json.dumps(meta) + "\n" + str(row_tup[self.notes_tables[table_name].text])
                # Note: metadata is no longer supported in MEDS 0.4.0 flat schema
                # Could encode metadata in text_value if needed
                rows.append({
                    "subject_id": subject_id,
                    "time": row_date,
                    "code": "Note/Note",
                    "numeric_value": None,
                    "text_value": text,
                })

        task_labels = self.generate_labels(labels, subject_id)

        # MEDS 0.4.0: sort rows by time and return flat list
        rows.sort(key=lambda x: x["time"] if x["time"] is not None else datetime.min)
        return rows, task_labels

class MerativeToMEDS(DatasetToMEDS):
    def __init__(self, config: DictConfig, conn: postgres.Connection):
        super().__init__(config, conn)
        slt = config.sql.simplified_label_table
        cur = self.conn.cursor()
        cur.execute(
            f"SELECT {slt.patient_id}, CAST({slt.label} AS INT), {slt.prediction_date} FROM {slt.table};"
        )
        data = cur.fetchall()

        self.patient_labels = {}
        self.patient_dates = {}
        for row in data:
            pid, label, pred_date = row
            self.patient_labels[pid] = label
            self.patient_dates[pid] = pred_date

        self.valid_patients = set(self.patient_labels.keys())

    def generate_labels(self, labels, subject_id) -> dict[str, list]:
        prediction_time = None
        boolean_value = None

        if subject_id in self.valid_patients:
            boolean_value = bool(self.patient_labels[subject_id])
            prediction_time = self.patient_dates[subject_id]
            if prediction_time is not None:
                if isinstance(prediction_time, date):
                    prediction_time = datetime.combine(prediction_time, datetime.min.time())
                prediction_time = prediction_time.replace(hour=0, minute=0, second=0, microsecond=0)

        return {"dcm": [{"subject_id": subject_id, "prediction_time": prediction_time, "boolean_value": boolean_value}]}

    def convert_patient_subset(self, subject_ids, cursor: postgres.Cursor = None, tqdm_pos=None, shard_idx=None):
        if cursor is None:
            cur = self.conn.cursor()
        else:
            cur = cursor

        pbar = subject_ids
        static_tables, events_tables, notes_tables, labels = self.load_tables(subject_ids, cur)

        # MEDS 0.4.0: collect flat rows and labels separately
        all_rows = []
        all_task_labels = defaultdict(list)
        for subject_id in pbar:
            rows, task_labels = self.convert_patient(subject_id, static_tables, events_tables, notes_tables, labels)
            all_rows.extend(rows)
            for task, task_label_rows in task_labels.items():
                all_task_labels[task].extend(task_label_rows)
        return all_rows, dict(all_task_labels)

class MIMICToMEDS(DatasetToMEDS):
    """MIMIC-IV converter: derives labels from admissions rather than a pre-built label table."""

    def __init__(self, config: DictConfig, conn: postgres.Connection):
        super().__init__(config, conn)
        self._admissions_by_patient = {}

    def load_tables(self, patient_ids, cursor: postgres.cursor = None):
        static_tables, events_tables, notes_tables, _ = super().load_tables(patient_ids, cursor)

        patient_ids_str = "(" + ",".join([str(x) for x in patient_ids]) + ")"
        cursor.execute(
            f"SELECT subject_id, hadm_id, admittime, dischtime, hospital_expire_flag, discharge_location "
            f"FROM mimiciv_hosp.admissions "
            f"WHERE subject_id IN {patient_ids_str} "
            f"ORDER BY subject_id, admittime"
        )
        adm_data = cursor.fetchall()
        if adm_data:
            adm_df = polars.DataFrame(
                adm_data,
                schema=["subject_id", "hadm_id", "admittime", "dischtime", "hospital_expire_flag", "discharge_location"],
                orient="row",
            )
            self._admissions_by_patient = adm_df.partition_by(["subject_id"], as_dict=True)
        else:
            self._admissions_by_patient = {}

        cursor.execute(
            f"SELECT subject_id, dod FROM mimiciv_hosp.patients WHERE subject_id IN {patient_ids_str}"
        )
        self._dod_by_patient = {row[0]: row[1] for row in cursor.fetchall()}

        return static_tables, events_tables, notes_tables, None

    _HOME_LOCATIONS = {"HOME", "HOME HEALTH CARE"}

    def generate_labels(self, labels, subject_id) -> dict[str, list]:
        mortality_rows = []
        readmission_rows = []
        los_rows = []
        nonhome_rows = []
        mortality_30d_rows = []

        _none_label = [{"subject_id": subject_id, "prediction_time": None, "boolean_value": None}]

        if (subject_id,) not in self._admissions_by_patient:
            return {task: _none_label for task in ("mortality", "readmission_30d", "los_7d", "discharge_nonhome", "mortality_30d")}

        dod = self._dod_by_patient.get(subject_id)
        if isinstance(dod, str):
            dod = datetime.strptime(dod, self.config.sql.export.strptime_format).date()

        adms = self._admissions_by_patient[(subject_id,)].sort("admittime").to_dicts()
        for i, adm in enumerate(adms):
            admittime = adm["admittime"]
            dischtime = adm["dischtime"]

            if admittime is None:
                continue
            if isinstance(admittime, str):
                admittime = datetime.strptime(admittime, self.config.sql.export.strptime_format)

            died = bool(adm["hospital_expire_flag"])

            mortality_rows.append({
                "subject_id": subject_id,
                "prediction_time": admittime,
                "boolean_value": died,
            })

            if dischtime is None:
                continue
            if isinstance(dischtime, str):
                dischtime = datetime.strptime(dischtime, self.config.sql.export.strptime_format)

            los_rows.append({
                "subject_id": subject_id,
                "prediction_time": admittime,
                "boolean_value": (dischtime - admittime).days > 7,
            })

            # Remaining tasks skip admissions where the patient died in-hospital
            if died:
                continue

            nonhome_rows.append({
                "subject_id": subject_id,
                "prediction_time": admittime,
                "boolean_value": adm["discharge_location"] not in self._HOME_LOCATIONS,
            })

            has_readmission = False
            if i + 1 < len(adms):
                next_admittime = adms[i + 1]["admittime"]
                if next_admittime is not None:
                    if isinstance(next_admittime, str):
                        next_admittime = datetime.strptime(next_admittime, self.config.sql.export.strptime_format)
                    has_readmission = 0 <= (next_admittime - dischtime).days <= 30

            readmission_rows.append({
                "subject_id": subject_id,
                "prediction_time": dischtime,
                "boolean_value": has_readmission,
            })

            died_30d = dod is not None and 0 <= (dod - dischtime.date()).days <= 30
            mortality_30d_rows.append({
                "subject_id": subject_id,
                "prediction_time": dischtime,
                "boolean_value": died_30d,
            })

        return {
            "mortality": [mortality_rows[-1]] if mortality_rows else _none_label,
            "readmission_30d": [readmission_rows[-1]] if readmission_rows else _none_label,
            "los_7d": [los_rows[-1]] if los_rows else _none_label,
            "discharge_nonhome": [nonhome_rows[-1]] if nonhome_rows else _none_label,
            "mortality_30d": [mortality_30d_rows[-1]] if mortality_30d_rows else _none_label,
        }

    def convert_patient_subset(self, subject_ids, cursor: postgres.Cursor = None, tqdm_pos=None, shard_idx=None):
        if cursor is None:
            cur = self.conn.cursor()
        else:
            cur = cursor

        static_tables, events_tables, notes_tables, _ = self.load_tables(subject_ids, cur)

        all_rows = []
        all_task_labels = defaultdict(list)
        for subject_id in subject_ids:
            rows, task_labels = self.convert_patient(subject_id, static_tables, events_tables, notes_tables, None)
            all_rows.extend(rows)
            for task, task_label_rows in task_labels.items():
                all_task_labels[task].extend(task_label_rows)
        return all_rows, dict(all_task_labels)


# Psycopg2 connections can only be used by the thread that created them.
# To split up the data, we will take patient IDs in sizes of shards, and then assemble them.
class PatientSplitter:
    def __init__(self, config: DictConfig, conn: postgres.Connection):
        self.config = config
        self.conn = conn
        self._shard_split_map = None  # Set when loading from a patient order file
        self._shard_map = None        # {shard_idx → (split, [subject_ids])} for labels_only

        if config.get("labels_only", False) or config.get("shards_only", False):
            self._load_from_existing_data()
        else:
            # patient_order_path = config.paths.patient_order_path
            # if patient_order_path and os.path.exists(patient_order_path):
            #     self._load_from_patient_order(patient_order_path)
            # else:
            #     raise ValueError
            self._load_from_db()

    def _load_from_patient_order(self, path: str):
        """Load patient IDs and shard/split assignments from a patient order file."""
        order_df = polars.read_parquet(path)
        print(f"Loading patient order from {path} ({len(order_df)} entries)")

        split_to_dir = {"train": "train", "validation": "validation", "test": "test"}

        # Group by shard_file within each split, keeping the original order.
        # Each unique (split, shard_file) becomes one shard with a sequential index.
        shard_groups = (
            order_df
            .sort("order_in_shard")
            .group_by(["split", "shard_file"], maintain_order=True)
            .agg(polars.col("patient_id"))
        )

        self.patient_ids = []
        seen = set()
        self._shard_split_map = {}
        shard_idx = 0
        for row in shard_groups.iter_rows(named=True):
            split = row["split"]
            ids = row["patient_id"]
            for id in ids:
                if id in seen:
                    pass
            seen.update(set(ids))
            self.patient_ids.extend(ids)
            self._shard_split_map[shard_idx] = split_to_dir[split]
            shard_idx += 1

        print(f"Loaded {len(self.patient_ids)} patients across {shard_idx} shards")

    def _load_from_existing_data(self) -> None:
        """Reconstruct shard→(split, patients) mapping from already-moved data shards."""
        meds_path = self.config.paths.meds_path
        self._shard_map = {}  # shard_idx → (split_name, [subject_id, ...])

        for split in ["train", "validation", "test"]:
            split_dir = os.path.join(meds_path, "data", split)
            if not os.path.isdir(split_dir):
                continue
            for fname in sorted(os.listdir(split_dir)):
                if not (fname.startswith("data_") and fname.endswith(".parquet")):
                    continue
                shard_idx = int(fname[len("data_"):-len(".parquet")])
                df = polars.read_parquet(
                    os.path.join(split_dir, fname), columns=["subject_id"]
                )
                self._shard_map[shard_idx] = (split, df["subject_id"].unique(maintain_order=True).to_list())

        n_patients = sum(len(v[1]) for v in self._shard_map.values())
        print(f"Loaded {n_patients} patients across {len(self._shard_map)} shards")

    def _stratify_patient_ids(self, pos_patient_ids, all_patient_ids):
        """Interleave patient IDs so each shard has approximately equal positive labels.

        Patients are separated into positive and negative pools, each shuffled
        independently, then merged shard-by-shard so each shard receives
        ~(n_pos / n_total) * shard_size positive patients.
        """
        shard_size = self.config.sql.export.shard_size
        pos_set = set(pos_patient_ids)
        pos_ids = [pid for pid in all_patient_ids if pid in pos_set]
        neg_ids = [pid for pid in all_patient_ids if pid not in pos_set]
        np.random.shuffle(pos_ids)
        np.random.shuffle(neg_ids)

        n_total = len(pos_ids) + len(neg_ids)
        if n_total == 0:
            return []
        ratio = len(pos_ids) / n_total

        patient_ids = []
        pos_idx = 0
        neg_idx = 0
        while pos_idx < len(pos_ids) or neg_idx < len(neg_ids):
            n_remaining = (len(pos_ids) - pos_idx) + (len(neg_ids) - neg_idx)
            this_shard = min(shard_size, n_remaining)
            # Cumulative targeting: how many positives should exist in total through
            # the end of this shard, minus how many have already been assigned.
            # This causes per-shard rounding errors to cancel rather than accumulate.
            target_total_pos = round(ratio * (pos_idx + neg_idx + this_shard))
            n_pos_shard = max(0, min(target_total_pos - pos_idx, len(pos_ids) - pos_idx))
            n_neg_shard = min(this_shard - n_pos_shard, len(neg_ids) - neg_idx)

            shard_pos = pos_ids[pos_idx:pos_idx + n_pos_shard]
            shard_neg = neg_ids[neg_idx:neg_idx + n_neg_shard]
            pos_idx += len(shard_pos)
            neg_idx += len(shard_neg)

            combined = shard_pos + shard_neg
            np.random.shuffle(combined)
            patient_ids.extend(combined)

        return patient_ids

    def _load_from_db(self):
        """Original logic: load patient IDs from the database."""
        cur = self.conn.cursor()

        # For datasets where labels are derived at export time (e.g. MIMIC-IV), skip the label table
        if self.config.sql.export.get("label_source", "table") == "derived":
            cur.execute("SELECT DISTINCT %s FROM %s;" % (self.config.sql.export.patient_id, self.config.sql.export.all_patient_table))
            data = cur.fetchall()
            self.pos_patient_ids = []
            self.patient_ids = [row[0] for row in data]
            np.random.shuffle(self.patient_ids)
            return

        slt = self.config.sql.simplified_label_table
        cur.execute(
            f"SELECT {slt.patient_id}, CAST({slt.label} AS INT) FROM {slt.table};"
        )
        data = cur.fetchall()
        all_labeled = [(row[0], row[1]) for row in data]
        self.pos_patient_ids = [pid for pid, label in all_labeled if label == 1]

        if self.config.sql.export.quantity != "full":
            quantity_pos = self.config.sql.export.quantity // 2
            quantity_neg = self.config.sql.export.quantity - quantity_pos
            neg_patient_ids = [pid for pid, label in all_labeled if label == 0]
            self.patient_ids = self.pos_patient_ids[:quantity_pos] + neg_patient_ids[:quantity_neg]
        else:
            self.patient_ids = [pid for pid, _ in all_labeled]
            np.random.shuffle(self.patient_ids)

        if self.config.sql.export.get("stratify_shards", False):
            print(f"Stratifying shards by label ({len(self.pos_patient_ids)} positive / {len(self.patient_ids)} total)")
            self.patient_ids = self._stratify_patient_ids(self.pos_patient_ids, self.patient_ids)

    @staticmethod
    def worker(config, shard_idx, shard_subject_ids):
        meds_path = config.paths.meds_path
        write_folder = config.sql.export_path

        data_exists = os.path.isdir(os.path.join(meds_path, "data", "train"))
        expected_tasks = list(config.sql.get("tasks", []))
        tasks_done = {t for t in expected_tasks if os.path.isdir(os.path.join(meds_path, "tasks", t))}

        # if data_exists and tasks_done == set(expected_tasks):
        #     return

        while True:
            try:
                if config.sql.get("converter", "merative") == "mimic":
                    converter = MIMICToMEDS(config, None)
                else:
                    converter = MerativeToMEDS(config, None)
                all_rows, all_task_labels = converter.convert_patient_subset(shard_subject_ids, tqdm_pos=shard_idx % config.sql.export.n_jobs, shard_idx=shard_idx)

                # if not data_exists:
                data_shard_name = os.path.join(write_folder, "data", f"data_{shard_idx}.parquet")
                data_table = pa.Table.from_pylist(all_rows, data_schema)
                pq.write_table(data_table, data_shard_name)

                for task_name, task_labels in all_task_labels.items():
                    if task_name not in tasks_done:
                        task_dir = os.path.join(write_folder, "tasks", task_name)
                        os.makedirs(task_dir, exist_ok=True)
                        labels_shard_name = os.path.join(task_dir, f"labels_{shard_idx}.parquet")
                        labels_table = pa.Table.from_pylist(task_labels, label_schema)
                        pq.write_table(labels_table, labels_shard_name)
            except urllib3.exceptions.ProtocolError or urllib3.exceptions.ReadTimeoutError:
                print("Protocol Error, retrying shard %d" % shard_idx)
                continue
            break

    @staticmethod
    def labels_worker(config, shard_idx: int, split: str, subject_ids: list) -> None:
        meds_path = config.paths.meds_path
        expected_tasks = list(config.sql.get("tasks", []))

        tasks_to_write = [
            t for t in expected_tasks
            if not os.path.exists(
                os.path.join(meds_path, "tasks", t, split, f"labels_{shard_idx}.parquet")
            )
        ]
        if not tasks_to_write:
            return  # idempotent: all label shards already exist

        while True:
            try:
                if config.sql.get("converter", "merative") == "mimic":
                    converter = MIMICToMEDS(config, None)
                else:
                    converter = MerativeToMEDS(config, None)
                _, all_task_labels = converter.convert_patient_subset(
                    subject_ids,
                    tqdm_pos=shard_idx % config.sql.export.n_jobs,
                    shard_idx=shard_idx,
                )
            except urllib3.exceptions.ProtocolError or urllib3.exceptions.ReadTimeoutError:
                print(f"Protocol Error, retrying labels shard {shard_idx}")
                continue
            break

        for task in tasks_to_write:
            label_dir = os.path.join(meds_path, "tasks", task, split)
            os.makedirs(label_dir, exist_ok=True)
            label_path = os.path.join(label_dir, f"labels_{shard_idx}.parquet")
            rows = all_task_labels.get(task, [])
            pq.write_table(pa.Table.from_pylist(rows, label_schema), label_path)

    @staticmethod
    def shards_worker(config, shard_idx: int, split: str, subject_ids: list) -> None:
        meds_path = config.paths.meds_path
        data_path = os.path.join(meds_path, "data", split, f"data_{shard_idx}.parquet")

        while True:
            try:
                if config.sql.get("converter", "merative") == "mimic":
                    converter = MIMICToMEDS(config, None)
                else:
                    converter = MerativeToMEDS(config, None)
                all_rows, all_task_labels = converter.convert_patient_subset(
                    subject_ids,
                    tqdm_pos=shard_idx % config.sql.export.n_jobs,
                    shard_idx=shard_idx,
                )
            except urllib3.exceptions.ProtocolError or urllib3.exceptions.ReadTimeoutError:
                print(f"Protocol Error, retrying data shard {shard_idx}")
                continue
            break

        pq.write_table(pa.Table.from_pylist(all_rows, data_schema), data_path)

        for task_name, task_labels in all_task_labels.items():
            label_path = os.path.join(meds_path, "tasks", task_name, split, f"labels_{shard_idx}.parquet")
            os.makedirs(os.path.dirname(label_path), exist_ok=True)
            pq.write_table(pa.Table.from_pylist(task_labels, label_schema), label_path)

    def _run_shards_only(self) -> None:
        n_jobs = self.config.sql.export.n_jobs if not self.config.debug else 1
        jobs = list(self._shard_map.items())
        print(f"Shards-only: {len(jobs)} shards, {n_jobs} jobs")

        Parallel(n_jobs=n_jobs)(
            delayed(self.shards_worker)(self.config, shard_idx, split, subject_ids)
            for shard_idx, (split, subject_ids) in tqdm(jobs, total=len(jobs))
        )

    def _run_labels_only(self) -> None:
        n_jobs = self.config.sql.export.n_jobs if not self.config.debug else 1
        jobs = list(self._shard_map.items())
        print(f"Labels-only: {len(jobs)} shards, {n_jobs} jobs")

        Parallel(n_jobs=n_jobs)(
            delayed(self.labels_worker)(self.config, shard_idx, split, subject_ids)
            for shard_idx, (split, subject_ids) in tqdm(jobs, total=len(jobs))
        )

    def run(self):
        if self.config.get("labels_only", False):
            self._run_labels_only()
            return

        if self.config.get("shards_only", False):
            self._run_shards_only()
            return

        # Split the patient IDs into shards
        shard_size = self.config.sql.export.shard_size
        num_shards = len(self.patient_ids) // shard_size
        shards = [slice(i * shard_size, (i + 1) * shard_size) for i in range(num_shards)]
        last_shard_start = 0 if len(shards) == 0 else shards[-1].stop
        # Add the remainder to the last shard
        shards.append(slice(last_shard_start, len(self.patient_ids)))

        if not self.config.get("organize_only", False):
            # Send to joblib for parallel processing
            n_jobs = self.config.sql.export.n_jobs if not self.config.debug else 1
            print("Processing %d shards with %d jobs" % (len(shards), n_jobs))
            Parallel(n_jobs=n_jobs,
                      )(delayed(self.worker)(self.config, idx, self.patient_ids[shard]) for idx, shard in tqdm(enumerate(shards), total=len(shards)))
        else:
            print("Skipping export, organizing existing files only")

        # MEDS 0.4.0: Rearrange data and label shards into train/validation/test
        files = os.listdir(os.path.join(self.config.sql.export_path, "data"))
        data_files = sorted([x for x in files if x.startswith("data_") and x.endswith(".parquet")])

        if self._shard_split_map is not None:
            # Use the pre-defined shard-to-split mapping from the patient order file
            train_shards = [i for i, s in self._shard_split_map.items() if s == "train"]
            val_shards = [i for i, s in self._shard_split_map.items() if s == "validation"]
            test_shards = [i for i, s in self._shard_split_map.items() if s == "test"]
        else:
            # Original logic: shuffle shard indices and split by ratio
            shard_indices = [int(f.replace("data_", "").replace(".parquet", "")) for f in data_files]
            np.random.shuffle(shard_indices)

            train_len = int(len(shard_indices) * self.config.data.set_size.train)
            val_len = int(len(shard_indices) * self.config.data.set_size.val)
            train_shards = shard_indices[:train_len]
            val_shards = shard_indices[train_len:train_len + val_len]
            test_shards = shard_indices[train_len + val_len:]

        # Discover which task directories were written by workers
        export_tasks_path = os.path.join(self.config.sql.export_path, "tasks")
        task_names = sorted([
            d for d in os.listdir(export_tasks_path)
            if os.path.isdir(os.path.join(export_tasks_path, d))
        ]) if os.path.isdir(export_tasks_path) else []

        # Create MEDS 0.4.0 directory structure
        data_path = os.path.join(self.config.paths.meds_path, "data")
        metadata_path = os.path.join(self.config.paths.meds_path, "metadata")

        for split in ["train", "validation", "test"]:
            os.makedirs(os.path.join(data_path, split), exist_ok=True)
        for task_name in task_names:
            for split in ["train", "validation", "test"]:
                os.makedirs(os.path.join(self.config.paths.meds_path, "tasks", task_name, split), exist_ok=True)
        os.makedirs(metadata_path, exist_ok=True)

        # Move files to appropriate directories (shutil.move for cross-mount support)
        export_data_path = os.path.join(self.config.sql.export_path, "data")
        def move_shard_files(shard_list, split_name):
            for shard_idx in shard_list:
                data_file = f"data_{shard_idx}.parquet"
                label_file = f"labels_{shard_idx}.parquet"
                src_data = os.path.join(export_data_path, data_file)
                if os.path.exists(src_data):
                    shutil.move(src_data, os.path.join(data_path, split_name, data_file))
                for task_name in task_names:
                    src_label = os.path.join(export_tasks_path, task_name, label_file)
                    if os.path.exists(src_label):
                        shutil.move(src_label, os.path.join(self.config.paths.meds_path, "tasks", task_name, split_name, label_file))

        move_shard_files(train_shards, "train")
        move_shard_files(val_shards, "validation")
        move_shard_files(test_shards, "test")

        # MEDS 0.4.0: Generate metadata/subject_splits.parquet
        shard_split_map = {}
        for shard_idx in train_shards:
            shard_split_map[shard_idx] = meds.train_split
        for shard_idx in val_shards:
            shard_split_map[shard_idx] = meds.tuning_split
        for shard_idx in test_shards:
            shard_split_map[shard_idx] = meds.held_out_split
        self._generate_subject_splits(metadata_path, shards, shard_split_map)

        # MEDS 0.4.0: Generate metadata/codes.parquet with all unique codes
        if self.config.sql.get("generate_codes_metadata", False):
            self._generate_codes_metadata(data_path, metadata_path)

        # MEDS 0.4.0: Generate dataset_metadata.json
        self._generate_dataset_metadata(metadata_path)

    def _generate_subject_splits(self, metadata_path, shards, shard_split_map):
        """Generate metadata/subject_splits.parquet following MEDS SubjectSplitSchema.

        Each shard is assigned to a split; every patient in that shard inherits the
        shard's split assignment.
        """
        all_subject_splits = []
        for shard_idx, meds_split in shard_split_map.items():
            patient_ids = self.patient_ids[shards[shard_idx]]
            for sid in patient_ids:
                all_subject_splits.append({"subject_id": sid, "split": meds_split})

        splits_df = polars.DataFrame(all_subject_splits).unique(subset=["subject_id"])
        splits_df.write_parquet(os.path.join(metadata_path, "subject_splits.parquet"))

    def _generate_dataset_metadata(self, metadata_path):
        """Generate dataset_metadata.json following MEDS 0.4.0 DatasetMetadataSchema."""
        import json
        from datetime import datetime

        metadata = {
            "dataset_name": self.config.sql.get("dataset_name", "dcm-prediction"),
            "dataset_version": self.config.sql.get("dataset_version", "1.1.0"),
            "etl_name": "dcm-prediction-etl",
            "etl_version": "1.1.0",
            "meds_version": "0.4.0",
            "created_at": datetime.now().isoformat(),
        }

        with open(os.path.join(metadata_path, "dataset_metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

    def _generate_codes_metadata(self, data_path, metadata_path):
        """Generate metadata/codes.parquet with all unique codes from the dataset.

        MEDS 0.4.0 requires:
        - code: string (required)
        - description: string (optional but useful)
        - parent_codes: list<string> (optional but useful for hierarchies)
        """
        all_codes = set()
        for split in ["train", "validation", "test"]:
            split_path = os.path.join(data_path, split)
            if not os.path.exists(split_path):
                continue
            for file in os.listdir(split_path):
                if file.endswith(".parquet"):
                    df = polars.read_parquet(os.path.join(split_path, file))
                    all_codes.update(df["code"].unique().to_list())

        # Build codes metadata with descriptions and parent codes from ontology
        codes_list = sorted(all_codes)
        descriptions = []
        parent_codes_list = []

        for code in codes_list:
            # Get description from ontology if available
            try:
                desc = self.ontology.get_description(code)
            except (KeyError, AttributeError):
                desc = None
            descriptions.append(desc)

            # Get parent codes from ontology if available
            try:
                parents = list(self.ontology.get_parents(code))
            except (KeyError, AttributeError):
                parents = []
            parent_codes_list.append(parents if parents else None)

        # Create codes metadata table matching MEDS 0.4.0 CodeMetadataSchema
        codes_df = polars.DataFrame({
            "code": codes_list,
            "description": descriptions,
            "parent_codes": parent_codes_list,
        })
        codes_df.write_parquet(os.path.join(metadata_path, "codes.parquet"))

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig) -> None:
    if config.get("labels_only", False) or config.get("shards_only", False):
        conn = None
    else:
        conn = new_conn(config)
        if config.sql.connector == "postgres":
            # Enable uncommitted reads for entire session
            conn.cursor().execute("SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL READ UNCOMMITTED;")

    splitter = PatientSplitter(config, conn)
    splitter.run()


if __name__ == "__main__":
    main()