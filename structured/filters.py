# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

import os
from collections import defaultdict

import rootutils

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

import femr
import hydra
import meds
import datetime

import numpy as np
import polars
import pyarrow.parquet as pq
from omegaconf import DictConfig
from tqdm import tqdm

from structured.data import MEDSDataModule

# MEDS 0.4.0 birth/death codes
BIRTH_CODE = meds.birth_code  # "MEDS_BIRTH"
DEATH_CODE = meds.death_code  # "MEDS_DEATH"
LEGACY_BIRTH_CODE = "SNOMED/184099003"
LEGACY_DEATH_CODE = "SNOMED/419620001"


class RightCensorTokensFEMRFilter:
    def __init__(self, config, **kwargs):
        self.config = config

    def filter(self,  batch):
        #if self.config.train.skip_above_measurements:
        measurements_ct = batch["batch"]["transformer"]["patient_lengths"][:, 0]
        if measurements_ct > self.config.train.skip_above_measurements:
            batch["batch"]["patient_ids"] = batch["batch"]["patient_ids"][:, -self.config.train.skip_above_measurements:]
            for k in batch["batch"]["transformer"].keys():
                batch["batch"]["transformer"][k] = batch["batch"]["transformer"][k][:, -self.config.train.skip_above_measurements:]
            batch["batch"]["transformer"]["patient_lengths"][:, 0] = self.config.train.skip_above_measurements
        return batch

class ValidPatientMEDSFilter:
    def __init__(self, config, **kwargs):
        """
        Maps patients to cohort and censors based on horizon.
        :param config:
        :param kwargs:
        """
        self.config = config

        cohort_id = config.sql.cohort_control_matching_list.cohort_id
        control_id = config.sql.cohort_control_matching_list.control_id
        matched_date = config.sql.cohort_control_matching_list.matched_date
        single_diagnosis_patient_id = config.sql.single_diagnosis_patients.patient_id

        self.single_diagnosis_patients_list = polars.DataFrame(pq.read_table(self.config.sql.single_diagnosis_patients_path))
        self.single_diagnosis_patients = set(self.single_diagnosis_patients_list[single_diagnosis_patient_id].unique())

        self.cohort_control_matching_list = polars.DataFrame(pq.read_table(self.config.sql.cohort_control_matching_list_path))
        self.cohort_patients = set(self.cohort_control_matching_list[cohort_id].unique()).difference(self.single_diagnosis_patients)
        self.control_patients = set(self.cohort_control_matching_list[control_id].unique()).difference(self.single_diagnosis_patients)
        self.control_patient_dates = {row[control_id]: row[matched_date] for row in self.cohort_control_matching_list.iter_rows(named=True) if row[control_id] in self.control_patients}

        self.valid_patients = self.cohort_patients.union(self.control_patients)

        # Filter by only if they did not see a surgeon.
        self.no_surgeries = "neurosurgeon_screening" in self.config.model
        if self.no_surgeries:
            self.surgeon_date = polars.read_parquet(os.path.join(self.config.paths.characteristics, "provider_surgeon_encounter_date.pq"))
            # Get rid of tz
            self.surgeon_date = self.surgeon_date.with_columns(polars.col("encounter_first_neurosurgery_ts").dt.replace_time_zone(None).alias("encounter_first_neurosurgery_ts"))
            # Transform to dict
            self.surgeon_date = self.surgeon_date.rows_by_key(self.config.sql.export.patient_id)

    def filter(self, batch):
        # MEDS 0.4.0: Get subject_id from label (uses subject_id instead of patient_id)
        subject_id = batch[0]["label"]["subject_id"]

        # Filter out patients not in the cohort_control_matching_list
        if subject_id not in self.valid_patients:
            return None

        # Determine if patient is cohort or control.
        # If cohort, censor from prediction date.
        if subject_id in self.cohort_patients and batch[0]["label"]["prediction_time"] is not None:
            dx_date = batch[0]["label"]["prediction_time"]
        elif subject_id in self.control_patients and batch[0]["label"]["prediction_time"] is not None:
            dx_date = batch[0]["label"]["prediction_time"]
        elif subject_id in self.control_patients:
            dx_date = self.control_patient_dates[subject_id]
        else:
            return None

        if self.config.horizon.lower.days is not None:
            censor_before = dx_date - datetime.timedelta(**self.config.horizon.upper)
            censor_after = dx_date - datetime.timedelta(**self.config.horizon.lower)
        else:
            censor_before = dx_date - datetime.timedelta(**self.config.horizon.upper)
            censor_after = None

        # Skip if they saw a surgeon before the prediction window but not after the backfill date
        if self.no_surgeries and subject_id in self.surgeon_date:
            surgery_lower = dx_date - datetime.timedelta(**self.config.model.neurosurgeon_screening.lower)
            surgery_upper = dx_date - datetime.timedelta(**self.config.model.neurosurgeon_screening.upper)
            if surgery_lower < self.surgeon_date[subject_id][0][0] < surgery_upper:
                return None

        # MEDS 0.4.0: Filter flat rows based on time
        patient_data = batch[0]["patient"]

        # Filter rows before censor_before
        filtered_data = patient_data.filter(polars.col("time") < censor_before)

        # If censor_after is set, also filter rows after censor_after (but keep birth codes)
        if censor_after is not None:
            birth_codes = [BIRTH_CODE, LEGACY_BIRTH_CODE]
            filtered_data = filtered_data.filter(
                (polars.col("time") > censor_after) | (polars.col("code").is_in(birth_codes))
            )

        # Write the resolved dx_date back so callers can read the effective
        # prediction_time even for controls whose label stores None.
        batch[0]["label"]["prediction_time"] = dx_date

        batch[0]["patient"] = filtered_data
        return batch

class ValidPatientSimplifiedFilter:
    """Censors each patient's record using prediction_time + horizon config.
    Assumes all patients in the dataset are already valid."""

    def __init__(self, config, **kwargs):
        self.config = config

    def filter(self, batch):
        prediction_time = batch[0]["label"]["prediction_time"]
        if prediction_time is None:
            return None

        if self.config.horizon.lower.days is not None:
            censor_before = prediction_time - datetime.timedelta(**self.config.horizon.upper)
            censor_after = prediction_time - datetime.timedelta(**self.config.horizon.lower)
        else:
            censor_before = prediction_time - datetime.timedelta(**self.config.horizon.upper)
            censor_after = None

        patient_data = batch[0]["patient"]
        filtered_data = patient_data.filter(polars.col("time") < censor_before)

        if censor_after is not None:
            birth_codes = [BIRTH_CODE, LEGACY_BIRTH_CODE]
            filtered_data = filtered_data.filter(
                (polars.col("time") > censor_after) | (polars.col("code").is_in(birth_codes))
            )

        batch[0]["patient"] = filtered_data
        return batch


class SimplePredictionTimeFilter:
    def __init__(self, config, **kwargs):
        self.config = config

    def filter(self, batch):
        prediction_time = batch[0]["label"]["prediction_time"]

        # MEDS 0.4.0: Filter flat rows based on time
        patient_data = batch[0]["patient"]

        # Filter rows where time is before prediction_time
        filtered_data = patient_data.filter(polars.col("time") < prediction_time)

        if filtered_data.height == 0:
            return None

        batch[0]["patient"] = filtered_data
        return batch

class NullMeasurementMEDSFilter:
    def __init__(self, config, **kwargs):
        self.config = config

    def filter(self, batch):
        # MEDS 0.4.0: Set numeric_value to null in flat DataFrame
        patient_data = batch[0]["patient"]
        batch[0]["patient"] = patient_data.with_columns(polars.lit(None).alias("numeric_value"))
        return batch

class DeduplicateMEDSFilter:
    def __init__(self, config, **kwargs):
        self.config = config

    def filter(self, batch):
        # MEDS 0.4.0: Keep only first occurrence of each code in flat DataFrame
        patient_data = batch[0]["patient"]
        # Use unique to keep first occurrence of each code
        batch[0]["patient"] = patient_data.unique(subset=["code"], keep="first", maintain_order=True)
        return batch

class SynonymMEDSFilter:
    def __init__(self, config, **kwargs):
        self.config = config
        self.filtered_codes = {"SNOMED/75467001", "SNOMED/65260001", "SNOMED/1156963006"}

    def filter(self, batch):
        # MEDS 0.4.0: Filter out rows with filtered codes from flat DataFrame
        patient_data = batch[0]["patient"]
        batch[0]["patient"] = patient_data.filter(~polars.col("code").is_in(self.filtered_codes))
        return batch

class TopKMEDSFilter:
    """
    Analyze the frequency of events that occur in the cohort and control groups, and keep the top K from each group.
    """
    def __init__(self, config, **kwargs):
        self.config = config
        self.valid_patients_filter = ValidPatientMEDSFilter(config)
        k_events = 1000

        if os.path.exists(self.config.paths.top_k_events_path):
            top_k_events_df = polars.DataFrame(pq.read_table(self.config.paths.top_k_events_path))
            # Find the top cohort events by count
            top_k_control_events = top_k_events_df.top_k(k_events, by="control_count")["cohort_event"].to_list()
            # Find the top control events by ratio of cohort to control count
            top_k_cohort_events = top_k_events_df.lazy().with_columns((polars.col("cohort_count") / polars.col("control_count")).alias("lr")).collect()
            top_k_cohort_events = top_k_cohort_events.top_k(k_events, by="lr")["cohort_event"].to_list()
            self.top_k_events = set(top_k_control_events).union(set(top_k_cohort_events))
        else:
            self.top_k_events = None

    def analyze(self, dm):
        cohort_counts = defaultdict(int)
        control_counts = defaultdict(int)
        for batch, in tqdm(dm.train_dataloader()):
            # MEDS 0.4.0: Get subject_id from label
            subject_id = batch["label"]["subject_id"]
            if subject_id not in self.valid_patients_filter.valid_patients:
                continue

            # MEDS 0.4.0: Iterate over flat rows
            patient_data = batch["patient"]
            if subject_id in self.valid_patients_filter.cohort_patients:
                for row in patient_data.iter_rows(named=True):
                    cohort_counts[row["code"]] += 1
            elif subject_id in self.valid_patients_filter.control_patients:
                for row in patient_data.iter_rows(named=True):
                    control_counts[row["code"]] += 1

        # Collate
        rows = []
        for k in set(control_counts.keys()).union(cohort_counts.keys()):
            row = {
                "cohort_event": k,
                "cohort_count": cohort_counts[k],
                "control_count": control_counts[k],
            }
            rows.append(row)

        df = polars.DataFrame(rows)
        df_arrow = df.to_arrow()
        pq.write_table(df_arrow, self.config.paths.top_k_events_path)

    def filter(self, batch):
        # MEDS 0.4.0: Filter flat rows to only include top k codes
        patient_data = batch[0]["patient"]
        batch[0]["patient"] = patient_data.filter(polars.col("code").is_in(self.top_k_events))
        return batch


class UplevelOntologyMEDSFilter:
    """
    Moves up code to the first parent in the hierarchy.
    """
    def __init__(self, config, ontology=None, **kwargs):
        self.config = config
        self.ontology: femr.ontology.Ontology = ontology

    def filter(self, batch):
        # MEDS 0.4.0: Map codes to parent codes in flat DataFrame
        patient_data = batch[0]["patient"]

        # Build mapping from code to parent
        def get_parent_code(code):
            if code in (BIRTH_CODE, LEGACY_BIRTH_CODE, DEATH_CODE, LEGACY_DEATH_CODE):
                return code
            parents = self.ontology.get_parents(code)
            if len(parents) > 0:
                return next(iter(parents))
            return code

        # Get unique codes and map them
        unique_codes = patient_data["code"].unique().to_list()
        code_to_parent = {code: get_parent_code(code) for code in unique_codes}

        # Apply mapping using replace
        batch[0]["patient"] = patient_data.with_columns(
            polars.col("code").replace(code_to_parent).alias("code")
        )
        return batch

class IdentitySerializeMEDSFilter:
    def __init__(self, config, ontology, tokenizer, max_length):
        self.config = config
        self.ontology = ontology
        self.tokenizer = tokenizer
        self.max_length = max_length

    def filter(self, batch):
        # MEDS 0.4.0: Serialize flat rows into a prompt
        patient_data = batch[0]["patient"]
        input_codes = []

        # Iterate in reverse order (most recent first)
        rows = list(patient_data.iter_rows(named=True))
        for row in reversed(rows):
            code_name = self.ontology.get_description(row["code"])
            if code_name is None:
                code_name = "Unknown"
            input_codes.append(code_name)

            if len(input_codes) >= self.max_length:
                break

        input_codes = list(reversed(input_codes))
        return input_codes


class OntologySerializeMEDSFilter:
    def __init__(self, config, ontology, tokenizer, max_length):
        self.config = config
        self.ontology = ontology
        self.tokenizer = tokenizer
        self.max_length = max_length

    def filter(self, batch):
        # MEDS 0.4.0: Serialize flat rows into a prompt
        patient_data = batch[0]["patient"]
        input_codes = []
        total_strlen = len(self.tokenizer(self.config.train.prompt.format(input="", output="")))

        # Iterate in reverse order (most recent first)
        rows = list(patient_data.iter_rows(named=True))
        for row in reversed(rows):
            code_name = self.ontology.get_description(row["code"])
            if code_name is None:
                code_name = "Unknown"
            input_codes.append(code_name)
            total_strlen += len(self.tokenizer(code_name)["input_ids"])

            if total_strlen >= self.max_length:
                break

        input_codes = list(reversed(input_codes))
        return input_codes


class PhemapSerializeFilter:
    """

    """
    def __init__(self, config, ontology=None, tokenizer=None, max_length=None):
        self.config = config
        # Ontology not used
        self.ontology = None
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Load the CSV mapping
        if not os.path.exists(self.config.paths.phemap_path):
            phemap_csv = polars.read_csv(self.config.paths.phemap_path.replace(".parquet", ".csv"))
            self.phemap = phemap_csv
            self.phemap.write_parquet(self.config.paths.phemap_path)
        else:
            self.phemap = polars.DataFrame(pq.read_table(self.config.paths.phemap_path))

        source_map = {
            "SNOMED": "SNOMEDCT_US",
            "RxNorm": "RXNORM",
            "LOINC": "LNC",
            "CPT4": "CPT"
        }

    def filter(self, batch):
        # MEDS 0.4.0: Serialize flat rows into a prompt
        patient_data = batch[0]["patient"]
        input_codes = []
        total_strlen = len(self.tokenizer(self.config.train.prompt.format(input="", output="")))

        # Iterate in reverse order (most recent first)
        rows = list(patient_data.iter_rows(named=True))
        for row in reversed(rows):
            code = row["code"]
            code_name = None
            if "/" in code:
                original_source, original_code = code.split("/", 1)
                # TODO: Implement phemap lookup
                code_name = self.phemap.filter(polars.col("code") == code).select("name").item() if code_name is None else code_name

            if code_name is None:
                code_name = "Unknown"

            input_codes.append(code_name)
            total_strlen += len(self.tokenizer(code_name)["input_ids"])

            if total_strlen >= self.max_length:
                break

        input_codes = list(reversed(input_codes))
        return input_codes



@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig):
    if "filter_analyze" in config:
        filter = eval(config.filter_analyze)(config)
        data_module = MEDSDataModule(config)
        data_module.prepare_data()
        filter.analyze(data_module)


if __name__ == "__main__":
    main()
