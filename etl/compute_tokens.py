# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

# Imports all CSV files from the directory into our DB.
import os
import sys
from itertools import chain

import rootutils
import hydra
import numpy as np
from multiprocessing import Queue, Process, Manager
import meds
import femr
from datetime import datetime, timedelta
from collections import defaultdict
import pyarrow as pa
import pyarrow.parquet as pq
import polars
from femr.models.processor import FEMRBatchProcessor
from femr.models.tokenizer import FEMRTokenizer

from joblib import Parallel, delayed
from omegaconf import DictConfig, OmegaConf

import rootutils
from tqdm import tqdm

from structured.filters import ValidPatientMEDSFilter

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

from structured.data import data_schema, MEDSDataModule


class TokenExtractor:
    def __init__(self, config: DictConfig, tokenizer: FEMRTokenizer):
        self.config = config
        self.results = []
        self.tokenizer = tokenizer

    def parquet_filename(self) -> str:
        raise NotImplementedError

    def parquet_metadata(self) -> dict:
        return {}

    def analyze_batch(self, example_raw, example_tokens, label) -> str:
        raise NotImplementedError

    def append_result(self, result, patient_id):
        result[self.config.sql.export.patient_id] = patient_id
        self.results.append(result)

    def extract_characteristics(self):
        # Select statement to get all the data
        results_df = polars.DataFrame(self.results)

        breakpoint()
        output_path = os.path.join(self.config.paths.characteristics, self.parquet_filename())

        metadata = self.parquet_metadata()

        # Save the data to a parquet file
        df: pa.Table = results_df.to_arrow()
        pyarrow_table = df.to_pydict()
        pyarrow_table = pa.Table.from_pydict(pyarrow_table, metadata=metadata)
        pq.write_table(pyarrow_table, output_path)
        print(f"Saved to {output_path}")


class TokenCountExtractor(TokenExtractor):
    def parquet_filename(self) -> str:
        return "token_count.pq"

    def parquet_metadata(self) -> dict:
        return {
            "token_count": "int",
            "oov_count": "int",
            "oov_ratio": "float",
        }

    def analyze_batch(self, example_raw, example_tokens, label) -> str:
        if len(example_tokens.shape) == 0:
            token_count = 0
        else:
            token_count = example_tokens.shape[0]
        oov_count_static = sum([1 if m["code"] not in self.tokenizer.code_lookup else 0 for m in example_raw["static_measurements"]])
        inv_count_static = sum([1 if m["code"] in self.tokenizer.code_lookup else 0 for m in example_raw["static_measurements"]])
        oov_count_event = 0
        inv_count_event = 0
        for event in example_raw["events"]:
            oov_count_event += sum([1 if m["code"] not in self.tokenizer.code_lookup else 0 for m in event["measurements"]])
            inv_count_event += sum([1 if m["code"] in self.tokenizer.code_lookup else 0 for m in event["measurements"]])

        oov_count = oov_count_static + oov_count_event
        inv_count = inv_count_static + inv_count_event
        if token_count + oov_count == 0:
            oov_ratio = 0
        else:
            oov_ratio = oov_count / (inv_count + oov_count)

        self.append_result({
            "token_count": token_count,
            "oov_count": oov_count,
            "inv_count": inv_count,
            "oov_ratio": oov_ratio
        }, example_raw["patient_id"])
        
class TokenCountExtendedExtractor(TokenCountExtractor):
    def parquet_filename(self) -> str:
        return "token_count_extended.pq"

    def parquet_metadata(self) -> dict:
        return {
            "extended_token_count": "int",
            "extended_oov_count": "int",
            "extended_inv_count": "int",
            "extended_oov_ratio": "float",
        }

    def __init__(self, config: DictConfig, tokenizer: FEMRTokenizer):
        super().__init__(config, tokenizer)
        config_copy = self.config.copy()
        config_copy.model.new_model_name = "clmbr-t-5k-dcm"
        self.tokenizer = FEMRTokenizer.from_pretrained(config_copy.paths.new_model)
        self.batch_processor = FEMRBatchProcessor(self.tokenizer)

    def analyze_batch(self, example_raw, example_tokens, label) -> str:
        # Use the new tokenizer to compute token counts
        inputs_col = self.batch_processor.convert_patient(example_raw, tensor_type="pt")
        bp = self.batch_processor.collate([inputs_col])
        tokens = bp["batch"]["transformer"]["tokens"].squeeze()
        super().analyze_batch(example_raw, tokens)


    def extract_characteristics(self):
        # Rename the columns
        results_df = polars.DataFrame(self.results)
        results_df = results_df.rename({"token_count": "extended_token_count",
                                        "oov_count": "extended_oov_count",
                                        "inv_count": "extended_inv_count",
                                        "oov_ratio": "extended_oov_ratio"})
        self.results = results_df
        super().extract_characteristics()


class TokenCountHorizon(TokenCountExtractor):
    def parquet_filename(self) -> str:
        return "provider_type.pq"

    def parquet_metadata(self) -> dict:
        return {
            "730_token_count": "int",
            "365_token_count": "int",
            "180_token_count": "int",
        }

    def analyze_batch(self, example_raw, example_tokens, label) -> str:
        pass



class TokenVocabExtractor(TokenCountExtractor):
    def parquet_filename(self) -> str:
        return "encounter_count.pq"

    def parquet_metadata(self) -> dict:
        return {
            "SNOMED_count": "int",
            "RxNorm_count": "int",
            "LOINC_count": "int",
            "CPT4_count": "int",
            "other_count": "int",
        }

    def analyze_batch(self, example_raw, example_tokens, label) -> str:
        invocabs = ["SNOMED", "RxNorm", "LOINC", "CPT4"]
        inv_count = {k: 0 for k in invocabs}
        oov_count = 0
        for event in example_raw["events"]:
            for m in event["measurements"]:
                vocab, code = m["code"].split("/")
                if vocab in invocabs:
                    inv_count[vocab] += 1
                else:
                    oov_count += 1

        self.append_result({
            "SNOMED_count": inv_count["SNOMED"],
            "RxNorm_count": inv_count["RxNorm"],
            "LOINC_count": inv_count["LOINC"],
            "CPT4_count": inv_count["CPT4"],
            "other_count": oov_count
        }, example_raw["patient_id"])


class NoteStatisticsExtractor(TokenExtractor):
    def __init__(self, config: DictConfig, tokenizer: FEMRTokenizer):
        super().__init__(config, tokenizer)

    def parquet_filename(self) -> str:
        return "note_statistics.pq"

    def parquet_metadata(self) -> dict:
        return {
            "note_count": "int",
            # "note_length_chars_tot": "int",
            # "note_length_chars_avg": "float",
            # "note_length_chars_std": "float",
            "note_length_words_tot": "int",
            "note_length_words_avg": "float",
            "note_length_words_std": "float",
            "note_count_6mo": "int",
            "note_length_words_6mo_tot": "int",
            "note_length_words_6mo_avg": "float",
            "note_length_words_6mo_std": "float",
            "note_count_1yr": "int",
            "note_length_words_1yr_tot": "int",
            "note_length_words_1yr_avg": "float",
            "note_length_words_1yr_std": "float",
            "note_count_2yr": "int",
            "note_length_words_2yr_tot": "int",
            "note_length_words_2yr_avg": "float",
            "note_length_words_2yr_std": "float",
            "note_count_neuro": "int",
            "note_length_words_neuro_tot": "int",
            "note_length_words_neuro_avg": "float",
            "note_length_words_neuro_std": "float",
            "note_count_neuro_6mo": "int",
            "note_length_words_neuro_6mo_tot": "int",
            "note_length_words_neuro_6mo_avg": "float",
            "note_length_words_neuro_6mo_std": "float",
        }

    @staticmethod
    def _is_neuronote(row: dict) -> bool:
        """Mirror the neurosurgeon check used in CombinedLightningModule."""
        metadata = row.get("metadata", "") or ""
        return (
            "Neurological Surgery/Neurological Surgery" in metadata
            or "Orthopaedic Surgery/Orthopaedic Surgery" in metadata
            or "Neurology" in metadata
        )

    def analyze_batch(self, example_raw, example_tokens, label) -> str:
        # MEDS 0.4.0: example_raw is a flat polars DataFrame; label is a dict
        # with subject_id / prediction_time / boolean_value.
        word_count = []
        word_count_before_dx = []
        word_count_6mo = []
        word_count_1yr = []
        word_count_2yr = []
        word_count_after = []
        word_count_neuro = []
        word_count_neuro_6mo = []
        dx_date = label["prediction_time"]

        subject_id = label["subject_id"]

        for row in example_raw.iter_rows(named=True):
            text_value = row.get("text_value")
            if text_value is not None and len(text_value) > 0:
                note_word_count = len(text_value.split())
                word_count.append(note_word_count)
                event_time = row["time"]
                if dx_date is not None:
                    lower_bound = dx_date - timedelta(days=730)
                    if lower_bound <= event_time <= dx_date:
                        word_count_before_dx.append(note_word_count)
                    if lower_bound <= event_time <= dx_date - timedelta(days=180):
                        word_count_6mo.append(note_word_count)
                    if lower_bound <= event_time <= dx_date - timedelta(days=365):
                        word_count_1yr.append(note_word_count)
                    if event_time <= dx_date - timedelta(days=730):
                        word_count_2yr.append(note_word_count)
                    if dx_date <= event_time <= dx_date + timedelta(days=365):
                        word_count_after.append(note_word_count)
                if self._is_neuronote(row):
                    word_count_neuro.append(note_word_count)
                    if dx_date is not None and dx_date - timedelta(days=180) <= event_time <= dx_date:
                        word_count_neuro_6mo.append(note_word_count)

        # note_length_total = np.sum(char_count)
        # note_length_avg = np.mean(char_count)
        # note_length_std = np.std(char_count)

        note_count = len(word_count)
        word_count_total = np.sum(word_count)
        word_count_avg = np.mean(word_count)
        word_count_std = np.std(word_count)

        note_count_6mo = len(word_count_6mo)
        word_count_total_6mo = np.sum(word_count_6mo)
        word_count_avg_6mo = np.mean(word_count_6mo)
        word_count_std_6mo = np.std(word_count_6mo)

        note_count_1yr = len(word_count_1yr)
        word_count_total_1yr = np.sum(word_count_1yr)
        word_count_avg_1yr = np.mean(word_count_1yr)
        word_count_std_1yr = np.std(word_count_1yr)

        note_count_2yr = len(word_count_2yr)
        word_count_total_2yr = np.sum(word_count_2yr)
        word_count_avg_2yr = np.mean(word_count_2yr)
        word_count_std_2yr = np.std(word_count_2yr)

        note_count_after = len(word_count_after)
        word_count_total_after = np.sum(word_count_after)
        word_count_avg_after = np.mean(word_count_after)
        word_count_std_after = np.std(word_count_after)

        note_count_before = len(word_count_before_dx)
        word_count_total_before = np.sum(word_count_before_dx)
        word_count_avg_before = np.mean(word_count_before_dx)
        word_count_std_before = np.std(word_count_before_dx)

        note_count_neuro = len(word_count_neuro)
        word_count_total_neuro = np.sum(word_count_neuro)
        word_count_avg_neuro = np.mean(word_count_neuro) if word_count_neuro else 0.0
        word_count_std_neuro = np.std(word_count_neuro) if word_count_neuro else 0.0

        note_count_neuro_6mo = len(word_count_neuro_6mo)
        word_count_total_neuro_6mo = np.sum(word_count_neuro_6mo)
        word_count_avg_neuro_6mo = np.mean(word_count_neuro_6mo) if word_count_neuro_6mo else 0.0
        word_count_std_neuro_6mo = np.std(word_count_neuro_6mo) if word_count_neuro_6mo else 0.0

        self.append_result({
            "note_count": note_count,
            "note_length_words_tot": word_count_total,
            "note_length_words_avg": word_count_avg,
            "note_length_words_std": word_count_std,
            "note_count_6mo": note_count_6mo,
            "note_length_words_6mo_tot": word_count_total_6mo,
            "note_length_words_6mo_avg": word_count_avg_6mo,
            "note_length_words_6mo_std": word_count_std_6mo,
            "note_count_1yr": note_count_1yr,
            "note_length_words_1yr_tot": word_count_total_1yr,
            "note_length_words_1yr_avg": word_count_avg_1yr,
            "note_length_words_1yr_std": word_count_std_1yr,
            "note_count_2yr": note_count_2yr,
            "note_length_words_2yr_tot": word_count_total_2yr,
            "note_length_words_2yr_avg": word_count_avg_2yr,
            "note_length_words_2yr_std": word_count_std_2yr,
            "note_count_after": note_count_after,
            "note_length_words_after_tot": word_count_total_after,
            "note_length_words_after_avg": word_count_avg_after,
            "note_length_words_after_std": word_count_std_after,
            "note_count_before": note_count_before,
            "word_count_total_before": word_count_total_before,
            "word_count_avg_before": word_count_avg_before,
            "word_count_std_before": word_count_std_before,
            "note_count_neuro": note_count_neuro,
            "note_length_words_neuro_tot": word_count_total_neuro,
            "note_length_words_neuro_avg": word_count_avg_neuro,
            "note_length_words_neuro_std": word_count_std_neuro,
            "note_count_neuro_6mo": note_count_neuro_6mo,
            "note_length_words_neuro_6mo_tot": word_count_total_neuro_6mo,
            "note_length_words_neuro_6mo_avg": word_count_avg_neuro_6mo,
            "note_length_words_neuro_6mo_std": word_count_std_neuro_6mo,
        }, subject_id)

class LabelExtractor(TokenExtractor):
    def parquet_filename(self) -> str:
        return "label_condensed.pq"

    def parquet_metadata(self) -> dict:
        return {
            "note_count": "int",
        }

    def analyze_batch(self, example_raw, example_tokens, label) -> str:
        self.append_result({
            "label": int(label["boolean_value"]),
        }, label["subject_id"])

@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig) -> None:
    # conn = new_conn(config)

    if not os.path.exists(config.paths.characteristics):
        os.makedirs(config.paths.characteristics)

    # patient_id = config.sql.export.patient_id
    # all_patient_table = config.sql.export.all_patient_table
    # total_patients = conn.cursor().execute(f"SELECT COUNT(DISTINCT {patient_id}) FROM {all_patient_table}").fetchone()[
    #     0]

    config.model.meds_version = "0.1.0"
    data_module = MEDSDataModule(config)
    valid_patients = ValidPatientMEDSFilter(config)
    data_module.prepare_data()
    tokenizer = FEMRTokenizer.from_pretrained(config.model.pretrained_model_name)
    batch_processor = FEMRBatchProcessor(tokenizer)

    cohort_id = config.sql.cohort_control_matching_list.cohort_id
    control_id = config.sql.cohort_control_matching_list.control_id
    matched_date = config.sql.cohort_control_matching_list.matched_date
    single_diagnosis_patient_id = config.sql.single_diagnosis_patients.patient_id

    single_diagnosis_patients_list = polars.DataFrame(pq.read_table(config.sql.single_diagnosis_patients_path))
    single_diagnosis_patients = set(single_diagnosis_patients_list[single_diagnosis_patient_id].unique())

    cohort_control_matching_list = polars.DataFrame(pq.read_table(config.sql.cohort_control_matching_list_path))
    cohort_patients = set(cohort_control_matching_list[cohort_id].unique()).difference(single_diagnosis_patients)
    control_patients = set(cohort_control_matching_list[control_id].unique()).difference(single_diagnosis_patients)
    control_patient_dates = {row[control_id]: row[matched_date] for row in cohort_control_matching_list.iter_rows(named=True) if row[control_id] in control_patients}

    extractors = [e(config, tokenizer) for e in  [
        #TokenCountExtendedExtractor,
        #TokenCountExtractor,
        # AgeAtDiagnosisExtractor,
        #TokenCountHorizon,
        #TokenVocabExtractor,
        #NoteStatisticsExtractor,
        LabelExtractor
    ]]

    dls = chain(data_module.train_dataloader(), data_module.val_dataloader(), data_module.test_dataloader())
    #dls = data_module.train_dataloader()

    skips = 0
    for batch, in tqdm(dls):
        #inputs_col = batch_processor.convert_patient(batch["patient"], tensor_type="pt")
        #bp = batch_processor.collate([inputs_col])
        #tokens = bp["batch"]["transformer"]["tokens"].squeeze()
        subject_id = batch["label"]["subject_id"]
        if batch["label"]["prediction_time"] is None and subject_id in control_patients:
            dx_date = control_patient_dates[subject_id]
            batch["label"]["prediction_time"] = dx_date
        if subject_id not in control_patients and subject_id not in cohort_patients:
            skips += 1
            continue
        for extractor in extractors:
            extractor.analyze_batch(batch["patient"], None, label=batch["label"])
        if config.debug:
            break
    print(skips)

    # Save results
    for extractor in extractors:
        extractor.extract_characteristics()

if __name__ == "__main__":
    main()