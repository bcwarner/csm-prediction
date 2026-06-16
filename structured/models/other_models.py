# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

from collections import Counter
from typing import Any, List

import lightning as pl
from polars.exceptions import NoRowsReturnedError

import transformers
from Sophia.sophia import SophiaG

import torch.nn as nn
import torch
import pickle

from etl.compute_characteristics import *
from structured.filters import *


def try_float(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return 0


def patient_characteristics_map(config):
    col_order = { # Merative -> BJC
    "merative": ['person_id', 'gender_source_value_Female', 'gender_source_value_Male', 'gender_source_value_Unknown', 'person_id',
                 'race_source_value_American Indian or Alaska Native', 'race_source_value_Asian', 'race_source_value_Black or African American',
                 'race_source_value_Declined', 'race_source_value_Other', 'race_source_value_Other Pacific Islander', 'race_source_value_Unable to Answer',
                 'race_source_value_Unknown', 'race_source_value_White', 'race_source_value_null', 'person_id', 'payer_concept_name_Blue Cross Managed Care',
                 'payer_concept_name_Department of Veterans Affairs', 'payer_concept_name_DoD TRICARE Prime - Health Management Organization (HMO)',
                 'payer_concept_name_Managed Care Health Management Organization (HMO)', 'payer_concept_name_Managed Care Preferred Provider Organization (PPO)',
                 'payer_concept_name_Managed Care, Unspecified', 'payer_concept_name_Medicaid', 'payer_concept_name_Medicaid Managed Care', 'payer_concept_name_Medicare',
                 'payer_concept_name_Medicare Managed Care', 'payer_concept_name_Medicare supplemental policy (as second payer)', 'payer_concept_name_Military Treatment Facility - TRICARE For Life (TFL)', 'payer_concept_name_Miscellaneous Program', 'payer_concept_name_Private Health Insurance',
                 'payer_concept_name_Private Health Insurance - Indemnity', 'payer_concept_name_VA Civilian Health and Medical Program for the VA (CHAMPVA)', "payer_concept_name_Worker's Compensation", 'person_id', 'encounter_count_neurosurgery', 'person_id', 'encounter_count', 'person_id', 'bmi', 'person_id',
                 'tobacco_use_Chewing Nicotine-containing Substances Tobacco~Active', 'tobacco_use_Chewing Nicotine-containing Substances Tobacco~Resolved', 'tobacco_use_Chews tobacco~Active', 'tobacco_use_Current',
                 'tobacco_use_Former', 'tobacco_use_Former smokeless tobacco use~Active', 'tobacco_use_Never', 'tobacco_use_Unknown', 'tobacco_use_Uses chewing tobacco~Active', 'tobacco_use_Uses chewing tobacco~Resolved', 'tobacco_use_null', 'person_id', 'age'],

    # BJC -> Merative
     "bjc": [config.paths.merative_identifier, 'std_gender_0', 'std_gender_1', 'std_gender_2', config.paths.merative_identifier,
     'std_insurance_type_DENTAL', 'std_insurance_type_MEDICAID', 'std_insurance_type_MEDICARE',
     'std_insurance_type_OTHER', 'std_insurance_type_OTHERPUBLIC', 'std_insurance_type_PRIVATE',
     'std_insurance_type_RESEARCH', 'std_insurance_type_SELFPAY', 'std_insurance_type_UNKNOWN',
     'std_insurance_type_null', config.paths.merative_identifier, 'std_race_101', 'std_race_203', 'std_race_462', 'std_race_613',
     'std_race_699', 'std_race_998', 'std_race_null', config.paths.merative_identifier, 'encounter_count_neurosurgery',
     config.paths.merative_identifier, 'encounter_count', config.paths.merative_identifier, 'bmi', config.paths.merative_identifier,
     'tobacco_use_tobacco_n', 'tobacco_use_tobacco_passive', 'tobacco_use_tobacco_passive_no',
     'tobacco_use_tobacco_quit', 'tobacco_use_tobacco_unknown', 'tobacco_use_tobacco_y', config.paths.merative_identifier, 'age']}

    col_order = {k: [x for x in v if (x != "person_id" and x != config.paths.merative_identifier)] for k, v in col_order.items()}
    col_order = {k: {k1: o1 for o1, k1 in enumerate(k1)} for k, k1 in col_order.items()}

    map = [
            ('gender_source_value_Female', 'std_gender_0'),
            ('gender_source_value_Male', 'std_gender_1'),
            ('gender_source_value_Unknown', 'std_gender_2'),
            (['race_source_value_American Indian or Alaska Native', 'race_source_value_Asian'], 'std_race_462'),
            ('race_source_value_Black or African American', 'std_race_203'),
            (['race_source_value_Other', 'race_source_value_Other Pacific Islander'], 'std_race_699'),
            (['race_source_value_Declined', 'race_source_value_Unknown', 'race_source_value_Unable to Answer'],
             'std_race_998'),
            ('race_source_value_White', ['std_race_101', 'std_race_613']),
            ('race_source_value_null', 'std_race_null'),
            ('encounter_count_neurosurgery'),
            ('encounter_count'),
            ('bmi'),
            (['tobacco_use_Chewing Nicotine-containing Substances Tobacco~Active', 'tobacco_use_Chews tobacco~Active',
              'tobacco_use_Current', 'tobacco_use_Uses chewing tobacco~Active'], 'tobacco_use_tobacco_y'),
            (['tobacco_use_Chewing Nicotine-containing Substances Tobacco~Resolved', 'tobacco_use_Former',
              'tobacco_use_Former smokeless tobacco use~Active', 'tobacco_use_Uses chewing tobacco~Resolved'],
             'tobacco_use_tobacco_quit'),
            ('tobacco_use_Never', 'tobacco_use_tobacco_n'),
            (['tobacco_use_Unknown', 'tobacco_use_null'], 'tobacco_use_tobacco_unknown'),
        ('payer_concept_name_Miscellaneous Program', ['std_insurance_type_DENTAL', 'std_insurance_type_RESEARCH',  'std_insurance_type_SELFPAY','std_insurance_type_OTHER',]),
        (['payer_concept_name_Medicaid','payer_concept_name_Medicaid Managed Care'], 'std_insurance_type_MEDICAID'),
         (['payer_concept_name_Medicare','payer_concept_name_Medicare Managed Care','payer_concept_name_Medicare supplemental policy (as second payer)',], 'std_insurance_type_MEDICARE'),
         (['payer_concept_name_Military Treatment Facility - TRICARE For Life (TFL)',  'payer_concept_name_DoD TRICARE Prime - Health Management Organization (HMO)', 'payer_concept_name_VA Civilian Health and Medical Program for the VA (CHAMPVA)',], 'std_insurance_type_OTHERPUBLIC'),
          (['payer_concept_name_Managed Care Health Management Organization (HMO)', 'payer_concept_name_Managed Care Preferred Provider Organization (PPO)', 'payer_concept_name_Private Health Insurance', 'payer_concept_name_Private Health Insurance - Indemnity', "payer_concept_name_Worker's Compensation"], 'std_insurance_type_PRIVATE', ),
         ('payer_concept_name_Managed Care, Unspecified', ['std_insurance_type_UNKNOWN','std_insurance_type_null',]),
         ('age')
        ]

    # Current column => original column => position in

    if config.sql.name == "merative" and config.get("cross_eval", False):
        current_col = 0
        dest_col = 1
        dest_sql = "bjc"
    elif config.sql.name == "bjc" and config.get("cross_eval", False):
        current_col = 1
        dest_col = 0
        dest_sql = "merative"
    else:
        return {}

    map_source_to_dest = {}
    for row in map:
        if isinstance(row, str):
            map_source_to_dest[row] = row
        else:
            if isinstance(row[current_col], str):
                map_source_to_dest[row[current_col]] = row[dest_col] if not isinstance(row[dest_col], list) else row[dest_col][0]
            elif isinstance(row[current_col], list):
                for source in row[current_col]:
                    map_source_to_dest[source] = row[dest_col] if not isinstance(row[dest_col], list) else row[dest_col][0]

    # Map the columns to order
    col_order_result = {k: col_order[dest_sql][v] for k, v in map_source_to_dest.items()}
    return col_order_result, len(col_order[dest_sql])


class CountBasedModelWrapper(nn.Module):
    def __init__(self, hidden_size=0, vocab_size=0, **kwargs):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.count_layer = nn.Linear(vocab_size, hidden_size)
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

    def forward(self, input_ids):
        # Count up tokens:
        counts = torch.bincount(input_ids.view(-1), minlength=self.vocab_size).float()
        hidden = self.count_layer(counts)
        ff_hidden = self.ff(hidden)
        return ff_hidden

class SimpleRNNModel(pl.LightningModule):
    def __init__(self, config: Any, tokens: List[str] = None):
        super().__init__()
        self.config = config
        with open(config.paths.omop_ontology, "rb") as f:
            self.ontology = pickle.load(f)

        self.token_map = {}
        tokens = ["EOS"]
        # Map the list of tokens to right vocabs, then add token maps.
        code_match_order = self.config.sql.export.code_match_order
        if not os.path.exists(config.paths.selected_vocab_map):
            for tlist in os.listdir(config.paths.selected_vocab):
                with open(os.path.join(config.paths.selected_vocab, tlist), "r") as f:
                    raw_tokens = [f"{tlist}/{line.strip()}" for line in f.readlines()]
                    if tlist not in code_match_order:
                        for token in raw_tokens:
                            parents = self.ontology.get_parents(token)
                            if len(parents) == 0:
                                continue
                            # Find the first parent with a valid code
                            for parent in parents:
                                if parent.split("/")[0] in code_match_order:
                                    tokens.append(parent)
                                    continue
                            # Find the first valid child.
                            new_codes = [x for x in self.ontology.get_children(next(iter(parents))) if
                                         x.split("/")[0] in code_match_order]
                            if len(new_codes) == 0:
                                continue
                            # Find the next child that is a descendant of the target vocab
                            tokens.append(new_codes[0])
                    else:
                        tokens.extend(raw_tokens)
            self.token_map = {token: idx for idx, token in enumerate(set(tokens))}
            with open(config.paths.selected_vocab_map, "wb") as f:
                pickle.dump(self.token_map, f)
        else:
            with open(config.paths.selected_vocab_map, "rb") as f:
                self.token_map = pickle.load(f)

        token_count = len(self.token_map)
        if "nn." in config.model.rnn_type:
            self.rnn = eval(f"{config.model.rnn_type}")(config.model.hidden_dim,
                                                              config.model.hidden_dim,
                                                              num_layers=config.model.num_layers,).to(self.device)
        elif "." not in config.model.rnn_type:
            self.rnn = eval(config.model.rnn_type)(**config.model.rnn_config, vocab_size=token_count).to(self.device)
        else:
            self.rnn_config = eval(config.model.rnn_config_name)(**config.model.rnn_config, vocab_size=token_count)
            self.rnn = eval(config.model.rnn_type)(self.rnn_config).to(self.device)
        self.head = nn.Linear(config.model.hidden_dim, 2).to(self.device)

        patient_characteristics = [x(config, None, None) for x in [
            DemographicsExtractor,
            HorizonEncounterCountExtractor, #ProviderTypeExtractor,
            HorizonProviderTypeExtractor, #EncounterCountExtractor,
            BMIExtractor,
            SubstanceExatractor,
            AgeAtDiagnosisExtractor
        ]]

        # During cross_eval the config retains the training sql name (so that
        # patient_characteristics_map returns the correct layer size), but we must
        # load characteristics from the *eval* dataset, whose columns are the opposite.
        eval_sql_name = self.config.sql.name
        if self.config.get("cross_eval", False):
            eval_sql_name = "bjc" if self.config.sql.name == "merative" else "merative"
        if eval_sql_name == "merative":
            included_characteristic_names = ["std_gender", "std_insurance_type", "std_race", "tobacco_use", "bmi", "age", "encounter_count_neurosurgery", "encounter_count"]
        elif eval_sql_name == "bjc":
            included_characteristic_names = ["age", "encounter_count", "encounter_count_neurosurgery", "gender_source_value", "race_source_value", "bmi", "tobacco_use", "payer_concept_name"]


        # Year of birth/ age
        # Gender
        # Insurance type (?)
        # Race
        # BMI
        # Smoking
        # Total number of clinical visits

        # Load each dataframe
        self.patient_characteristics = {}
        self.patient_id = self.config.sql.export.patient_id
        upper_days = config.horizon.upper.get("days", 0) + config.horizon.upper.get("weeks", 0) * 7
        for characteristic in patient_characteristics:
            if not os.path.exists(os.path.join(config.paths.characteristics, characteristic.parquet_filename())):
                continue
            df = polars.read_parquet(os.path.join(config.paths.characteristics, characteristic.parquet_filename()))
            metadata = characteristic.parquet_metadata()
            # Remap horizon-specific columns (e.g. encounter_count_180d) to their base names
            for col in df.columns:
                if col.endswith(f"_{upper_days}d"):
                    df = df.rename({col: col[: -len(f"_{upper_days}d")]})
            for name in df.columns:
                if name in included_characteristic_names:
                    if name not in metadata and f"{name}_{upper_days}d" not in characteristic.parquet_metadata():
                        continue
                    if metadata.get(name) == "categorical":
                        self.patient_characteristics[name] = df.select([self.patient_id, name]).to_dummies(name)
                    else:
                        self.patient_characteristics[name] = df.select([self.patient_id, name])

        if config.get("cross_eval", False):
            self.patient_characteristics_map, self.characteristics_len = patient_characteristics_map(config)
            num_characteristics = self.characteristics_len
        else:
            self.patient_characteristics_map, self.characteristics_len = None, None
            num_characteristics = sum([len(df.columns) - 1 for df in self.patient_characteristics.values()])

        # Make one-hot representations for each variable

        self.patient_characteristics_layer = nn.Sequential(
            nn.Linear(num_characteristics, config.model.hidden_dim),
            nn.LayerNorm(config.model.hidden_dim),
            nn.ReLU(),
        ).to(self.device)

        self.mixer = nn.Sequential(
            nn.Linear(config.model.hidden_dim * 2, config.model.hidden_dim),
            nn.ReLU(),
        ).to(self.device)

        self.token_filters = [
            RightCensorTokensFEMRFilter(config),
        ]
        self.valid_patients_filter = ValidPatientMEDSFilter(config, ontology=self.ontology)
        self.meds_filters = [
            self.valid_patients_filter
            # task(name)(config, ontology=self.ontology) for name in
            # self.config.filters.meds_filters
        ]

        self.epoch_count = 0
        self.class_count = np.zeros(2)

        self.class_ratio_base = np.array([len(self.valid_patients_filter.control_patients), len(self.valid_patients_filter.cohort_patients)])
        self.class_ratio = self.class_ratio_base / self.class_ratio_base.min()
        self.max_sample = self.config.model.get("max_sample", 1)
        self.class_sample_weight = self.class_ratio.copy()
        # Replace the maximal class with the max_sample
        if self.max_sample is not None:
            self.class_sample_weight[np.argmax(self.class_sample_weight)] = self.max_sample
        self.class_sample_weight = 1 / self.class_sample_weight

        self.loss = nn.CrossEntropyLoss(
            weight=torch.tensor(self.class_sample_weight).float().to(self.device)
        )
        self.characteristics_off = config.model.get("characteristics_off", False)


    def checkpoint_name(self):
        today = datetime.datetime.now().strftime("%Y-%m-%d")
        checkpoint_name = "_".join(
            [str(self.config.checkpoint_name_elements[i]) for i in range(len(self.config.checkpoint_name_elements)) if
             self.config.checkpoint_name_elements[i] is not None])
        nice_name = f"{checkpoint_name}_{today}".replace("/", "_")
        return nice_name

    def collate(self, batch):
        labels = batch[0]["label"]
        # Drop all events before the diagnosis + configured time
        for filter in self.meds_filters:
            batch = filter.filter(batch)
            if batch is None:
                return batch, labels

        columns = []

        if self.patient_characteristics_map is None:
            for characteristic in self.patient_characteristics.values():
                # Check there's a
                try:
                    columns.extend(characteristic.row(by_predicate=(polars.col(self.patient_id) == labels["subject_id"]))[1:])
                except NoRowsReturnedError:
                    columns.extend([0] * (len(characteristic.columns) - 1))
            columns = [try_float(x) for x in columns]
        else:
            columns = [0] * self.characteristics_len
            for characteristic in self.patient_characteristics.values():
                # Check there's a
                try:
                    pat_char = characteristic.row(by_predicate=(polars.col(self.patient_id) == labels["subject_id"]), named=True)
                    del pat_char[self.patient_id]
                    for name, value in pat_char.items():
                        if name in self.patient_characteristics_map:
                            columns[self.patient_characteristics_map[name]] = try_float(value)
                except NoRowsReturnedError:
                    pass


        patient_characteristics = torch.Tensor(columns)

        # Add the patient characteristics to the batch
        batch[0]["patient_characteristics"] = patient_characteristics
        tokens = []
        # for event in batch[0]["patient"]["events"]:
        #     for measurement in event["measurements"]:
        #         if measurement["code"] in self.token_map:
        #             tokens.append(self.token_map[measurement["code"]])
        for row in batch[0]["patient"].iter_rows(named=True):
            code = row["code"]
            if code in self.token_map:
                tokens.append(self.token_map[code])

        tokens.append(0)

        batch[0]["tokens"] = torch.tensor(tokens).long()
        #col_batch = to_cuda(batch, self.device)
        col_batch = batch

        labels["boolean_value"] = torch.tensor(labels["boolean_value"]).long().to(self.device)

        return col_batch, labels

    def forward(self, batch):
        #tokens = torch.nn.functional.pad(batch[0]["tokens"], (0, self.config.model.context_len - len(batch[0]["tokens"]))).to(self.device)
        tokens = batch[0]["tokens"].to(self.device)
        rnn_out = self.rnn(input_ids=tokens.unsqueeze(0))
        pat_chars = batch[0]["patient_characteristics"].to(self.device)
        if self.characteristics_off:
            pat_char = torch.zeros(self.config.model.hidden_dim).to(self.device)
        else:
            pat_char = self.patient_characteristics_layer(pat_chars)
        if isinstance(rnn_out, torch.Tensor):
            mixed_outputs = self.mixer(torch.cat([rnn_out, pat_char]))
        else:
            mixed_outputs = self.mixer(torch.cat([rnn_out.last_hidden_state[0, -1, :], pat_char]))
        logits = self.head(mixed_outputs)
        return logits

    def base_step(self, batch, batch_idx, stage):
        try:
            # Skip if we have too many of the current class
            inputs, labels = self.collate(batch)
            if inputs is None:
                return None

            if int(labels["boolean_value"]) == np.argmax(self.class_count):
                return None
            labels_sel = labels["boolean_value"]
            try:
                outputs = self.forward(inputs)
            except RuntimeError as e:
                print(f"CUDA error at batch {batch_idx}, {stage}")
                return None
            loss = self.loss(outputs, labels_sel)

            self.class_count[int(labels["boolean_value"])] += 1 * self.class_sample_weight[int(labels["boolean_value"])]

            self.log(f"{stage}/loss", loss,
                     on_step=True,
                     on_epoch=True,
                     prog_bar=True,
                     logger=True,
                     batch_size=self.config.model.batch_size)

            # Remove the inputs and outputs from the graph
            return loss
        except torch.cuda.OutOfMemoryError as e:
            logger = self.logger.experiment
            logger.error(f"Out of memory error at batch {batch_idx}")
            return None

    def training_step(self, batch, batch_idx):
        return self.base_step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        return self.base_step(batch, batch_idx, "val")

    def test_step(self, batch, batch_idx):
        return self.base_step(batch, batch_idx, "test")

    def predict_step(self, *args: Any, logits=True, embeddings=False, **kwargs: Any):
        # Skip if we have too many of the current class
        batch, = args
        inputs, labels = self.collate(batch)
        if inputs is None:
            return None

        labels_sel = labels["boolean_value"]
        outputs = self.forward(inputs)

        # Assume classification for now
        if logits:
            outputs = {"logits": outputs,
                       "representations": None}
        else:
            outputs = torch.argmax(outputs, dim=1)
        return outputs


    def configure_optimizers(self):
        return eval(self.config.model.optimizer.name)(
            self.parameters(),
            lr=self.config.model.optimizer.lr,
            betas=self.config.model.optimizer.betas,
            weight_decay=self.config.model.optimizer.weight_decay,
        )
