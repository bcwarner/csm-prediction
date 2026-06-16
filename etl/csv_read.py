# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

# Small script to force quoting of all fields in a CSV for Postgres
import csv
import os
import sys
import argparse

if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--input", type=str, help="Input file")

    args = args.parse_args()
    input_file = args.input
    with open(input_file, "r") as f:
        reader = csv.reader(f, delimiter=",", quotechar='"', escapechar="\\", quoting=csv.QUOTE_MINIMAL)
        headers = next(reader)
        with os.fdopen(sys.stdout.fileno(), "w") as stdout:
            writer = csv.writer(stdout, quoting=csv.QUOTE_ALL, escapechar="\\", quotechar='"', delimiter=",")
            readlines = 0
            for n, row in enumerate(reader):
                writer.writerow([n] + row)