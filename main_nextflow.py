# ==============================================================================
# Copyright (C) 2024-2026 Shipei Xing <sxing@fudan.edu.cn>
#
# Licensed under the Apache License 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at https://github.com/Philipbear/msbuddy/blob/main/LICENSE
# ==============================================================================
"""
File: main_nextflow.py
Author: Shipei Xing
Email: sxing@fudan.edu.cn
GitHub: Philipbear
Description: Main script for msbuddy on Nextflow.
"""

import argparse
import os
import pathlib
from typing import Optional, Sequence

import pandas as pd

from msbuddy.main import Msbuddy, MsbuddyConfig


def main(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description="msbuddy on Nextflow.")
    parser.add_argument('--input', '-input', type=str, default=None, help='Path to the input file.')
    parser.add_argument('-o', '--output', '-output', type=str, default='./msbuddy_output',
                        help='Output directory path. Default: ./msbuddy_output.')
    parser.add_argument('--data-dir', '-data_dir', type=str, default=None,
                        help='Directory for the msbuddy databases and model.')
    parser.add_argument('--common-db', '-common_db', type=str, default=None,
                        help='Common database filename relative to --data-dir, or an absolute file path.')
    parser.add_argument('--formula-db', '-formula_db', type=str, default=None,
                        help='Formula database filename relative to --data-dir, or an absolute file path.')
    parser.add_argument('--ml-model', '-ml_model', type=str, default=None,
                        help='ML model filename relative to --data-dir, or an absolute file path.')
    parser.add_argument('--ml-compatibility', '-ml_compatibility', type=str, default=None,
                        help='Optional compatibility model filename or absolute path.')
    parser.add_argument('--ms-instr', '-ms_instr', '-ms', type=str, default=None,
                        help='MS instrument type. Supported types: orbitrap, tof, fticr. qtof and timstof are aliases for tof.')
    parser.add_argument('--no-spectral', dest='use_spectral', action='store_false', default=True,
                        help='Use the established numerical rankers without the compact spectral encoder.')
    parser.add_argument('--ppm', '-ppm', type=int, choices=(0, 1), default=1,
                        help='Whether to use ppm for mass tolerance (1=ppm, 0=Da). Default: 1.')
    parser.add_argument('--ms1-tol', '-ms1_tol', type=float, default=5, help='MS1 tolerance. Default: 5.')
    parser.add_argument('--ms2-tol', '-ms2_tol', type=float, default=10, help='MS2 tolerance. Default: 10.')
    parser.add_argument('--halogen', '-halogen', '-hal', type=int, choices=(0, 1), default=1,
                        help='Allow F, Cl, Br and I by default (1). Use 0 only when prior knowledge rules out halogens.')
    parser.add_argument('--timeout-secs', '-timeout_secs', '-t', type=int, default=300,
                        help='Timeout in seconds. Default: 300.')
    parser.add_argument('--batch-size', '-batch_size', '-bs', type=int, default=5000,
                        help='Batch size. Default: 5000. A larger batch size needs more memory, but is faster.')
    parser.add_argument('--max-candidates', '-max_candidates', type=int, default=None,
                        help='Candidate budget before fragment assignment. Default: model recommendation.')
    parser.add_argument('--c-min', '-c_min', type=int, default=0, help='Minimum number of C atoms. Default: 0.')
    parser.add_argument('--c-max', '-c_max', type=int, default=150, help='Maximum number of C atoms. Default: 150.')
    parser.add_argument('--h-min', '-h_min', type=int, default=0, help='Minimum number of H atoms. Default: 0.')
    parser.add_argument('--h-max', '-h_max', type=int, default=300, help='Maximum number of H atoms. Default: 300.')
    parser.add_argument('--n-min', '-n_min', type=int, default=0, help='Minimum number of N atoms. Default: 0.')
    parser.add_argument('--n-max', '-n_max', type=int, default=30, help='Maximum number of N atoms. Default: 30.')
    parser.add_argument('--o-min', '-o_min', type=int, default=0, help='Minimum number of O atoms. Default: 0.')
    parser.add_argument('--o-max', '-o_max', type=int, default=50, help='Maximum number of O atoms. Default: 50.')
    parser.add_argument('--p-min', '-p_min', type=int, default=0, help='Minimum number of P atoms. Default: 0.')
    parser.add_argument('--p-max', '-p_max', type=int, default=10, help='Maximum number of P atoms. Default: 10.')
    parser.add_argument('--s-min', '-s_min', type=int, default=0, help='Minimum number of S atoms. Default: 0.')
    parser.add_argument('--s-max', '-s_max', type=int, default=15, help='Maximum number of S atoms. Default: 15.')
    parser.add_argument('--f-min', '-f_min', type=int, default=None, help='Minimum number of F atoms. Default: 0.')
    parser.add_argument('--f-max', '-f_max', type=int, default=None, help='Maximum number of F atoms. Default: 80.')
    parser.add_argument('--cl-min', '-cl_min', type=int, default=None, help='Minimum number of Cl atoms. Default: 0.')
    parser.add_argument('--cl-max', '-cl_max', type=int, default=None, help='Maximum number of Cl atoms. Default: 15.')
    parser.add_argument('--br-min', '-br_min', type=int, default=None, help='Minimum number of Br atoms. Default: 0.')
    parser.add_argument('--br-max', '-br_max', type=int, default=None, help='Maximum number of Br atoms. Default: 10.')
    parser.add_argument('--i-min', '-i_min', type=int, default=None, help='Minimum number of I atoms. Default: 0.')
    parser.add_argument('--i-max', '-i_max', type=int, default=None, help='Maximum number of I atoms. Default: 10.')
    parser.add_argument('--na-min', '-na_min', type=int, default=0, help='Minimum number of neutral Na atoms. Default: 0.')
    parser.add_argument('--na-max', '-na_max', type=int, default=0, help='Maximum number of neutral Na atoms. Default: 0.')
    parser.add_argument('--k-min', '-k_min', type=int, default=0, help='Minimum number of neutral K atoms. Default: 0.')
    parser.add_argument('--k-max', '-k_max', type=int, default=0, help='Maximum number of neutral K atoms. Default: 0.')
    parser.add_argument('--isotope-bin-mztol', '-isotope_bin_mztol', type=float, default=0.02,
                        help='m/z tolerance for isotope binning, used for MS1 isotope pattern, in Dalton. Default: 0.02.')
    parser.add_argument('--max-isotope-cnt', '-max_isotope_cnt', type=int, default=4,
                        help='Maximum isotope count, used for MS1 isotope pattern. Default: 4.')
    parser.add_argument('--rel-int-denoise-cutoff', '-rel_int_denoise_cutoff', type=float, default=0.01,
                        help='Relative intensity cutoff, used for MS2 denoise. Default: 0.01.')
    parser.add_argument('--top-n-per-50-da', '-top_n_per_50_da', type=int, default=6,
                        help='Top N peaks per 50 Da, used for MS2 denoise. Default: 6.')
    parser.add_argument('--parallel', '-parallel', '-p', type=int, choices=(0, 1), default=0,
                        help='Whether to use parallel computing (1=enabled, 0=disabled). Default: 0.')
    parser.add_argument('--n-cpu', '-n_cpu', type=int, default=1, help='Number of CPUs to use. Default: 1.')

    args = parser.parse_args(argv)

    ms_instr = None if args.ms_instr == 'None' else args.ms_instr

    data_files = {
        'common_db': args.common_db,
        'formula_db': args.formula_db,
        'ml_model': args.ml_model,
        'ml_compatibility': args.ml_compatibility,
    }
    data_files = {
        name: path for name, path in data_files.items() if path is not None
    } or None

    element_ranges = {
        'C': (args.c_min, args.c_max), 'H': (args.h_min, args.h_max),
        'N': (args.n_min, args.n_max), 'O': (args.o_min, args.o_max),
        'P': (args.p_min, args.p_max), 'S': (args.s_min, args.s_max),
        'Na': (args.na_min, args.na_max), 'K': (args.k_min, args.k_max),
    }
    halogen_defaults = {'F': (0, 80), 'Cl': (0, 15), 'Br': (0, 10), 'I': (0, 10)}
    halogen_args = {
        'F': (args.f_min, args.f_max),
        'Cl': (args.cl_min, args.cl_max),
        'Br': (args.br_min, args.br_max),
        'I': (args.i_min, args.i_max),
    }
    if args.halogen == 1:
        for elem, (lo, hi) in halogen_args.items():
            def_lo, def_hi = halogen_defaults[elem]
            element_ranges[elem] = (def_lo if lo is None else lo, def_hi if hi is None else hi)
    else:
        for elem, (lo, hi) in halogen_args.items():
            if lo is not None or hi is not None:
                resolved_lo = 0 if lo is None else lo
                resolved_hi = 0 if hi is None else hi
                if (resolved_lo, resolved_hi) != (0, 0):
                    parser.error(f'Cannot combine -hal 0 with nonzero {elem} bounds.')
                element_ranges[elem] = (resolved_lo, resolved_hi)

    # input path
    if args.input:
        input_path = pathlib.Path(args.input)
    else:
        raise ValueError('Please specify the input file.')

    # create a MsbuddyConfig object
    msb_config = MsbuddyConfig(
        ms_instr=ms_instr,
        ppm=(args.ppm == 1),
        ms1_tol=args.ms1_tol, ms2_tol=args.ms2_tol,
        halogen=(args.halogen == 1),
        parallel=(args.parallel == 1),
        n_cpu=args.n_cpu,
        timeout_secs=args.timeout_secs, batch_size=args.batch_size,
        element_ranges=element_ranges,
        isotope_bin_mztol=args.isotope_bin_mztol, max_isotope_cnt=args.max_isotope_cnt,
        rel_int_denoise_cutoff=args.rel_int_denoise_cutoff, top_n_per_50_da=args.top_n_per_50_da,
        data_dir=args.data_dir, data_files=data_files,
        max_candidates=args.max_candidates,
        use_spectral=args.use_spectral,
    )

    output_path = pathlib.Path(args.output)
    if not os.path.exists(output_path):
        output_path.mkdir(parents=True, exist_ok=True)

    # create a Msbuddy object
    engine = Msbuddy(msb_config)

    # load the input file
    if input_path.suffix.lower() == '.mgf':
        engine.load_mgf(args.input)
    elif input_path.suffix.lower() == '.csv':
        # Accept both the supplied headered templates and headerless USI lists.
        try:
            df = pd.read_csv(args.input, header=None, keep_default_na=False, encoding='utf-8-sig')
        except pd.errors.EmptyDataError as exc:
            raise ValueError('The USI CSV file is empty.') from exc
        if not df.empty and str(df.iloc[0, 0]).strip().lower() == 'usi':
            df = df.iloc[1:]
        if df.empty:
            raise ValueError('The USI CSV file contains no USIs.')
        # if df has >1 columns, treat the 2nd column as adduct strings
        if df.shape[1] > 1:
            engine.load_usi(df.iloc[:, 0].tolist(), df.iloc[:, 1].tolist())
        else:
            engine.load_usi(df.iloc[:, 0].tolist())
    else:
        raise ValueError('Please input a valid file.')

    # annotate formula
    engine.annotate_formula_cmd(output_path, write_details=True)

    print('Job finished.')


if __name__ == '__main__':
    main()
