"""Regression tests for canonical Stage-0 adduct matching, main_nextflow.py CLI parity, and mz_upper gating."""

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

import main_nextflow
from msbuddy import MetaFeature, Msbuddy, MsbuddyConfig, Spectrum
from msbuddy._fast_db import MASS_E
from msbuddy._v2_engine import (
    AUTO_ADDUCTS_NEG,
    AUTO_ADDUCTS_POS,
    _compute_s0_adduct_logprob,
)
from msbuddy.base import Adduct, Formula

DATA_DIR = Path(__file__).resolve().parents[1] / 'msbuddy' / 'data'
HAS_V21_BUNDLE = (
    (DATA_DIR / 'ml_v2.1.0.joblib').is_file()
    and (DATA_DIR / 'formula_db_v1.0.msbdb').is_file()
    and (DATA_DIR / 'common_db_v1.0.msbdb').is_file()
)


class CanonicalS0AdductLogprobTests(unittest.TestCase):
    def test_canonical_classes_match_exact_log_softmax_index(self):
        adl = np.linspace(-1.2, 2.1, len(AUTO_ADDUCTS_POS) + len(AUTO_ADDUCTS_NEG), dtype=np.float32)
        n_pos = len(AUTO_ADDUCTS_POS)
        pos_lp = adl[:n_pos].astype(np.float64) - logsumexp(adl[:n_pos].astype(np.float64))
        neg_lp = adl[n_pos:].astype(np.float64) - logsumexp(adl[n_pos:].astype(np.float64))

        for idx, text in enumerate(AUTO_ADDUCTS_POS):
            got = _compute_s0_adduct_logprob(adl, Adduct(text, True, report_invalid=True))
            self.assertAlmostEqual(got, float(pos_lp[idx]), places=12)
        for idx, text in enumerate(AUTO_ADDUCTS_NEG):
            got = _compute_s0_adduct_logprob(adl, Adduct(text, False, report_invalid=True))
            self.assertAlmostEqual(got, float(neg_lp[idx]), places=12)

    def test_synonym_spellings_resolve_identically_to_canonical(self):
        adl = np.linspace(-1.0, 2.3, 12, dtype=np.float32)
        synonym_groups = [
            (True, ('[M-H2O+H]+', '[M+H-H2O]+')),
            (True, ('[M+NH4]+', '[M+NH3+H]+')),
            (False, ('[M+CH2O2-H]-', '[M+FA-H]-', '[M+HCOOH-H]-', '[M+HCOO]-')),
            (False, ('[M+C2H4O2-H]-', '[M+HAc-H]-', '[M+CH3COOH-H]-', '[M+CH3COO]-')),
        ]
        for pos, spellings in synonym_groups:
            expected = _compute_s0_adduct_logprob(adl, Adduct(spellings[0], pos, report_invalid=True))
            self.assertLess(expected, 0.0)
            for alt in spellings[1:]:
                with self.subTest(adduct=alt):
                    got = _compute_s0_adduct_logprob(adl, Adduct(alt, pos, report_invalid=True))
                    self.assertEqual(got, expected)

    def test_out_of_head_and_none_return_zero(self):
        adl = np.linspace(-1.0, 2.3, 12, dtype=np.float32)
        self.assertEqual(_compute_s0_adduct_logprob(None, Adduct('[M+H]+', True, report_invalid=True)), 0.0)
        for pos, text in (
            (False, '[M-H2O-H]-'),
            (False, '[M+Br]-'),
            (True, '[M+2H]2+'),
            (False, '[M-2H]2-'),
        ):
            with self.subTest(adduct=text):
                self.assertEqual(_compute_s0_adduct_logprob(adl, Adduct(text, pos, report_invalid=True)), 0.0)

    @unittest.skipUnless(HAS_V21_BUNDLE, 'Local v2.1.0 model/DB files not present')
    def test_e2e_bit_exact_parity_across_adduct_synonyms(self):
        f_glu = Formula.from_string('C6H12O6', 0)
        buddy = Msbuddy(MsbuddyConfig(ms_instr='orbitrap', parallel=False))

        synonym_groups = [
            (True, ('[M-H2O+H]+', '[M+H-H2O]+')),
            (True, ('[M+NH4]+', '[M+NH3+H]+')),
            (False, ('[M+CH2O2-H]-', '[M+FA-H]-', '[M+HCOOH-H]-', '[M+HCOO]-')),
            (False, ('[M+C2H4O2-H]-', '[M+HAc-H]-', '[M+CH3COOH-H]-', '[M+CH3COO]-')),
        ]
        for pos, group in synonym_groups:
            baseline = None
            for ad_str in group:
                ion = Adduct(ad_str, pos, report_invalid=True)
                mz = (f_glu.mass * ion.m + ion.net_formula.mass - ion.charge * MASS_E) / abs(ion.charge)
                ms2 = (
                    Spectrum(np.array([85.0284, 127.0390, 145.0495]), np.array([40.0, 70.0, 100.0]))
                    if pos else
                    Spectrum(np.array([59.0139, 89.0244, 119.0350]), np.array([50.0, 100.0, 60.0]))
                )
                mf = MetaFeature('glu', mz, 1 if pos else -1, adduct=ad_str, ms2=ms2)
                buddy.data = None
                buddy.add_data([mf])
                buddy.annotate_formula()
                top1 = mf.candidate_formula_list[0]
                sig = (str(top1.formula), top1.normed_estimated_prob, top1.estimated_prob)
                if baseline is None:
                    baseline = sig
                else:
                    with self.subTest(canonical=group[0], synonym=ad_str):
                        self.assertEqual(sig, baseline)


class NextflowWrapperTests(unittest.TestCase):
    def _run_mocked_nextflow(self, argv):
        captured = {}

        class DummyEngine:
            def __init__(self, config):
                captured['config'] = config

            def load_mgf(self, path):
                captured['mgf'] = path

            def load_usi(self, usi_list, adduct_list=None):
                captured['usi_list'] = list(usi_list)
                captured['adduct_list'] = None if adduct_list is None else list(adduct_list)

            def annotate_formula_cmd(self, output_path, write_details=True):
                captured['output_path'] = Path(output_path)
                captured['write_details'] = write_details

        with patch.object(main_nextflow, 'Msbuddy', DummyEngine):
            main_nextflow.main(argv)
        return captured

    def test_rejects_conflicting_hal0_and_nonzero_halogen_bounds(self):
        for bad_flags in (
            ['-input', 'in.mgf', '-hal', '0', '-f_max', '5'],
            ['-input', 'in.mgf', '-halogen', '0', '--cl-min', '1'],
            ['-input', 'in.mgf', '-hal', '0', '-br_max', '2'],
            ['-input', 'in.mgf', '-hal', '0', '-i_max', '1'],
        ):
            with self.subTest(argv=bad_flags), self.assertRaises(SystemExit) as cm:
                with patch('sys.stderr', new_callable=io.StringIO):
                    self._run_mocked_nextflow(bad_flags)
            self.assertEqual(cm.exception.code, 2)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / 'out'
            cap = self._run_mocked_nextflow(['-input', 'in.mgf', '-hal', '0', '-f_max', '0', '-output', str(out_dir)])
            self.assertEqual(cap['config'].db_mode, 0)
            self.assertEqual(cap['config'].element_ranges['F'], (0, 0))

    def test_headerless_and_headered_usi_csv_parsing(self):
        u1 = 'mzspec:GNPS:TASK-1:spectrum:1'
        u2 = 'mzspec:GNPS:TASK-1:spectrum:2'
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            out_dir = td_path / 'out'

            # 1-column headerless with UTF-8 BOM (must NOT drop row 1)
            f_nohdr = td_path / 'no_header.csv'
            f_nohdr.write_text(f'{u1}\n{u2}\n', encoding='utf-8-sig')
            cap = self._run_mocked_nextflow(['-input', str(f_nohdr), '-output', str(out_dir)])
            self.assertEqual(cap['usi_list'], [u1, u2])
            self.assertIsNone(cap['adduct_list'])

            # 2-column headerless with adducts (must NOT drop row 1)
            f_nohdr2 = td_path / 'no_header_adduct.csv'
            f_nohdr2.write_text(f'{u1},[M+H]+\n{u2},[M+Na]+\n', encoding='utf-8')
            cap2 = self._run_mocked_nextflow(['-input', str(f_nohdr2), '-output', str(out_dir)])
            self.assertEqual(cap2['usi_list'], [u1, u2])
            self.assertEqual(cap2['adduct_list'], ['[M+H]+', '[M+Na]+'])

            # Headered 2-column CSV (strips 'usi' header cleanly)
            f_hdr = td_path / 'with_header.csv'
            f_hdr.write_text(f'USI,adduct\n{u1},[M+H]+\n{u2},[M-H]-\n', encoding='utf-8-sig')
            cap3 = self._run_mocked_nextflow(['-input', str(f_hdr), '-output', str(out_dir)])
            self.assertEqual(cap3['usi_list'], [u1, u2])
            self.assertEqual(cap3['adduct_list'], ['[M+H]+', '[M-H]-'])

            # Empty and header-only CSVs raise ValueError
            f_empty = td_path / 'empty.csv'
            f_empty.write_text('', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'empty'):
                self._run_mocked_nextflow(['-input', str(f_empty), '-output', str(out_dir)])

            f_hdr_only = td_path / 'hdr_only.csv'
            f_hdr_only.write_text('usi\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'no USIs'):
                self._run_mocked_nextflow(['-input', str(f_hdr_only), '-output', str(out_dir)])

    def test_new_cli_flags_and_uncapped_ncpu_and_nested_output(self):
        with tempfile.TemporaryDirectory() as td:
            nested_out = Path(td) / 'nested' / 'run_out'
            data_dir = Path(td) / 'custom_data'
            with patch.object(main_nextflow, 'MsbuddyConfig', wraps=MsbuddyConfig) as cfg_spy:
                cap = self._run_mocked_nextflow([
                    '--input', 'sample.mgf',
                    '--output', str(nested_out),
                    '--ms-instr', 'orbitrap',
                    '--na-min', '0', '--na-max', '2',
                    '--k-min', '0', '--k-max', '1',
                    '--max-candidates', '120',
                    '--no-spectral',
                    '--data-dir', str(data_dir),
                    '--parallel', '1',
                    '--n-cpu', '16',
                ])
            cfg = cap['config']
            self.assertEqual(cfg_spy.call_args.kwargs['n_cpu'], 16)
            self.assertEqual(cfg.element_ranges['Na'], (0, 2))
            self.assertEqual(cfg.element_ranges['K'], (0, 1))
            self.assertEqual(cfg.max_candidates, 120)
            self.assertFalse(cfg.use_spectral)
            self.assertEqual(cfg.data_dir, data_dir)
            self.assertTrue(cfg.parallel)
            self.assertEqual(cap['output_path'], nested_out)
            self.assertTrue(nested_out.is_dir())


class MainMzUpperGatingTests(unittest.TestCase):
    def test_mz_upper_respects_use_spectral_flag(self):
        for use_spectral, expected_upper, expected_ids in (
            (True, 5000, ['low_ok', 'mid_ok']),
            (False, 1500, ['low_ok']),
        ):
            with self.subTest(use_spectral=use_spectral):
                buddy = Msbuddy(MsbuddyConfig(ms_instr='orbitrap', parallel=False, use_spectral=use_spectral))
                buddy._dependencies['model_v2_loaded'] = True
                buddy.data = [
                    MetaFeature('low_ok', 200.0, 1),
                    MetaFeature('mid_ok', 1600.0, 1),
                    MetaFeature('too_high', 5000.0, 1),
                ]
                buf = io.StringIO()
                with patch('msbuddy.main.tqdm.write', side_effect=lambda s: buf.write(s + '\n')):
                    buddy._annotate_formula_prepare()
                self.assertEqual([mf.identifier for mf in buddy.data], expected_ids)
                self.assertIn(f'>= {expected_upper} are removed.', buf.getvalue())


if __name__ == '__main__':
    unittest.main()
