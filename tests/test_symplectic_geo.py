"""Automated unit tests for Track V (ARR-2026-3QE5CNAMRJ8TCSBT)."""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from verify_all import verify_all


@pytest.fixture(scope="module")
def results() -> dict:
    return verify_all()


def test_theorem_2_1_modified_hamiltonian_and_envelopes(results: dict) -> None:
    res = results["theorem_2_1"]
    assert res["n_checks"] == 75
    assert res["max_ikdk_drift"] < 1e-12
    assert res["max_idkd_drift"] < 1e-12
    assert res["max_ise_drift"] < 1e-12
    assert res["max_modH_flow_err"] < 1e-11
    assert res["max_kdk_env_viol"] == 0.0
    assert res["max_se_env_viol"] == 0.0
    assert res["max_ee_id_err"] < 1e-11
    assert res["max_im_H_drift"] < 1e-12
    assert res["max_phase_viol"] == 0.0


def test_theorem_3_1_symmetric_splitting_metrics(results: dict) -> None:
    res = results["theorem_3_1"]
    assert res["n_checks"] == 60
    assert res["max_diag_sym_err"] < 1e-13
    assert res["max_G_inv_err"] < 1e-13
    assert res["max_split_env_viol"] == 0.0


def test_theorem_4_1_nonlinear_peano_kernel_defects(results: dict) -> None:
    res = results["theorem_4_1"]
    assert res["n_checks"] == 60
    assert res["max_kdk_peano_err"] < 1e-12
    assert res["max_im_peano_err"] < 1e-12
    assert res["max_kdk_m3_viol"] == 0.0
    assert res["max_im_m3_viol"] == 0.0
    assert res["max_cubic_ratio_err"] < 1e-13


def test_theorem_5_1_conformal_splitting_and_dissipation(results: dict) -> None:
    res = results["theorem_5_1"]
    assert res["n_checks"] == 60
    assert res["max_conf_det_err"] < 1e-14
    assert res["max_conf_under_mod_err"] < 1e-13
    assert res["max_conf_opt_viol"] < 1e-6
    assert res["max_conf_diss_err"] < 1e-12
