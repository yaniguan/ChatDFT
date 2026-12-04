"""Tests for `chatdft` CLI subcommands and FastAPI REST server."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from chatdft.cli import main as cli_main
from server.main import app


def test_cli_connect_mol_slab_advise(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CHATDFT_CONNECTIONS", str(Path(__file__).resolve().parent.parent / "configs" / "connections.yaml"))
    monkeypatch.setenv("CHATDFT_PROJECTS_ROOT", str(tmp_path / "projects"))
    assert cli_main(["connect", "list"]) == 0
    assert cli_main(["--project", "cli_test", "--connection", "local", "mol", "H2", "CO"]) == 0
    assert cli_main(["--project", "cli_test", "--connection", "local", "slab", "Pt", "--facet", "111"]) == 0
    assert cli_main(["--project", "cli_test", "advise"]) == 0


def test_fastapi_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CHATDFT_PROJECTS_ROOT", str(tmp_path / "api_projects"))
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["ok"] is True
    assert "hoffman2" in r_health.json()["connections"]

    r_conns = client.get("/api/connections")
    assert r_conns.status_code == 200

    r_mol = client.post(
        "/api/workflows/molecules",
        json={"project": "api_proj", "connection": "local", "species": ["N2"], "submit": False},
    )
    assert r_mol.status_code == 200
    assert r_mol.json()["jobs"][0]["formula"] == "N2"

    r_che = client.post(
        "/api/postprocess/che",
        json={
            "states": [
                {"label": "* + H+", "g0_eV": 0.0, "n_h_consumed": 0},
                {"label": "*H", "g0_eV": -0.09, "n_h_consumed": 1},
                {"label": "* + 1/2 H2", "g0_eV": 0.0, "n_h_consumed": 1},
            ],
            "u_rhe_V": 0.0,
        },
    )
    assert r_che.status_code == 200
    assert r_che.json()["max_step_delta_G_eV"] == 0.09
