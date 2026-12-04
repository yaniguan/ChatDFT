"""Tests for Connection Hub (UCLA Hoffman2 UGE, SLURM, Cloud, K8s) & CRLF-safe Tar transport."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import yaml

from chatdft.backends.k8s import K8sBackend
from chatdft.backends.ssh_transport import SSHTransport
from chatdft.config import ConnectionManager


def test_default_hoffman2_slurm_gpu_and_legacy_uge_profiles() -> None:
    cm = ConnectionManager()

    # 1. Default `hoffman2` profile -> UCLA Hoffman2 OARC SLURM CPU
    prof = cm.get_profile("hoffman2")
    assert prof.type == "cluster"
    assert prof.scheduler == "slurm"
    assert prof.host == "hoffman2.oarc.ucla.edu"
    assert prof.user == "yaniguan"
    assert prof.account == "pi_sautet"

    slurm_cpu = cm.get_backend("hoffman2").render_job_script(
        job_name="pt111_co", run_commands=["python ase_run.py"], ntasks=24
    )
    assert "#SBATCH --account=pi_sautet" in slurm_cpu
    assert "#SBATCH --partition=pi_shared" in slurm_cpu
    assert "#SBATCH --qos=pi_shared24" in slurm_cpu
    assert "VASP_PP_PATH" in slurm_cpu
    assert "vasp_std_vtst_sol" in slurm_cpu
    assert "_chatdft_exit.json" in slurm_cpu
    assert "#$ -cwd" not in slurm_cpu

    # 2. `hoffman2-gpu` & `hoffman2-highp-gpu` -> SLURM GPU profiles with --gres=gpu:1
    gpu_sh = cm.get_backend("hoffman2-gpu").render_job_script(
        job_name="qwen_lora_gpu", run_commands=["python train_qwen_intent_lora_gpu.py"]
    )
    assert "#SBATCH --gres=gpu:1" in gpu_sh
    assert "#SBATCH --cpus-per-task=8" in gpu_sh
    assert "#SBATCH --mem=64G" in gpu_sh
    assert "#SBATCH --constraint=" in gpu_sh

    highp_sh = cm.get_backend("hoffman2-highp-gpu").render_job_script(
        job_name="sautet_l40s", run_commands=["nvidia-smi"]
    )
    assert "#SBATCH --partition=pi_sautet" in highp_sh
    assert "#SBATCH --qos=highp" in highp_sh
    assert "#SBATCH --gres=gpu:1" in highp_sh

    # 3. `hoffman2-uge` -> Legacy UCLA Hoffman2 UGE (qsub/qstat)
    uge_prof = cm.get_profile("hoffman2-uge")
    assert uge_prof.scheduler == "uge"
    assert uge_prof.host == "hoffman2.idre.ucla.edu"
    uge_sh = cm.get_backend("hoffman2-uge").render_job_script(
        job_name="pt111_co", run_commands=["python ase_run.py"], ntasks=32
    )
    assert "#$ -cwd" in uge_sh
    assert "#$ -pe dc* 32" in uge_sh
    assert "h_data=4G,h_vmem=16G,h_rt=24:00:00" in uge_sh
    assert "module add intel/17.0.7" in uge_sh
    assert "#SBATCH" not in uge_sh


def test_import_cluster_cloud_k8s_configs_and_k8s_manifest(tmp_path: Path) -> None:
    cfg_file = tmp_path / "connections.yaml"
    cm = ConnectionManager(cfg_file)

    imported = cm.import_config_text(
        """
my-slurm:
  type: cluster
  scheduler: slurm
  host: perlmutter.nersc.gov
  user: yaniguan
  account: m1234
  partition: regular
  ntasks: 64
my-cloud:
  type: cloud
  host: 10.0.0.5
  user: ubuntu
  container_runtime: docker
  container_image: vasp-runner:latest
my-k8s:
  type: k8s
  namespace: catalysis
  image: ghcr.io/yaniguan/vasp:6.4
  pvc_name: scratch-pvc
  gpu_limit: "1"
"""
    )
    assert set(imported) == {"my-slurm", "my-cloud", "my-k8s"}

    slurm_sh = cm.get_backend("my-slurm").render_job_script(job_name="neb_test", run_commands=["srun vasp_std"])
    assert "#SBATCH --account=m1234" in slurm_sh
    assert "#SBATCH --ntasks=64" in slurm_sh

    cloud_sh = cm.get_backend("my-cloud").render_job_script(job_name="cloud_opt", run_commands=["python run.py"])
    assert "docker run --rm" in cloud_sh

    job_dir = tmp_path / "k8s_job"
    job_dir.mkdir()
    (job_dir / "POSCAR").write_text("H2\n", encoding="utf-8")
    (job_dir / "job.sh").write_text("#!/bin/bash\necho ok\r\n", encoding="utf-8")
    k8s_backend = cm.get_backend("my-k8s")
    assert isinstance(k8s_backend, K8sBackend)
    manifest_str = k8s_backend.build_manifests("dft-h2-test", job_dir, "proj/h2")
    docs = list(yaml.safe_load_all(manifest_str))
    assert len(docs) == 2
    assert docs[0]["kind"] == "ConfigMap"
    assert docs[1]["kind"] == "Job"
    assert docs[1]["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == "1"


def test_tar_builder_normalizes_windows_crlf_to_lf(tmp_path: Path) -> None:
    d = tmp_path / "win_job"
    d.mkdir()
    (d / "job.sh").write_bytes(b"#!/bin/bash -f\r\n#$ -cwd\r\npython run.py\r\n")
    (d / "INCAR").write_bytes(b"ENCUT = 400\r\nISMEAR = 2\r\n")

    tar_bytes = SSHTransport.build_tar_gz_bytes(d)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        sh_content = tf.extractfile("job.sh").read()
        incar_content = tf.extractfile("INCAR").read()
        assert b"\r\n" not in sh_content
        assert b"\r\n" not in incar_content
        assert tf.getmember("job.sh").mode == 0o755
