"""Cross-platform SSH + Tar streaming transport (works seamlessly on Windows, macOS, and Linux).

Why Tar-over-SSH instead of rsync?
1. Native Windows PowerShell lacks `rsync` or chokes on `C:` drive-letter colons.
2. In-memory tar building automatically normalizes CRLF -> LF on shell/Python/VASP text inputs
   so Hoffman2 UGE never fails with `/bin/bash^M: bad interpreter`.
3. Uploads/downloads entire job directories (including multi-image NEB `00..08` or SC subdirs)
   in ONE single compressed SSH stream.
"""

from __future__ import annotations

import io
import posixpath
import shlex
import subprocess
import tarfile
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from chatdft.config import ConnectionProfile

TEXT_EXTENSIONS = {
    ".sh",
    ".py",
    ".slurm",
    ".pbs",
    ".sge",
    ".yaml",
    ".yml",
    ".json",
    ".txt",
    ".csv",
    ".md",
    ".in",
    ".vasp",
    ".xyz",
    ".cif",
}
TEXT_FILENAMES = {
    "INCAR",
    "KPOINTS",
    "POSCAR",
    "CONTCAR",
    "MODECAR",
    "lobsterin",
    "labels",
    "job.sh",
    "ase.sh",
    "sub",
}


def _is_text_file(path: Path) -> bool:
    return path.name in TEXT_FILENAMES or path.suffix.lower() in TEXT_EXTENSIONS


class SSHTransport:
    """Executes remote commands and streams tar.gz archives over OpenSSH (with Paramiko fallback)."""

    def __init__(self, profile: ConnectionProfile, timeout: int = 60):
        self.profile = profile
        self.timeout = timeout

    def _ssh_base_cmd(self) -> List[str]:
        cmd = ["ssh"]
        cmd.extend(self.profile.ssh_options)
        cmd.extend(["-o", "ConnectTimeout=12"])
        if self.profile.port and self.profile.port != 22:
            cmd.extend(["-p", str(self.profile.port)])
        if self.profile.identity_file:
            key = str(Path(self.profile.identity_file).expanduser())
            cmd.extend(["-i", key])
        if self.profile.proxy_jump:
            cmd.extend(["-J", self.profile.proxy_jump])
        cmd.append(self.profile.ssh_target())
        return cmd

    def run(
        self,
        remote_cmd: str,
        *,
        stdin_bytes: Optional[bytes] = None,
        timeout: Optional[int] = None,
        check: bool = False,
    ) -> Tuple[int, bytes, bytes]:
        """Execute a bash command on the remote host and return (returncode, stdout_bytes, stderr_bytes)."""
        wrapped = f"bash -c {shlex.quote(remote_cmd)}"
        base = self._ssh_base_cmd()
        if stdin_bytes is None:
            base = [base[0], "-n", *base[1:]]
        cmd = base + [wrapped]
        try:
            proc = subprocess.run(
                cmd,
                input=stdin_bytes,
                stdin=subprocess.DEVNULL if stdin_bytes is None else None,
                capture_output=True,
                timeout=timeout or self.timeout,
                check=False,
            )
            if check and proc.returncode != 0:
                err_txt = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"Remote SSH command failed (exit {proc.returncode}): {err_txt}")
            return proc.returncode, proc.stdout, proc.stderr
        except FileNotFoundError:
            return self._run_paramiko(remote_cmd, stdin_bytes=stdin_bytes, timeout=timeout or self.timeout, check=check)

    def run_text(self, remote_cmd: str, *, timeout: Optional[int] = None, check: bool = False) -> Tuple[int, str, str]:
        rc, out, err = self.run(remote_cmd, timeout=timeout, check=check)
        return (
            rc,
            out.decode("utf-8", errors="replace"),
            err.decode("utf-8", errors="replace"),
        )

    def _run_paramiko(
        self,
        remote_cmd: str,
        *,
        stdin_bytes: Optional[bytes] = None,
        timeout: int = 60,
        check: bool = False,
    ) -> Tuple[int, bytes, bytes]:
        import paramiko

        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        connect_kw = {
            "hostname": self.profile.host,
            "port": self.profile.port or 22,
            "timeout": 12,
        }
        if self.profile.user:
            connect_kw["username"] = self.profile.user
        if self.profile.identity_file:
            connect_kw["key_filename"] = str(Path(self.profile.identity_file).expanduser())
        client.connect(**connect_kw)
        try:
            stdin, stdout, stderr = client.exec_command(f"bash -c {shlex.quote(remote_cmd)}", timeout=timeout)
            if stdin_bytes is not None:
                stdin.write(stdin_bytes)
                stdin.flush()
            stdin.channel.shutdown_write()
            out_b = stdout.read()
            err_b = stderr.read()
            rc = stdout.channel.recv_exit_status()
            if check and rc != 0:
                raise RuntimeError(f"Paramiko SSH failed (exit {rc}): {err_b.decode('utf-8', errors='replace')}")
            return rc, out_b, err_b
        finally:
            client.close()

    @staticmethod
    def build_tar_gz_bytes(local_dir: Path, exclude_names: Sequence[str] = ()) -> bytes:
        """Pack local_dir into an in-memory POSIX .tar.gz with CRLF->LF normalization and +x on .sh."""
        buf = io.BytesIO()
        excl = set(exclude_names)
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for item in sorted(local_dir.rglob("*")):
                if item.name in excl or any(p in excl for p in item.relative_to(local_dir).parts):
                    continue
                rel_posix = item.relative_to(local_dir).as_posix()
                if item.is_dir():
                    ti = tarfile.TarInfo(name=rel_posix)
                    ti.type = tarfile.DIRTYPE
                    ti.mode = 0o755
                    ti.mtime = int(time.time())
                    tf.addfile(ti)
                    continue
                raw = item.read_bytes()
                if _is_text_file(item) and b"\x00" not in raw[:4096]:
                    raw = raw.replace(b"\r\n", b"\n")
                ti = tarfile.TarInfo(name=rel_posix)
                ti.size = len(raw)
                ti.mtime = int(item.stat().st_mtime)
                ti.mode = 0o755 if item.suffix == ".sh" or item.name in ("job.sh", "ase.sh", "sub") else 0o644
                tf.addfile(ti, io.BytesIO(raw))
        return buf.getvalue()

    def upload_directory(self, local_dir: Path, remote_dir: str, exclude_names: Sequence[str] = ()) -> None:
        tar_bytes = self.build_tar_gz_bytes(local_dir, exclude_names=exclude_names)
        q_remote = shlex.quote(remote_dir)
        cmd = f"mkdir -p {q_remote} && tar -xzf - -C {q_remote}"
        self.run(cmd, stdin_bytes=tar_bytes, timeout=max(self.timeout, 180), check=True)

    def download_tar_stream(
        self,
        remote_dir: str,
        local_dir: Path,
        exclude_patterns: Sequence[str] = (),
        max_depth: Optional[int] = None,
    ) -> List[Path]:
        """Stream files from remote_dir to local_dir as a single compressed tar stream, skipping heavy scratch files."""
        local_dir.mkdir(parents=True, exist_ok=True)
        q_remote = shlex.quote(remote_dir)
        excl_flags = " ".join(f"--exclude={shlex.quote(pat)}" for pat in exclude_patterns)
        if max_depth is not None:
            remote_cmd = (
                f"test -d {q_remote} && cd {q_remote} && "
                f"find . -maxdepth {int(max_depth)} -type f | tar {excl_flags} -czf - -T -"
            )
        else:
            remote_cmd = f"test -d {q_remote} && cd {q_remote} && tar {excl_flags} -czf - ."

        rc, out_bytes, err_bytes = self.run(remote_cmd, timeout=max(self.timeout, 300), check=False)
        if rc != 0 or not out_bytes:
            return []

        extracted: List[Path] = []
        local_root_resolved = local_dir.resolve()
        with tarfile.open(fileobj=io.BytesIO(out_bytes), mode="r:gz") as tf:
            for member in tf.getmembers():
                rel_clean = posixpath.normpath(member.name).lstrip("./")
                if not rel_clean or rel_clean.startswith(".."):
                    continue
                target = (local_dir / rel_clean).resolve()
                if not str(target).startswith(str(local_root_resolved)):
                    continue
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        target.write_bytes(fobj.read())
                        extracted.append(target)
        return extracted
