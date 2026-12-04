"""Battle-tested ASE & raw-VASP Python/Shell calculation script generators for Hoffman2 & clusters."""

from __future__ import annotations

import pprint
from typing import Any, Dict, Sequence


def render_ase_single_script(vasp_kwargs: Dict[str, Any], *, use_vasp2: bool = True, read_nelect_pickle: bool = False) -> str:
    """Render clean ASE VASP runner (supports Vasp2 `vasp.out` + `nelect.pickle` for Surface Charging)."""
    kw_repr = pprint.pformat(vasp_kwargs, width=96, sort_dicts=False)
    calc_cls = "Vasp2" if use_vasp2 else "Vasp"
    nelect_block = ""
    if read_nelect_pickle:
        nelect_block = """
try:
    with open("nelect.pickle", "rb") as _pf:
        _nelect_upd = pickle.load(_pf)
except Exception:
    _nelect_upd = {}
vasp_kwargs.update(_nelect_upd)
"""
    txt_arg = "vasp_kwargs.setdefault('txt', 'vasp.out')\n" if use_vasp2 else ""
    return f"""#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pickle
import ase.io
from ase.calculators.vasp import {calc_cls}

if os.path.isfile("POSCAR") and os.path.getsize("POSCAR") > 10:
    atoms = ase.io.read("POSCAR")
elif os.path.isfile("CONTCAR") and os.path.getsize("CONTCAR") > 10:
    atoms = ase.io.read("CONTCAR")
else:
    atoms = ase.io.read("init.traj")

vasp_kwargs = {kw_repr}
{nelect_block}{txt_arg}calc = {calc_cls}(**vasp_kwargs)
atoms.calc = calc
energy = atoms.get_potential_energy()
print(f"FINAL_ENERGY_EV={{energy:.6f}}")
"""


def render_mol_opt_freq_script(
    opt_kwargs: Dict[str, Any],
    freq_kwargs: Dict[str, Any],
    *,
    geometry: str = "nonlinear",
    symmetrynumber: int = 1,
    spin: float = 0.0,
    temperature_K: float = 298.15,
    pressure_Pa: float = 101325.0,
) -> str:
    """Chained 2-stage Gas Optimization -> Frequency -> IdealGasThermo G(T,P) runner."""
    opt_repr = pprint.pformat(opt_kwargs, width=96, sort_dicts=False)
    freq_repr = pprint.pformat(freq_kwargs, width=96, sort_dicts=False)
    return f"""#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import os
import re
import shutil
import ase.io
from ase.calculators.vasp import Vasp2
from ase.thermochemistry import IdealGasThermo

root = os.path.abspath(".")
atoms = ase.io.read(os.path.join(root, "POSCAR"))

# Stage 1: Gas-phase geometry optimization
opt_dir = os.path.join(root, "01_opt")
os.makedirs(opt_dir, exist_ok=True)
shutil.copy2(os.path.join(root, "POSCAR"), os.path.join(opt_dir, "POSCAR"))
os.chdir(opt_dir)
opt_kw = {opt_repr}
opt_kw.setdefault("txt", "vasp.out")
atoms_opt = ase.io.read("POSCAR")
atoms_opt.calc = Vasp2(**opt_kw)
e_dft = float(atoms_opt.get_potential_energy())

shutil.copy2("CONTCAR", os.path.join(root, "CONTCAR"))
shutil.copy2("OUTCAR", os.path.join(root, "OUTCAR"))
shutil.copy2("OSZICAR", os.path.join(root, "OSZICAR"))

# Stage 2: Finite-difference vibrational frequencies on relaxed CONTCAR
freq_dir = os.path.join(root, "02_freq")
os.makedirs(freq_dir, exist_ok=True)
shutil.copy2("CONTCAR", os.path.join(freq_dir, "POSCAR"))
os.chdir(freq_dir)
freq_kw = {freq_repr}
freq_kw.setdefault("txt", "vasp.out")
atoms_freq = ase.io.read("POSCAR")
atoms_freq.calc = Vasp2(**freq_kw)
atoms_freq.get_potential_energy()

# Parse vibrational modes from 02_freq/OUTCAR
re_real = re.compile(r"^\\s*\\d+\\s+f\\s*=\\s*[\\d.]+\\s*THz\\s+[\\d.]+\\s*2PiTHz\\s+([\\d.]+)\\s*cm-1\\s+([\\d.]+)\\s*meV")
re_imag = re.compile(r"^\\s*\\d+\\s+f/i=\\s*[\\d.]+\\s*THz\\s+[\\d.]+\\s*2PiTHz\\s+([\\d.]+)\\s*cm-1\\s+([\\d.]+)\\s*meV")
real_meV, real_cm1, imag_cm1 = [], [], []
with open("OUTCAR", "r", errors="ignore") as fh:
    for line in fh:
        mr = re_real.match(line)
        if mr:
            real_cm1.append(float(mr.group(1)))
            real_meV.append(float(mr.group(2)))
        mi = re_imag.match(line)
        if mi:
            imag_cm1.append(float(mi.group(1)))

geometry = {geometry!r}
n_atoms = len(atoms_freq)
if geometry == "monatomic" or n_atoms == 1:
    vib_eV = []
else:
    n_expected = 3 * n_atoms - (5 if geometry == "linear" else 6)
    # Keep highest n_expected real modes (drop 5/6 near-zero translational/rotational modes)
    sorted_eV = sorted([m * 1e-3 for m in real_meV], reverse=True)
    vib_eV = sorted_eV[:max(0, n_expected)]
    # Clamp any residual ultra-soft mode (< 12 cm^-1 ~ 0.0015 eV) to avoid log divergence
    vib_eV = [max(v, 0.0015) for v in vib_eV]

os.chdir(root)
atoms_relaxed = ase.io.read("CONTCAR")
atoms_relaxed.set_pbc(False)
thermo = IdealGasThermo(
    vib_energies=vib_eV,
    potentialenergy=e_dft,
    atoms=atoms_relaxed,
    geometry="monatomic" if n_atoms == 1 else geometry,
    symmetrynumber={int(symmetrynumber)},
    spin={float(spin)},
)
T = {float(temperature_K)}
P = {float(pressure_Pa)}
zpe = float(thermo.get_ZPE_correction()) if vib_eV else 0.0
enthalpy = float(thermo.get_enthalpy(temperature=T, verbose=False))
entropy = float(thermo.get_entropy(temperature=T, pressure=P, verbose=False))
gibbs = float(thermo.get_gibbs_energy(temperature=T, pressure=P, verbose=False))

summary = {{
    "formula": atoms_relaxed.get_chemical_formula(),
    "geometry": geometry,
    "symmetrynumber": {int(symmetrynumber)},
    "spin": {float(spin)},
    "temperature_K": T,
    "pressure_Pa": P,
    "energy_dft_eV": round(e_dft, 6),
    "zpe_eV": round(zpe, 6),
    "enthalpy_eV": round(enthalpy, 6),
    "ts_eV": round(T * entropy, 6),
    "gibbs_eV": round(gibbs, 6),
    "real_frequencies_cm1": real_cm1,
    "imag_frequencies_cm1": imag_cm1,
}}
with open("thermo.json", "w") as out_f:
    json.dump(summary, out_f, indent=2)
print("THERMO_JSON:" + json.dumps(summary))
"""


def render_dos_two_step_script(scf_kwargs: Dict[str, Any], nscf_kwargs: Dict[str, Any]) -> str:
    """Chained 2-step SCF (LWAVE+LCHARG=True) -> Non-SCF PDOS (ICHARG=11) runner."""
    scf_repr = pprint.pformat(scf_kwargs, width=96, sort_dicts=False)
    nscf_repr = pprint.pformat(nscf_kwargs, width=96, sort_dicts=False)
    return f"""#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import shutil
import ase.io
from ase.calculators.vasp import Vasp2

root = os.path.abspath(".")
scf_dir = os.path.join(root, "01_scf")
nscf_dir = os.path.join(root, "02_nscf")
os.makedirs(scf_dir, exist_ok=True)
os.makedirs(nscf_dir, exist_ok=True)

shutil.copy2(os.path.join(root, "POSCAR"), os.path.join(scf_dir, "POSCAR"))
os.chdir(scf_dir)
atoms = ase.io.read("POSCAR")
scf_kw = {scf_repr}
scf_kw.setdefault("txt", "vasp.out")
atoms.calc = Vasp2(**scf_kw)
atoms.get_potential_energy()

for fname in ("POSCAR", "CHGCAR", "WAVECAR"):
    if os.path.isfile(fname):
        shutil.copy2(fname, os.path.join(nscf_dir, fname))

os.chdir(nscf_dir)
atoms_nscf = ase.io.read("POSCAR")
nscf_kw = {nscf_repr}
nscf_kw.setdefault("txt", "vasp.out")
atoms_nscf.calc = Vasp2(**nscf_kw)
atoms_nscf.get_potential_energy()

for fname in ("OUTCAR", "OSZICAR", "DOSCAR"):
    if os.path.isfile(fname):
        shutil.copy2(fname, os.path.join(root, fname))
os.chdir(root)
"""


def render_cohp_lobster_script(cohp_kwargs: Dict[str, Any], max_bond_dist: float = 3.0) -> str:
    """Self-consistent unfolded k-mesh VASP SCF followed by automatic `lobsterin` generation."""
    kw_repr = pprint.pformat(cohp_kwargs, width=96, sort_dicts=False)
    return f"""#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import ase.io
import numpy as np
from ase.calculators.vasp import Vasp2
from ase.neighborlist import natural_cutoffs, NeighborList

atoms = ase.io.read("POSCAR")
kw = {kw_repr}
kw.setdefault("txt", "vasp.out")
atoms.calc = Vasp2(**kw)
atoms.get_potential_energy()

# Detect chemically bonded pairs (prioritizing adsorbate-surface and intra-adsorbate bonds)
cutoffs = natural_cutoffs(atoms, mult=1.22)
nl = NeighborList(cutoffs, self_interaction=False, bothways=False)
nl.update(atoms)
syms = atoms.get_chemical_symbols()
ads_elems = {{"H", "C", "N", "O", "S", "P", "F", "Cl"}}

pairs = []
for i in range(len(atoms)):
    indices, _ = nl.get_neighbors(i)
    for j in indices:
        a, b = sorted((int(i), int(j)))
        if (a, b) not in pairs and (syms[a] in ads_elems or syms[b] in ads_elems):
            d = atoms.get_distance(a, b, mic=True)
            if d <= {float(max_bond_dist)}:
                pairs.append((a, b))

if not pairs:
    # Fallback: top-layer bonds
    z_max = max(atoms.positions[:, 2])
    top_ids = [idx for idx, pos in enumerate(atoms.positions) if z_max - pos[2] < 3.0]
    for idx_i, a in enumerate(top_ids):
        for b in top_ids[idx_i + 1 :]:
            if atoms.get_distance(a, b, mic=True) <= {float(max_bond_dist)}:
                pairs.append((a, b))

with open("labels", "w") as lf:
    for a, b in pairs:
        lf.write(f"{{syms[a]}}[{{a}}]-{{syms[b]}}[{{b}}]\\n")

with open("lobsterin", "w") as f:
    f.write("COHPstartEnergy -12.0\\n")
    f.write("COHPendEnergy 6.0\\n")
    f.write("usebasisset pbeVaspFit2015\\n")
    f.write("useRecommendedBasisFunctions\\n")
    f.write("gaussianSmearingWidth 0.05\\n")
    for a, b in pairs:
        f.write(f"cohpbetween atom {{a + 1}} and atom {{b + 1}}\\n")
"""


def render_work_function_post_snippet() -> str:
    """Compact node-side Python snippet converting huge LOCPOT into tiny `locpot_z.json` + work function."""
    return """python3 - <<'EOF'
import json, os, re
import numpy as np
from ase.calculators.vasp import VaspChargeDensity

if os.path.isfile("LOCPOT") and os.path.isfile("OUTCAR"):
    out_txt = open("OUTCAR", errors="ignore").read()
    ef_m = re.findall(r"E-fermi\\s*:\\s*([-+]?\\d+\\.\\d+)", out_txt)
    e_fermi = float(ef_m[-1]) if ef_m else 0.0
    vcd = VaspChargeDensity("LOCPOT")
    pot = vcd.chg[0] * vcd.atoms[0].get_volume()  # VaspChargeDensity divides by volume
    # Wait: ASE VaspChargeDensity divides CHGCAR by volume, so undo for LOCPOT if scaled:
    # Safer direct grid reader for LOCPOT header:
    with open("LOCPOT", "r") as fh:
        lines = [fh.readline() for _ in range(6)]
        counts = [int(x) for x in fh.readline().split()]
        n_ions = sum(counts)
        mode = fh.readline()
        for _ in range(n_ions):
            fh.readline()
        fh.readline()  # blank line
        ngx, ngy, ngz = [int(x) for x in fh.readline().split()]
        n_tot = ngx * ngy * ngz
        vals = np.fromfile(fh, count=n_tot, sep=" ")
    grid = vals.reshape((ngx, ngy, ngz), order="F")
    planar_z = grid.mean(axis=(0, 1))
    cell_c = float(vcd.atoms[0].cell.lengths()[2])
    z_axis = np.linspace(0.0, cell_c, ngz, endpoint=False)
    e_vac = float(np.percentile(planar_z, 98))
    wf = round(e_vac - e_fermi, 4)
    payload = {
        "e_fermi_eV": e_fermi,
        "e_vacuum_eV": round(e_vac, 4),
        "work_function_eV": wf,
        "z_A": [round(float(x), 4) for x in z_axis],
        "planar_potential_eV": [round(float(y), 5) for y in planar_z],
    }
    with open("locpot_z.json", "w") as out_f:
        json.dump(payload, out_f, indent=2)
EOF"""


def render_potcar_assembler_shell(elements_in_order: Sequence[str]) -> str:
    """Assemble POTCAR directly on cluster from $VASP_PP_PATH/potpaw_PBE/<elem>/POTCAR for raw-VASP runs."""
    el_str = " ".join(elements_in_order)
    return (
        "rm -f POTCAR\n"
        f"for el in {el_str}; do\n"
        '  if [ -f "${VASP_PP_PATH}/potpaw_PBE/${el}/POTCAR" ]; then\n'
        '    cat "${VASP_PP_PATH}/potpaw_PBE/${el}/POTCAR" >> POTCAR\n'
        '  elif [ -f "${VASP_PP_PATH}/${el}/POTCAR" ]; then\n'
        '    cat "${VASP_PP_PATH}/${el}/POTCAR" >> POTCAR\n'
        "  else\n"
        '    echo "Missing POTCAR for ${el} in ${VASP_PP_PATH}" >&2; exit 2\n'
        "  fi\n"
        "done"
    )
