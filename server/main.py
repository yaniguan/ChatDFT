"""Clean FastAPI REST Server wrapping ChatDFT 2.0 (zero mandatory Postgres or Redis required)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from chatdft import ChatDFT, __version__

app = FastAPI(
    title="ChatDFT 2.0 API",
    version=__version__,
    description="Unified Catalysis & Electrocatalysis DFT API for UCLA Hoffman2, Clusters, Cloud SSH, and K8s",
)


class ConnectionImportReq(BaseModel):
    config_text: str
    merge: bool = True


class MoleculeBatchReq(BaseModel):
    project: str = "default"
    connection: Optional[str] = None
    species: List[str]
    temperature_K: float = 298.15
    pressure_Pa: float = 101325.0
    encut: int = 400
    submit: bool = False


class SlabReq(BaseModel):
    project: str = "default"
    connection: Optional[str] = None
    metal_or_path: str = "Pt"
    facet: str = "111"
    size: List[int] = Field(default_factory=lambda: [3, 3, 4])
    vacuum_A: float = 15.0
    symmetric: bool = False
    lsol: bool = False
    dopant: Optional[str] = None
    n_dopants: int = 0
    encut: int = 400
    submit: bool = False


class AdsorptionSearchReq(BaseModel):
    project: str = "default"
    connection: Optional[str] = None
    slab_or_metal: str = "Pt"
    adsorbate: str = "CO"
    facet: str = "111"
    lsol: bool = False
    encut: int = 400
    submit: bool = False


class HarnessExportReq(BaseModel):
    project: str = "default"
    connection: str = "hoffman2"
    target_dir: str
    slab_or_metal: str = "Pt"
    facet: str = "111"
    size: List[int] = Field(default_factory=lambda: [3, 3, 4])
    adsorbate: str = "CO"
    scientific_question: str = ""
    lsol: bool = False
    encut: int = 400


class SurfaceChargingReq(BaseModel):
    project: str = "default"
    connection: Optional[str] = None
    poscar_or_dir: str
    label: str = "slab_ads"
    ref_nelect: Optional[float] = None
    delta_nelects: List[float] = Field(default_factory=lambda: [-1.0, -0.5, 0.0, 0.5, 1.0])
    make_symmetric: bool = False
    ph: float = 12.68
    submit: bool = False


class SurfaceChargingFitReq(BaseModel):
    project: str = "default"
    group_or_dir: str
    ref_nelect: Optional[float] = None
    ph: Optional[float] = None


class CinebReq(BaseModel):
    project: str = "default"
    connection: Optional[str] = None
    initial: str
    final: str
    reaction_label: str = "IS_to_FS"
    n_images: int = 5
    cores_per_image: int = 8
    lsol: bool = False
    submit: bool = False


class ElectronicBatchReq(BaseModel):
    project: str = "default"
    connection: Optional[str] = None
    targets: List[str]
    calc_types: List[str] = Field(default_factory=lambda: ["bader"])
    lsol: bool = False
    submit: bool = False


class RemoteImportReq(BaseModel):
    project: str = "default"
    connection: Optional[str] = None
    remote_root: str


class CHEPathwayReq(BaseModel):
    states: List[Dict[str, Any]]
    u_rhe_V: float = 0.0
    ph: float = 0.0
    temperature_K: float = 298.15
    equilibrium_potential_V: float = 0.0


@app.get("/health")
def health() -> Dict[str, Any]:
    dft = ChatDFT()
    return {
        "ok": True,
        "version": __version__,
        "default_connection": dft.conn_manager.default_name,
        "connections": [p.name for p in dft.conn_manager.list_profiles()],
    }


@app.get("/api/connections")
def list_connections() -> Dict[str, Any]:
    dft = ChatDFT()
    return {
        "default": dft.conn_manager.default_name,
        "profiles": [p.model_dump() for p in dft.conn_manager.list_profiles()],
    }


@app.post("/api/connections/import")
def import_connections(req: ConnectionImportReq) -> Dict[str, Any]:
    dft = ChatDFT()
    imported = dft.import_connection_config(req.config_text, merge=req.merge)
    return {"ok": True, "imported": imported, "default": dft.conn_manager.default_name}


@app.post("/api/connections/{name}/test")
def test_connection(name: str) -> Dict[str, Any]:
    dft = ChatDFT()
    try:
        chk = dft.test_connection(name)
        return asdict(chk)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/workflows/molecules")
def api_molecules(req: MoleculeBatchReq) -> Dict[str, Any]:
    dft = ChatDFT(project=req.project, connection=req.connection)
    jobs = dft.molecules(
        req.species,
        submit=req.submit,
        temperature_K=req.temperature_K,
        pressure_Pa=req.pressure_Pa,
        encut=req.encut,
    )
    return {"ok": True, "jobs": [j.model_dump() for j in jobs]}


@app.post("/api/workflows/slab")
def api_slab(req: SlabReq) -> Dict[str, Any]:
    dft = ChatDFT(project=req.project, connection=req.connection)
    rec = dft.slab(
        req.metal_or_path,
        facet=req.facet,
        size=(req.size[0], req.size[1], req.size[2]),
        vacuum_A=req.vacuum_A,
        symmetric=req.symmetric,
        lsol=req.lsol,
        dopant=req.dopant,
        n_dopants=req.n_dopants,
        encut=req.encut,
        submit=req.submit,
    )
    return {"ok": True, "job": rec.model_dump()}


@app.post("/api/workflows/adsorption")
def api_adsorption(req: AdsorptionSearchReq) -> Dict[str, Any]:
    dft = ChatDFT(project=req.project, connection=req.connection)
    jobs = dft.adsorption_search(
        req.slab_or_metal, req.adsorbate, facet=req.facet, lsol=req.lsol, encut=req.encut, submit=req.submit
    )
    return {"ok": True, "count": len(jobs), "jobs": [j.model_dump() for j in jobs]}


@app.post("/api/workflows/harness")
def api_harness(req: HarnessExportReq) -> Dict[str, Any]:
    dft = ChatDFT(project=req.project, connection=req.connection)
    return dft.export_harness(
        req.target_dir,
        slab_or_metal=req.slab_or_metal,
        facet=req.facet,
        size=(req.size[0], req.size[1], req.size[2]),
        adsorbate=req.adsorbate,
        scientific_question=req.scientific_question,
        lsol=req.lsol,
        encut=req.encut,
    )


@app.post("/api/workflows/surface_charging")
def api_sc_run(req: SurfaceChargingReq) -> Dict[str, Any]:
    dft = ChatDFT(project=req.project, connection=req.connection)
    gid, jobs = dft.surface_charging(
        req.poscar_or_dir,
        label=req.label,
        ref_nelect=req.ref_nelect,
        delta_nelects=req.delta_nelects,
        make_symmetric=req.make_symmetric,
        ph=req.ph,
        submit=req.submit,
    )
    return {"ok": True, "group_id": gid, "jobs": [j.model_dump() for j in jobs]}


@app.post("/api/workflows/surface_charging/fit")
def api_sc_fit(req: SurfaceChargingFitReq) -> Dict[str, Any]:
    dft = ChatDFT(project=req.project)
    fit = dft.fit_surface_charging(req.group_or_dir, ref_nelect=req.ref_nelect, ph=req.ph)
    return {"ok": True, "fit": fit.model_dump()}


@app.post("/api/workflows/ts/cineb")
def api_cineb(req: CinebReq) -> Dict[str, Any]:
    dft = ChatDFT(project=req.project, connection=req.connection)
    rec = dft.cineb(
        req.initial,
        req.final,
        reaction_label=req.reaction_label,
        n_images=req.n_images,
        cores_per_image=req.cores_per_image,
        lsol=req.lsol,
        submit=req.submit,
    )
    return {"ok": True, "job": rec.model_dump()}


@app.post("/api/workflows/electronic")
def api_electronic(req: ElectronicBatchReq) -> Dict[str, Any]:
    dft = ChatDFT(project=req.project, connection=req.connection)
    jobs = dft.electronic_batch(req.targets, calc_types=req.calc_types, lsol=req.lsol, submit=req.submit)
    return {"ok": True, "jobs": [j.model_dump() for j in jobs]}


@app.post("/api/projects/{project}/sync")
def api_sync(project: str, connection: Optional[str] = None) -> Dict[str, Any]:
    dft = ChatDFT(project=project, connection=connection)
    return dft.sync(connection=connection)


@app.post("/api/projects/import_remote")
def api_import_remote(req: RemoteImportReq) -> Dict[str, Any]:
    dft = ChatDFT(project=req.project, connection=req.connection)
    return dft.import_remote(req.remote_root, connection=req.connection)


@app.get("/api/projects/{project}/advise")
def api_advise(project: str) -> Dict[str, Any]:
    dft = ChatDFT(project=project)
    return dft.advise()


@app.get("/api/projects/{project}/jobs")
def api_jobs(project: str, workflow: Optional[str] = None) -> Dict[str, Any]:
    dft = ChatDFT(project=project)
    return {
        "summary": dft.store.summary_counts(),
        "jobs": [j.model_dump() for j in dft.store.list_jobs(workflow=workflow)],
    }


@app.post("/api/postprocess/che")
def api_che(req: CHEPathwayReq) -> Dict[str, Any]:
    dft = ChatDFT()
    return dft.che_pathway(
        req.states,
        u_rhe_V=req.u_rhe_V,
        ph=req.ph,
        temperature_K=req.temperature_K,
        equilibrium_potential_V=req.equilibrium_potential_V,
    )


@app.get("/api/projects/{project}/export_excel")
def api_export_excel(project: str) -> FileResponse:
    dft = ChatDFT(project=project)
    path = dft.export_excel()
    return FileResponse(str(path), filename=path.name)
