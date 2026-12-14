from fastapi import APIRouter, Request
from pydantic import BaseModel
from ...services.orchestration import OfflineCoordinator

router = APIRouter(prefix="/orchestration", tags=["orchestration"])


class Runs(BaseModel):
    run_ids: list[str]


@router.post("/dataset")
def dataset(request: Request):
    return {"run_ids": OfflineCoordinator(request.app.state.container).dataset()}


@router.post("/analyze")
def analyze(body: Runs, request: Request):
    return {"ready": OfflineCoordinator(request.app.state.container).advance(body.run_ids)}


@router.post("/index")
def index(body: Runs, request: Request):
    return {"ready": OfflineCoordinator(request.app.state.container).verify(body.run_ids)}


@router.post("/verify")
def verify(body: Runs, request: Request):
    return {"ready": OfflineCoordinator(request.app.state.container).verify(body.run_ids, finalize=True)}
