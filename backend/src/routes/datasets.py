from fastapi import APIRouter, Query

from src.controllers.dependencies import Actor, Db, Writer
from src.schemas.datasets import DatasetImport, DatasetInfo
from src.schemas.reviews import CorrectionCreate, CorrectionInfo
from src.services import corrections
from src.services.catalog import get_dataset, import_dataset, list_datasets, overview
from src.services.queue import notify_worker

router = APIRouter(prefix='/datasets')


@router.get('', response_model=list[DatasetInfo])
def datasets(session: Db, actor: Actor):
    return list_datasets(session)


@router.get('/{dataset_id}')
def detail(dataset_id: int, session: Db, actor: Actor, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)):
    dataset = get_dataset(session, dataset_id)
    return {**overview(dataset), 'layout': dataset.layout or {}, 'rows': dataset.rows[offset:offset + limit]}


@router.post('', response_model=DatasetInfo, status_code=201)
def insert(payload: DatasetImport, session: Db, actor: Writer):
    layout = payload.layout.model_dump() if payload.layout else None
    return import_dataset(session, payload, actor.id, layout)


@router.post('/{dataset_id}/corrections', response_model=CorrectionInfo, status_code=201)
def correct(dataset_id: int, payload: CorrectionCreate, session: Db, actor: Writer):
    result = corrections.register_correction(session, dataset_id, payload, actor)
    session.commit()
    notify_worker()
    entries = corrections.history(session, dataset_id)
    return next(entry for entry in entries if entry['version'] == result['version']
                and entry['row_id'] == payload.row_id)


@router.get('/{dataset_id}/corrections', response_model=list[CorrectionInfo])
def correction_history(dataset_id: int, session: Db, actor: Actor):
    return corrections.history(session, dataset_id)
