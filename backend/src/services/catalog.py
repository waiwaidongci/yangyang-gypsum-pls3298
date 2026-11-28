import hashlib
import json

from sqlalchemy import select

from src.domain.labels import assert_feasible_layout, normalize_layout
from src.domain.project import normalize_rows, SPEC
from src.models.dataset import Dataset
from src.services.audit import record
from src.utils.csv_files import read_rows


def layout_of(dataset) -> dict:
    return normalize_layout(dataset.layout or {})


def overview(dataset):
    return {'id': dataset.id, 'name': dataset.name, 'checksum': dataset.checksum,
            'count': len(dataset.rows), 'version': dataset.version,
            'unlabeled': len(layout_of(dataset)['unlabeled'])}


def list_datasets(session):
    return [overview(dataset) for dataset in session.scalars(select(Dataset).order_by(Dataset.id.desc()))]


def get_dataset(session, dataset_id):
    dataset = session.get(Dataset, dataset_id)
    if dataset is None:
        raise LookupError('找不到来源台账')
    return dataset


def checksum_rows(rows: list[dict]) -> str:
    encoded = json.dumps(rows, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def add_dataset(session, name, rows, owner, layout=None):
    normalized = normalize_rows(rows)
    layout = assert_feasible_layout(normalized, layout or {})
    dataset = Dataset(name=name, rows=normalized, checksum=checksum_rows(normalized),
                      created_by=owner, layout=layout, version=1)
    session.add(dataset)
    session.flush()
    return dataset


def import_dataset(session, payload, owner, layout=None):
    if layout is None and isinstance(getattr(payload, 'layout', None), dict):
        layout = payload.layout
    dataset = add_dataset(session, payload.name, read_rows(payload.csv, SPEC['columns']), owner,
                          layout or {})
    record(session, 'dataset.imported', dataset.id, owner)
    session.commit()
    return overview(dataset)
