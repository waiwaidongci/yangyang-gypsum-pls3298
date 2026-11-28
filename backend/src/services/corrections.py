"""Register label / measurement corrections, bump dataset versions and queue recomputation.

When a holdout strip's reading↔measurement association is discovered to be
wrong, the label layout is corrected (optionally relaxing the allowed
candidate relations).  When a measured strength is wrong, the ledger row is
rewritten.  Either correction bumps ``datasets.version``, logs a
``corrections`` row and queues a fresh run.

Approval is *version-bound*: a run records the dataset version it analysed, so
the moment a correction lands the older run's approval stops satisfying the
download gate.  The old run and its review are left untouched, so the report
and the basis it rested on stay readable.  Download resumes only once the
recomputed run for the new version is approved.
"""

from sqlalchemy import func, select

from src.domain.labels import assert_feasible_layout, merge_layout
from src.domain.records import normalize_rows
from src.domain.settings import TARGET
from src.models.correction import Correction
from src.models.dataset import Dataset
from src.models.run import Run
from src.services import runs as run_service
from src.services.audit import record
from src.services.catalog import checksum_rows, layout_of
from src.utils.time import utc_stamp


def _next_version(session, dataset) -> int:
    stored = int(dataset.version or 1)
    highest = session.scalar(select(func.max(Run.version)).where(Run.dataset_id == dataset.id)) or 0
    return max(stored, int(highest)) + 1


def register_correction(session, dataset_id, payload, actor, run_id=None):
    """Correct one holdout label association or measured strength, then requeue.

    ``payload`` is a schema object with ``row_id`` and one or more of
    ``target_id`` (associate the reading with another measured strip in the
    same batch), ``allow`` / ``forbid`` (relax / exclude candidate relations)
    or ``flexural_mpa`` (rewrite the measured strength).
    """
    dataset = session.scalar(select(Dataset).where(Dataset.id == dataset_id).with_for_update())
    if dataset is None:
        raise LookupError('找不到来源台账')
    records = normalize_rows(dataset.rows)
    by_id = {row['id']: row for row in records}
    changed_layout = False
    changed_rows = False
    layout = layout_of(dataset)

    if payload.target_id is not None:
        strip = by_id.get(payload.row_id)
        if strip is None:
            raise LookupError('找不到要更正的试条记录')
        if strip['split'] != 'holdout':
            raise ValueError('只有独立留出试条可以更正标签关联。')
        if payload.target_id not in by_id:
            raise LookupError('找不到要关联到的实测试条记录')
        if by_id[payload.target_id]['split'] != 'holdout':
            raise ValueError('标签关联只能指向独立留出试条。')
        if by_id[payload.target_id]['batch_id'] != strip['batch_id']:
            raise ValueError('标签关联只能在同一个制板批内更正。')
        # Recognising one true relation both unrestricted the pair and lets the
        # same batch's other label-lost strips match the remaining measured values.
        layout = merge_layout(layout, {'unlabeled': [payload.row_id, payload.target_id],
                                       'allowed': [[payload.row_id, payload.target_id]]})
        changed_layout = True

    if payload.allow:
        pairs = [[left, right] for left, right in payload.allow]
        layout = merge_layout(layout, {'unlabeled': [p[0] for p in pairs] + [p[1] for p in pairs],
                                       'allowed': pairs})
        changed_layout = True

    if payload.forbid:
        pairs = [[left, right] for left, right in payload.forbid]
        layout = merge_layout(layout, {'unlabeled': [p[0] for p in pairs] + [p[1] for p in pairs],
                                       'forbidden': pairs})
        changed_layout = True

    if payload.flexural_mpa is not None:
        strip = by_id.get(payload.row_id)
        if strip is None:
            raise LookupError('找不到要更正的试条记录')
        if strip['split'] == 'pending':
            raise ValueError('待测试条还没有抗折实测，不能更正。')
        updated = [dict(row) for row in records]
        for row in updated:
            if row['id'] == payload.row_id:
                row[TARGET] = payload.flexural_mpa
        dataset.rows = normalize_rows(updated)
        dataset.checksum = checksum_rows(dataset.rows)
        changed_rows = True

    if not (changed_layout or changed_rows):
        raise ValueError('更正至少须包含一项：target_id、allow、forbid 或 flexural_mpa。')

    kind = payload.kind or ('layout' if changed_layout else 'measurement')
    if changed_layout:
        layout = assert_feasible_layout(dataset.rows, layout)
        dataset.layout = layout

    dataset.version = _next_version(session, dataset)
    run = run_service.queue_run(session, dataset, actor,
                                label=f'{dataset.name} 更正 v{dataset.version}')
    session.add(Correction(dataset_id=dataset.id, run_id=run_id, recompute_run_id=run.id,
                           version=dataset.version, kind=kind, row_id=payload.row_id,
                           payload=payload.model_dump(), actor_id=actor.id,
                           created_at=utc_stamp()))
    record(session, 'dataset.corrected', dataset.id, actor.id)
    return {'dataset': dataset, 'run_id': run.id, 'version': dataset.version}


def history(session, dataset_id):
    dataset = session.get(Dataset, dataset_id)
    if dataset is None:
        raise LookupError('找不到来源台账')
    entries = session.scalars(select(Correction).where(Correction.dataset_id == dataset_id)
                              .order_by(Correction.id)).all()
    return [{'id': entry.id, 'version': entry.version, 'kind': entry.kind, 'row_id': entry.row_id,
             'payload': entry.payload, 'run_id': entry.run_id,
             'recompute_run_id': entry.recompute_run_id, 'created_at': entry.created_at}
            for entry in entries]
