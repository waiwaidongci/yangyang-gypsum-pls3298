import math

from fastapi import HTTPException
from sqlalchemy import select

from src.constants.workflow import Decision, FENCED_STATUSES, Role, RunStatus
from src.domain.project import SPEC
from src.models.dataset import Dataset
from src.models.review import Review
from src.models.run import Run
from src.services.audit import record
from src.services.catalog import get_dataset
from src.services.queue import notify_worker
from src.utils.time import utc_stamp


def run_info(run, review, dataset=None):
    fields = ('id', 'label', 'dataset_id', 'created_at', 'status', 'settings')
    info = {**{key: getattr(run, key) for key in fields},
            'version': run.version,
            'decision': review.decision if review else None}
    if run.result is not None:
        info['label_gate'] = run.result.get('label_gate', 'pass')
    return info


def approval_stale(run, review, dataset) -> bool:
    """A run's approval only counts while it is for the dataset's current version."""
    if review is None or review.decision != Decision.APPROVED:
        return False
    if run.status in FENCED_STATUSES:
        return True
    return dataset is not None and int(run.version or 0) != int(dataset.version or 1)


def is_visible(run, review, dataset) -> bool:
    """A run is visible to viewers when it is approved for the current version."""
    if review is None or review.decision != Decision.APPROVED:
        return False
    if run.status != RunStatus.COMPLETED or run.result is None:
        return False
    return not approval_stale(run, review, dataset)


def is_downloadable(run, review, dataset) -> bool:
    if not is_visible(run, review, dataset):
        return False
    return run.result.get('label_gate', 'pass') == 'pass'


def list_runs(session, actor):
    statement = select(Run, Review).outerjoin(Review, Run.id == Review.run_id).order_by(Run.id.desc()).limit(100)
    rows = list(session.execute(statement))
    datasets = {dataset.id: dataset for dataset in session.scalars(select(Dataset))}
    result = []
    for run, review in rows:
        if actor.role == Role.VIEWER and not is_visible(run, review, datasets.get(run.dataset_id)):
            continue
        result.append(run_info(run, review, datasets.get(run.dataset_id)))
    return result


def get_run(session, run_id, actor):
    run = session.get(Run, run_id)
    review = session.get(Review, run_id)
    dataset = session.get(Dataset, run.dataset_id) if run is not None else None
    if run is None or (actor.role == Role.VIEWER and not is_visible(run, review, dataset)):
        raise LookupError('找不到可查看的运行')
    return run, review


def validate_settings(settings):
    parameters = {item['key']: item for item in SPEC['settings']}
    if settings.keys() - parameters.keys():
        raise ValueError('存在本项目未定义的运行参数')
    checked = {}
    for key, parameter in parameters.items():
        value = settings.get(key, parameter['default'])
        if not math.isfinite(value) or not parameter['min'] <= value <= parameter['max']:
            raise ValueError(f"{parameter['label']}超出范围")
        if parameter['step'] == 1 and value != int(value):
            raise ValueError(f"{parameter['label']}必须是整数")
        checked[key] = int(value) if parameter['step'] == 1 else value
    return checked


def queue_run(session, dataset, actor, label, settings=None):
    """Queue a run pinned to the dataset's current version. Caller commits."""
    settings = validate_settings(settings or {})
    run = Run(label=label, dataset_id=dataset.id, created_by=actor.id, created_at=utc_stamp(),
              status=RunStatus.QUEUED, settings=settings, version=int(dataset.version or 1))
    session.add(run)
    session.flush()
    record(session, 'run.queued', run.id, actor.id)
    return run


def create_run(session, payload, actor):
    dataset = get_dataset(session, payload.dataset_id)
    run = queue_run(session, dataset, actor, payload.label, payload.settings)
    session.commit()
    notify_worker()
    return run_info(run, None, dataset)


def export_table(session, run_id, key, actor):
    run, review = get_run(session, run_id, actor)
    dataset = session.get(Dataset, run.dataset_id)
    if not is_downloadable(run, review, dataset):
        if approval_stale(run, review, dataset):
            raise HTTPException(409, '台账已登记更正，旧批准失效；请等待重算获批后再下载')
        if run.status == RunStatus.COMPLETED and run.result is not None \
                and run.result.get('label_gate', 'pass') != 'pass':
            raise HTTPException(409, '有制板批的均方误差降幅下限不大于零，暂不可下载正式 CSV')
        raise HTTPException(409, '复核通过后可下载正式 CSV')
    for table in run.result['tables']:
        if table['key'] == key:
            return table
    raise LookupError('找不到结果表')
