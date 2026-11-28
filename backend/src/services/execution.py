from sqlalchemy import select

from src.config.database import Session
from src.constants.workflow import RunStatus
from src.domain.project import analyze
from src.models.dataset import Dataset
from src.models.run import Run
from src.services.audit import record


def recover_jobs():
    """Reset interrupted runs; fence any queued/running run for an outdated version."""
    with Session.begin() as session:
        runs = session.scalars(select(Run).where(
            Run.status.in_([RunStatus.RUNNING, RunStatus.QUEUED]))).all()
        for run in runs:
            dataset = session.get(Dataset, run.dataset_id)
            current = dataset is not None and int(run.version or 0) == int(dataset.version or 1)
            if not current:
                run.status = RunStatus.SUPERSEDED
                run.error = '台账已登记更正，该运行的版本已被更新版本取代。'
            elif run.status == RunStatus.RUNNING:
                run.status = RunStatus.QUEUED


def claim():
    with Session.begin() as session:
        # Fence any queued run a correction has overtaken, so the next current
        # version job can be claimed immediately.
        stale = session.scalars(select(Run).join(Dataset, Dataset.id == Run.dataset_id)
                                .where(Run.status == RunStatus.QUEUED,
                                       Run.version != Dataset.version)).all()
        for run in stale:
            run.status = RunStatus.SUPERSEDED
            run.error = '台账已登记更正，该排队任务作废。'
        run = session.scalar(select(Run).join(Dataset, Dataset.id == Run.dataset_id)
                             .where(Run.status == RunStatus.QUEUED,
                                    Run.version == Dataset.version)
                             .order_by(Run.id).limit(1).with_for_update(skip_locked=True))
        if run is None:
            return None
        run.status = RunStatus.RUNNING
        dataset = session.get(Dataset, run.dataset_id)
        record(session, 'run.started', run.id)
        return {'run_id': run.id, 'rows': [dict(row) for row in dataset.rows],
                'settings': dict(run.settings or {}), 'layout': dict(dataset.layout or {}),
                'version': int(run.version or 0), 'dataset_version': int(dataset.version or 1)}


def execute(job):
    if isinstance(job, tuple):
        run_id, rows, settings = job
        job = {'run_id': run_id, 'rows': rows, 'settings': settings}
    run_id = job['run_id']
    result = None
    error_message = None
    try:
        result = analyze(job['rows'], job['settings'], job.get('layout') or {})
        import json
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    except ValueError as error:
        result = None
        error_message = str(error)
    except Exception:
        import logging
        logging.getLogger(__name__).exception('计算运行 %s 失败', run_id)
        result = None
        error_message = '计算遇到内部错误，请检查台账后重试。'
    with Session.begin() as session:
        run = session.get(Run, run_id)
        if run is None:
            return
        dataset = session.get(Dataset, run.dataset_id)
        stale = dataset is not None and int(run.version or 0) != int(dataset.version or 1)
        if stale:
            # A correction landed while this ran; discard the result so the
            # older run can never be approved or downloaded.
            run.status = RunStatus.SUPERSEDED
            run.result = None
            run.error = '台账已登记更正，本次结果作废。'
            record(session, 'run.superseded', run.id)
            return
        run.status = RunStatus.FAILED if error_message is not None else RunStatus.COMPLETED
        run.result = result
        run.error = error_message
        record(session, 'run.' + run.status, run.id)
