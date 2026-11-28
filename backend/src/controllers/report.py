from fastapi.responses import Response

from src.models.dataset import Dataset
from src.services.reviews import review_info
from src.services.runs import approval_stale, export_table, get_run, is_downloadable, run_info
from src.utils.csv_files import write_rows


def report_detail(session, run_id, actor):
    run, review = get_run(session, run_id, actor)
    dataset = session.get(Dataset, run.dataset_id)
    stale = approval_stale(run, review, dataset)
    info = None
    if review is not None:
        info = {**review_info(review), 'stale': stale}
    return {**run_info(run, review, dataset), 'result': run.result, 'error': run.error,
            'review': info,
            'dataset_version': int(dataset.version) if dataset else None,
            'stale_approval': stale,
            'downloadable': is_downloadable(run, review, dataset)}


def report_csv(session, run_id, key, actor):
    table = export_table(session, run_id, key, actor)
    return Response(write_rows(table['columns'], table['rows']), media_type='text/csv',
                    headers={'Content-Disposition': f'attachment; filename="run-{run_id}-{table["key"]}.csv"'})
