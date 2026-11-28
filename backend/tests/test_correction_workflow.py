"""Review + correction workflow: version fencing, stale approvals and download gate."""

import pytest

from src.config.database import Session
from src.domain.fixtures import demo_rows
from src.services.execution import claim, execute


def _drain():
    """Execute every queued run in order, returning the run ids executed."""
    done = []
    while True:
        job = claim()
        if job is None:
            return done
        execute(job)
        done.append(job["run_id"])


def _import(client, auth, name, layout=None):
    payload = {"name": name, "csv": client.get("/api/spec").json() and __demo_csv()}
    if layout is not None:
        payload["layout"] = layout
    created = client.post("/api/datasets", headers=auth("analyst"), json=payload)
    assert created.status_code == 201, created.text
    return created.json()["id"]


def __demo_csv():
    from src.domain.settings import COLUMNS
    from src.utils.csv_files import write_rows
    return write_rows(list(COLUMNS), demo_rows())


def _queue(client, auth, dataset_id, label="校准"):
    created = client.post("/api/runs", headers=auth("analyst"),
                          json={"dataset_id": dataset_id, "label": label})
    assert created.status_code == 202, created.text
    return created.json()["id"]


def test_approval_then_correction_invalidates_download_until_recompute_approved(client, auth):
    dataset_id = _import(client, auth, "标签台账", {"unlabeled": ["GP-H01-01", "GP-H01-02"]})
    run_id = _queue(client, auth, dataset_id)
    _drain()
    approved = client.post(f"/api/runs/{run_id}/review", headers=auth("admin"),
                           json={"decision": "approved", "note": "初次批准交接"})
    assert approved.status_code == 201
    assert client.get(f"/api/runs/{run_id}/export/label_bounds",
                      headers=auth("viewer")).status_code == 200

    correction = client.post(f"/api/datasets/{dataset_id}/corrections", headers=auth("analyst"),
                             json={"row_id": "GP-H01-01", "target_id": "GP-H01-02"})
    assert correction.status_code == 201, correction.text
    recompute = correction.json()["recompute_run_id"]
    assert recompute != run_id

    # Old approval is stale: no download, hidden from viewers, still readable by admin.
    blocked = client.get(f"/api/runs/{run_id}/export/label_bounds", headers=auth("admin"))
    assert blocked.status_code == 409
    assert client.get(f"/api/runs/{run_id}", headers=auth("viewer")).status_code == 404
    readable = client.get(f"/api/runs/{run_id}", headers=auth("admin"))
    assert readable.status_code == 200
    body = readable.json()
    assert body["stale_approval"] is True and body["review"]["stale"] is True
    assert any(table["key"] == "label_basis" for table in body["result"]["tables"])

    _drain()
    # Recompute completed but not approved: still no download anywhere.
    assert client.get(f"/api/runs/{recompute}/export/label_bounds",
                      headers=auth("viewer")).status_code == 404
    client.post(f"/api/runs/{recompute}/review", headers=auth("admin"),
                json={"decision": "approved", "note": "重算复核批准"})
    assert client.get(f"/api/runs/{recompute}/export/label_bounds",
                      headers=auth("viewer")).status_code == 200
    # The superseded version stays undownloadable even for admin.
    assert client.get(f"/api/runs/{run_id}/export/label_bounds",
                      headers=auth("admin")).status_code == 409


def test_correction_submitted_with_review_is_accepted_and_immediately_stale(client, auth):
    dataset_id = _import(client, auth, "合并台账")
    run_id = _queue(client, auth, dataset_id)
    _drain()
    combined = client.post(f"/api/runs/{run_id}/review", headers=auth("admin"),
                           json={"decision": "approved", "note": "连同更正一起交",
                                 "correction": {"row_id": "GP-H01-01",
                                                "allow": [["GP-H01-01", "GP-H01-02"]]}})
    assert combined.status_code == 201, combined.text
    body = combined.json()
    assert body["stale"] is True and body["recompute_run_id"] is not None
    assert client.get(f"/api/runs/{run_id}/export/label_bounds",
                      headers=auth("admin")).status_code == 409


def test_relaxing_candidate_relations_changes_pairing_count(client, auth):
    dataset_id = _import(client, auth, "放宽台账", {"unlabeled": ["GP-H01-01", "GP-H01-02"]})
    run_id = _queue(client, auth, dataset_id)
    _drain()
    before = client.get(f"/api/runs/{run_id}", headers=auth("admin")).json()
    before_bounds = _batch(before, "GP-H01")
    assert before_bounds["pairings"] == 2

    correction = client.post(f"/api/datasets/{dataset_id}/corrections", headers=auth("analyst"),
                             json={"row_id": "GP-H01-01",
                                   "forbid": [["GP-H01-01", "GP-H01-01"]]})
    assert correction.status_code == 201
    recompute = correction.json()["recompute_run_id"]
    _drain()
    after = client.get(f"/api/runs/{recompute}", headers=auth("admin")).json()
    assert _batch(after, "GP-H01")["pairings"] == 1


def test_measurement_correction_bumps_version_and_requeues(client, auth):
    dataset_id = _import(client, auth, "实测更正台账")
    run_id = _queue(client, auth, dataset_id)
    _drain()
    correction = client.post(f"/api/datasets/{dataset_id}/corrections", headers=auth("admin"),
                             json={"row_id": "GP-H03-01", "flexural_mpa": 9.5})
    assert correction.status_code == 201
    entry = correction.json()
    assert entry["kind"] == "measurement" and entry["version"] == 2
    history = client.get(f"/api/datasets/{dataset_id}/corrections", headers=auth("admin")).json()
    assert [item["version"] for item in history] == [2]
    _drain()
    recomputed = client.get(f"/api/runs/{entry['recompute_run_id']}", headers=auth("admin")).json()
    trace = next(table for table in recomputed["result"]["tables"]
                 if table["key"] == "holdout_predictions")["rows"]
    assert next(row for row in trace if row["id"] == "GP-H03-01")["actual_mpa"] == 9.5


def test_infeasible_correction_is_rejected_without_a_version_bump(client, auth):
    dataset_id = _import(client, auth, "配不齐台账", {"unlabeled": ["GP-H01-01", "GP-H01-02"]})
    ids = ["GP-H01-01", "GP-H01-02"]
    forbidden = [[a, b] for a in ids for b in ids]
    correction = client.post(f"/api/datasets/{dataset_id}/corrections", headers=auth("analyst"),
                             json={"row_id": "GP-H01-01", "forbid": forbidden})
    assert correction.status_code == 422
    assert client.get(f"/api/datasets/{dataset_id}/corrections",
                      headers=auth("admin")).json() == []
    dataset = client.get(f"/api/datasets/{dataset_id}", headers=auth("admin")).json()
    assert dataset["version"] == 1


def test_bounds_gate_blocks_download_even_when_approved(client, auth):
    lost = [row["id"] for row in demo_rows() if row["batch_id"] == "GP-H02"]
    dataset_id = _import(client, auth, "闸门台账", {"unlabeled": lost})
    run_id = _queue(client, auth, dataset_id)
    _drain()
    detail = client.get(f"/api/runs/{run_id}", headers=auth("admin")).json()
    assert detail["label_gate"] == "hold"
    client.post(f"/api/runs/{run_id}/review", headers=auth("admin"),
                json={"decision": "approved", "note": "先批准观察"})
    blocked = client.get(f"/api/runs/{run_id}/export/label_bounds", headers=auth("viewer"))
    assert blocked.status_code == 409
    assert "均方误差降幅下限" in blocked.json()["detail"]


def test_viewer_list_only_shows_current_approved_runs(client, auth):
    dataset_id = _import(client, auth, "列表台账")
    run_id = _queue(client, auth, dataset_id)
    _drain()
    client.post(f"/api/runs/{run_id}/review", headers=auth("admin"),
                json={"decision": "approved", "note": "批准交接"})
    listed = client.get("/api/runs", headers=auth("viewer")).json()
    assert [item["id"] for item in listed] == [run_id]
    client.post(f"/api/datasets/{dataset_id}/corrections", headers=auth("admin"),
                json={"row_id": "GP-H01-01", "flexural_mpa": 4.5})
    assert client.get("/api/runs", headers=auth("viewer")).json() == []


def _batch(detail, batch_id):
    table = next(table for table in detail["result"]["tables"] if table["key"] == "label_bounds")
    return next(row for row in table["rows"]
                if row["scope"] == "batch" and row["batch_id"] == batch_id)


def test_outdated_queued_run_is_fenced_and_current_version_runs(client, auth):
    """A queued run for an older version is superseded; the new version is claimed."""
    from src.config.database import Session
    from src.models.run import Run
    dataset_id = _import(client, auth, "围栏台账")
    old_run = _queue(client, auth, dataset_id)
    # Register a correction before draining, so the old run is still queued.
    correction = client.post(f"/api/datasets/{dataset_id}/corrections", headers=auth("admin"),
                             json={"row_id": "GP-H01-01", "flexural_mpa": 4.5})
    new_run = correction.json()["recompute_run_id"]
    done = _drain()
    assert old_run not in done and new_run in done
    with Session() as session:
        assert session.get(Run, old_run).status == "superseded"
        assert session.get(Run, new_run).status == "completed"
