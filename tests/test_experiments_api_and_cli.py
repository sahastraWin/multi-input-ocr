import base64
import json

import pytest
import torch
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import main
from benchmarks import model_benchmark
from experiments import store
from experiments.experiment_runner import Cancelled, run_experiment
from experiments.training_job import Busy, TrainingJob
from src.api import app as api
from tests.test_decoding_and_metrics import picture

runner = CliRunner()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "job", TrainingJob())
    api._model.cache_clear()
    with TestClient(api.app) as c:
        yield c
    api.job.wait(60)
    api._model.cache_clear()


@pytest.fixture
def run(samples, config):
    return run_experiment(config)


def test_a_run_is_saved_and_loaded(run, samples):
    assert run.id.startswith("small_one-")
    assert store.load(run.id) == run == store.list_runs()[0]
    assert run.warning and run.training_images == 64
    assert run.test.true != run.test.unknown or run.test.true.cer == 1
    a, vocab = store.load_model(run.id)
    b, _ = store.load_model(run.id)
    assert not a.training and vocab.characters == run.characters
    x = torch.rand(1, 1, 32, 256)
    assert torch.equal(a(x).log_probs, b(x).log_probs)


def test_a_model_without_metadata_is_measured_once(samples, config):
    r = run_experiment(config.model_copy(update={"fusion": "none", "loss": "ctc_only", "epochs": 1}), keep=False)
    assert r.test.true == r.test.unknown == r.test.swapped and r.test.quality_accuracy is None
    assert not store.list_runs()


def test_a_run_stopped_at_once_leaves_nothing(samples, config):
    with pytest.raises(Cancelled):
        run_experiment(config, should_stop=lambda: True)
    assert not store.list_runs()


@pytest.mark.parametrize("bad", ["../secrets", "..", "", "a/b", "C:\\x", "nothing-here"])
def test_run_ids_cannot_leave_the_folder(bad):
    with pytest.raises(store.RunNotFound):
        store.load(bad)


def test_unreadable_runs_are_skipped(settings):
    folder = settings.runs / "broken"
    folder.mkdir(parents=True)
    (folder / "result.json").write_text("{")
    assert store.list_runs() == []


def test_training_job(samples, config):
    job = TrainingJob()
    assert job.stop().status == "idle"
    assert job.start(config).status == "running"
    with pytest.raises(Busy):
        job.start(config)
    job.wait(120)
    state = job.state()
    assert state.status == "done" and len(state.epochs) == 2
    assert store.load(state.run_id).config == config


def test_training_without_data_says_so(config):
    job = TrainingJob()
    job.start(config)
    job.wait(60)
    assert job.state().status == "failed" and "generate-data" in job.state().problem


def test_an_unexpected_error_is_logged_and_not_shown(config, monkeypatch):
    def fail(*args):
        raise RuntimeError("secret path")

    monkeypatch.setattr("experiments.training_job.run_experiment", fail)
    job = TrainingJob()
    job.start(config)
    job.wait(60)
    assert job.state().status == "failed" and "secret" not in job.state().problem


def test_stopping_before_the_first_epoch(samples, config):
    job = TrainingJob()
    job.start(config.model_copy(update={"epochs": 200}))
    job.stop()
    job.wait(120)
    assert job.state().status in ("idle", "done") and not job.state().stopping


# --- API


def typed(**changes):
    return {"text": "Hello", "font": "roboto-regular", **changes}


def test_reading_a_typed_line(client, run):
    answer = client.post("/api/read", json={"run_id": run.id, "typed": typed()}).json()
    assert answer["truth"] == "Hello" and answer["image"].startswith("data:image/png;base64,")
    assert len(answer["prediction"]["steps"]) == 64 and answer["warning"] is None
    for told in ("unknown", "wrong"):
        r = client.post("/api/read", json={"run_id": run.id, "typed": typed(), "told": told, "decoder": "beam", "width": 3})
        assert r.status_code == 200


def test_warnings_for_lines_that_cannot_be_read(client, run):
    def warning(text):
        return client.post("/api/read", json={"run_id": run.id, "typed": typed(text=text)}).json()["warning"]

    assert "漢" in warning("a漢")
    assert "steps" in warning("l" * 40)
    assert warning("cafe\u0301") is None


def test_reading_an_upload(client, run):
    url = "data:image/png;base64," + base64.b64encode(picture()).decode()
    answer = client.post("/api/read", json={"run_id": run.id, "image": url}).json()
    assert answer["truth"] is answer["errors"] is None and answer["prediction"]["language"]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({}, 422),
        ({"image": "data:image/png;base64,%%%"}, 422),
        ({"image": "data:image/png;base64," + base64.b64encode(b"nope").decode()}, 422),
        ({"typed": typed(font="../../x")}, 422),
        ({"typed": typed(text="   ")}, 422),
        ({"typed": typed(damage={"blur_sigma": 9})}, 422),
        ({"typed": typed(), "run_id": "gone"}, 404),
    ],
)
def test_bad_requests(client, run, body, status):
    r = client.post("/api/read", json={"run_id": run.id, **body})
    assert r.status_code == status and r.json()["detail"]


def test_samples_fonts_and_presets(client):
    drawn = client.get("/api/sample?split=new_fonts&index=3").json()
    fonts = {f["id"]: f for f in client.get("/api/fonts").json()}
    assert not fonts[drawn["typed"]["font"]]["seen"] and fonts["roboto-bold"] == {
        "id": "roboto-bold",
        "name": "Roboto",
        "bold": True,
        "seen": True,
    }
    assert len(client.get("/api/presets").json()) == 7
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/sample?split=train").status_code == 422


def test_runs(client, run, monkeypatch):
    assert client.get("/api/runs").json()[0]["id"] == run.id
    assert client.get(f"/api/runs/{run.id}").json()["confusions"]
    monkeypatch.setattr(store, "is_pretrained", lambda run_id: True)
    assert client.delete(f"/api/runs/{run.id}").status_code == 409
    monkeypatch.undo()


def test_deleting_a_run(client, run):
    assert client.delete(f"/api/runs/{run.id}").status_code == 204
    assert client.get(f"/api/runs/{run.id}").status_code == 404


def test_making_data_and_training(client, config):
    assert not client.get("/api/data").json()["ready"]
    assert client.post("/api/data", json={"train": 64, "other": 32}).status_code == 202
    api.job.wait(60)
    assert client.get("/api/data").json() == {"ready": True, "images": {"train": 64, "val": 32, "test": 32, "new_fonts": 32}}
    assert client.get("/api/training").json()["images_done"] == 160
    body = config.model_dump()
    assert client.post("/api/training", json=body).status_code == 202
    assert client.post("/api/training", json=body).status_code == 409
    api.job.wait(120)
    assert client.get("/api/training").json()["status"] == "done"
    assert client.delete("/api/training").json()["status"] == "done"
    assert client.post("/api/training", json={**body, "epochs": 0}).status_code == 422


def test_benchmark_file(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "BENCHMARK", tmp_path / "results.json")
    assert client.get("/api/benchmark").status_code == 404
    (tmp_path / "results.json").write_text('{"a": 1}')
    assert client.get("/api/benchmark").json() == {"a": 1}


# --- Command line


def invoke(*args):
    result = runner.invoke(main.app, [str(a) for a in args])
    return result.exit_code, result.output


def test_commands(settings, config, tmp_path):
    code, output = invoke("compare")
    assert code == 1 and "no runs yet" in output
    assert invoke("train")[0] == 1
    assert invoke("generate-data", "--n-train", 64, "--n-other", 32)[0] == 0
    path = tmp_path / "small.yaml"
    path.write_text(json.dumps(config.model_dump()))
    code, output = invoke("train", "--config", path, "--epochs", 1)
    assert code == 0 and "CER" in output and "more epochs" in output
    assert invoke("train", "--config", path, "--width", 7)[0] == 1
    run_id = store.list_runs()[0].id
    assert invoke("compare")[0] == 0
    code, output = invoke("evaluate", "--checkpoint", settings.runs / run_id / "weights.pt")
    assert code == 0 and "new fonts" in output
    assert invoke("evaluate", "--checkpoint", run_id)[0] == 0

    image = tmp_path / "line.png"
    image.write_bytes(picture())
    code, output = invoke("predict", "--image", image, "--metadata", '{"blur_sigma": 0.1}', "--decoder", "beam")
    assert code == 0 and "Quality" in output and "Language" in output
    assert invoke("predict", "--image", image, "--metadata", "{oops")[0] == 1
    assert invoke("predict", "--image", image, "--decoder", "magic")[0] == 1
    assert invoke("predict", "--image", image, "--run", "gone")[0] == 1
    assert invoke("predict", "--image", path)[0] == 1
    assert invoke("evaluate", "--checkpoint", tmp_path)[0] == 1
    assert invoke("plots", "--folder", tmp_path / "plots")[0] == 0
    assert len(list((tmp_path / "plots").glob("*.png"))) == 2


def test_benchmark(samples, config, monkeypatch, tmp_path):
    monkeypatch.setattr(model_benchmark, "RESULTS", tmp_path / "results.json")
    monkeypatch.setattr(model_benchmark, "NAMES", ("baseline_cnn", "multi_input"))
    monkeypatch.setattr(model_benchmark, "LM_WEIGHTS", (0.5,))
    monkeypatch.setattr(model_benchmark, "WIDTHS", (1, 3))
    load = model_benchmark.load_config
    small = {"width": 0.125, "epochs": 1, "lstm_layers": 1}
    monkeypatch.setattr(model_benchmark, "load_config", lambda p: load(p).model_copy(update=small))
    root = store.PRETRAINED
    first = model_benchmark.run(main.console, 2, root)
    assert [c["config"] for c in first["configs"]] == ["baseline_cnn", "multi_input"]
    assert "test_quality" not in first["configs"][0] and "test_quality" in first["heads_see_metadata"]
    assert len(list(root.iterdir())) == 2 and len(first["decoding"]["rows"]) == 8
    # A second start uses what is there.
    monkeypatch.setattr(model_benchmark, "run_experiment", None)
    assert model_benchmark.run(main.console, 2, root)["configs"] == first["configs"]


def test_a_body_that_is_not_json_gets_422_not_500(client: TestClient) -> None:
    sent = client.post("/api/read", files={"image": ("a.png", b"\x89PNG\r\n\x1a\n", "image/png")})
    assert sent.status_code == 422
    assert "input" not in sent.json()["detail"][0]
