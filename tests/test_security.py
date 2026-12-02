"""Loading weights must never run code from the file (issue #2, CWE-502), and
the release download must match its pinned hash."""
import hashlib
import io
import os
import pickle
import zipfile

import pytest

import chessimg2pos.v2.weights as weights


class _Payload:
    """Unpickles as open(marker, "w"): if the marker file exists, unpickling ran code."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def test_pt_checkpoint_carrying_code_is_rejected(tmp_path):
    torch = pytest.importorskip("torch")
    marker = tmp_path / "payload_ran"
    path = tmp_path / "evil.pt"
    torch.save({"board_config": {}, "board": {}, "locator": None, "note": _Payload(str(marker))}, path)

    with pytest.raises(pickle.UnpicklingError):
        weights.load_predictor(str(path))
    assert not marker.exists()

    # control: the payload is live, so the check above is not vacuous
    # (unsafe load on purpose, only here, on a file this test just wrote)
    torch.load(path, weights_only=False)
    assert marker.exists()


def test_training_checkpoint_still_loads(tmp_path):
    torch = pytest.importorskip("torch")
    from chessimg2pos.v2.model import BoardNet, LocatorNet
    from chessimg2pos.v2.predictor import PredictorV2

    board = BoardNet("resnet18", pretrained=False, d=32, layers=1, heads=2)
    loc = LocatorNet(pretrained=False, outputs=8)
    opt = torch.optim.AdamW(list(board.parameters()) + list(loc.parameters()))
    path = tmp_path / "last.pt"
    # same layout as tools/train_v2.py writes (last.pt also carries the optimizer)
    torch.save({"board": board.state_dict(), "locator": loc.state_dict(), "board_config": board.config,
                "locator_config": loc.config, "opt": opt.state_dict(), "step": 1}, path)

    pred = weights.load_predictor(str(path))
    assert isinstance(pred, PredictorV2) and pred.loc is not None


def _release_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("board.onnx", b"board")
        z.writestr("locator.onnx", b"locator")
    return buf.getvalue()


class _Response:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, size):
        for i in range(0, len(self.body), size):
            yield self.body[i:i + size]


@pytest.fixture
def fake_release(monkeypatch, tmp_path):
    requests = pytest.importorskip("requests")
    body = _release_zip()
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Response(body))
    monkeypatch.setattr(weights, "CACHE", str(tmp_path / "cache" / "v2"))
    return body


def test_download_rejects_zip_with_wrong_hash(fake_release):
    with pytest.raises(RuntimeError, match="SHA-256"):
        weights.download_v2_onnx(verbose=False)
    # nothing extracted, nothing cached, temp files cleaned up
    assert os.listdir(os.path.dirname(weights.CACHE)) == []


def test_download_accepts_zip_with_pinned_hash(fake_release, monkeypatch):
    monkeypatch.setattr(weights, "V2_ONNX_SHA256", hashlib.sha256(fake_release).hexdigest())
    cache = weights.download_v2_onnx(verbose=False)
    assert sorted(os.listdir(cache)) == ["board.onnx", "locator.onnx"]
