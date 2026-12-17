import pytest

from lento_dex.ari import ARIError, DexARI, Receipt, validate_set_grasp


def test_receipt_render_matches_pdf_format():
    r = Receipt(grasp_mode="pinch", contacts=["index", "thumb"], force_limit=True)
    assert r.render() == (
        "{'status': 'ok', 'grasp_mode': 'pinch', 'contacts': ['thumb', 'index'], "
        "'force_limit': True, 'slip': False}"
    )


@pytest.mark.parametrize(
    "args",
    [("claw", 0.5, "soft"), ("pinch", 1.5, "soft"), ("pinch", True, "soft"), ("pinch", 0.5, "hard")],
)
def test_validate_rejects(args):
    with pytest.raises(ARIError):
        validate_set_grasp(*args)


def test_validate_accepts_int_aperture():
    assert validate_set_grasp("power", 1, "firm") == ("power", 1.0, "firm")


class FakeBackend:
    def __init__(self):
        self.calls = []

    def ground(self, query):
        return [0.1, 0.2, 0.3]

    def move_pose(self, *a, **k):
        return Receipt()

    def move_delta(self, *a, **k):
        return Receipt()

    def set_grasp(self, mode, aperture, force):
        self.calls.append((mode, aperture, force))
        return Receipt(grasp_mode=mode)

    def finish(self, *a, **k):
        return Receipt()


def test_ari_exec_cell_and_errors_become_receipts():
    be = FakeBackend()
    ari = DexARI(be)
    ns = ari.namespace()
    exec("r1 = set_grasp('pinch', 0.8, 'soft')\nr2 = set_grasp('claw')\nfinish()\nr3 = move_delta(0, 0, 0.1)", ns)
    assert be.calls == [("pinch", 0.8, "soft")]
    assert ns["r2"].status == "error" and "mode" in ns["r2"].message
    assert ns["r3"].status == "error"  # after finish
    assert [s["call"] for s in ari.log] == ["set_grasp", "set_grasp", "finish", "move_delta"]
