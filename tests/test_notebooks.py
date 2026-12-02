"""Each notebook runs on its own: it sets up the machine, and it saves what it makes to the Hub. No network, no model.

    python -m tests.test_notebooks

Reads the notebook files and runs nothing in them. For run_experiment, cut_sweep_training, ask_only and
evaluate_checkpoints it checks that

  - every code cell is valid Python (shell and magic lines aside) and no two cells share an id
  - BRANCH and HUB_REPO are set in one settings cell, before the cells that use them
  - the machine is set up before the project's code is used: the clone cell, the install cell and the token cell
    all come before the first cell that imports from src
  - what the notebook makes is pushed to the Hub: by the cell that does the work or a cell after it, and by a
    last save cell under "Save it off the machine"; a run_experiment run that stops part way is pushed too

and that download_checkpoint clones the repo on a machine that does not have it.

For cut_sweep_training it also runs the two settings cells (plain Python) once per persona and card and checks that
the first code cell holds the four choices and nothing else, that one persona's settings files come out and exist,
that the adapter they start from is the run the cell's comment names at the step asked for, that a mistyped choice
is refused with the options, and that the adapter is named and fetched before the check and run cells.

It also runs each of its cells alone in an empty session, as after a restart, and checks that every cell that needs an
earlier one stops with a sentence naming the cells to run (not a NameError), and that the GPU cell refuses a CARD
bigger than the machine's card and names the right one.
"""
import ast
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# notebook -> the text that marks the cell doing the work
WORK = {"run_experiment.ipynb": "rows = run(cfg",
        "cut_sweep_training.ipynb": "from src.pipeline import run",
        "ask_only.ipynb": "A.ask_runs(RUN, STEPS",
        "evaluate_checkpoints.ipynb": "ES.evaluate(RUN, STEPS"}
PUSH = re.compile(r"\bpush_(run|folder)\(")
USES_SRC = re.compile(r"^\s*(from src[ .]|import src\b)", re.M)


def _cells(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))["cells"]


def _code(cells):
    return [(i, "".join(c["source"])) for i, c in enumerate(cells) if c["cell_type"] == "code"]


def _first(code, test, name, what):
    hits = [i for i, s in code if test(s)]
    assert hits, f"{name}: no cell with {what}"
    return hits[0]


def test_every_code_cell_is_python_and_ids_are_unique():
    for name in [*WORK, "download_checkpoint.ipynb"]:
        cells = _cells(name)
        ids = [c.get("id") for c in cells]
        assert len(ids) == len(set(ids)), f"{name}: two cells share an id"
        for i, source in _code(cells):
            plain = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("!", "%")))
            try:
                ast.parse(plain)
            except SyntaxError as err:
                raise AssertionError(f"{name} cell {i + 1}: {err}")
    print("  five notebooks: every code cell parses, every id is its own")


def test_the_machine_is_set_up_before_the_code_is_used():
    for name in WORK:
        code = _code(_cells(name))
        settings = _first(code, lambda s: re.search(r"^BRANCH = ", s, re.M) and re.search(r"^HUB_REPO = ", s, re.M),
                          name, "BRANCH and HUB_REPO")
        clone = _first(code, lambda s: '"git", "clone"' in s and "run_me.py" in s, name, "the clone")
        install = _first(code, lambda s: "%pip install -q -r requirements.txt" in s, name, "the install")
        token = _first(code, lambda s: "getpass.getpass(" in s and "HF_TOKEN" in s, name, "the token prompt")
        uses = _first(code, lambda s: USES_SRC.search(s), name, "an import from src")
        assert settings < clone < install < uses and token < uses, (name, settings, clone, install, token, uses)
    print("  settings, then clone, install and token, then the first import from src: in all four")


def test_what_a_notebook_makes_is_pushed_to_the_hub():
    for name, marker in WORK.items():
        cells = _cells(name)
        code = _code(cells)
        work = _first(code, lambda s: marker in s, name, f"the work ({marker})")
        pushes = [i for i, s in code if PUSH.search(s)]
        assert any(p >= work for p in pushes), f"{name}: nothing is pushed after the work"
        heading = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown"
                   and "".join(c["source"]).startswith("## Save it off the machine")]
        assert len(heading) == 1 and heading[0] > work, f"{name}: no 'Save it off the machine' section after the work"
        assert any(p > heading[0] for p in pushes), f"{name}: the save section pushes nothing"
    # the two that write an output folder beside a run push it as soon as it is written
    code = _code(_cells("evaluate_checkpoints.ipynb"))
    source = next(s for _, s in code if "ES.evaluate(RUN, STEPS" in s)
    assert "push_folder(out_dir, HUB_REPO)" in source, "evaluate_checkpoints: the cell that asks does not push its folder"
    # ask_only asks several runs in one call (src.ask_only.ask_runs), which pushes each run's folder when it is
    # written, without stopping the runs after it; tests.test_ask_only_notebook runs the cells and counts the pushes
    ask = next(s for _, s in _code(_cells("ask_only.ipynb")) if "A.ask_runs(RUN, STEPS" in s)
    assert "hub_repo=HUB_REPO" in ask, "ask_only: the Ask cell does not name the Hub repo"
    runs = (ROOT / "src" / "ask_only.py").read_text(encoding="utf-8").split("\ndef ask_runs(")[1].split("\ndef ")[0]
    assert 'push_folder(j["out_dir"], hub_repo, root=root, stop_on_error=False)' in runs
    # a training run that stops part way is saved before its error is shown, so a Run All that ends there loses nothing
    run_cell = next(s for _, s in _code(_cells("run_experiment.ipynb")) if "rows = run(cfg" in s)
    assert "except Exception:" in run_cell and "push_run(rid, HUB_REPO)" in run_cell and run_cell.rstrip().endswith("raise")
    print("  the work cell pushes, and a save section after it pushes again: in all four")


def test_the_download_notebook_clones_the_repo_when_it_is_missing():
    code = _code(_cells("download_checkpoint.ipynb"))
    assert any(re.search(r"^BRANCH = ", s, re.M) for _, s in code)
    setup = next(s for _, s in code if "def find_repo_root" in s)
    assert '"git", "clone", "-b", BRANCH' in setup and "if ROOT is None" in setup
    print("  download_checkpoint: no repo here means a clone of BRANCH, not a stop")


def _sweep_settings(persona=None, step=None, card=None):
    """The names the two cut_sweep_training settings cells define, with PERSONA, ADAPTER_STEP or CARD set first.
    Returns (names, the two cells' source, what the second cell printed)."""
    code = _code(_cells("cut_sweep_training.ipynb"))
    choices = next(s for _, s in code if re.search(r"^PERSONA = ", s, re.M))
    rest = next(s for _, s in code if re.search(r"^CONFIG_FILES = ", s, re.M))
    for name, value in (("PERSONA", persona), ("ADAPTER_STEP", step), ("CARD", card)):
        if value is not None:
            choices, n = re.subn(rf"^{name} = .*$", f"{name} = {value!r}", choices, count=1, flags=re.M)
            assert n == 1, name
    names, said = {}, io.StringIO()
    with contextlib.redirect_stdout(said):
        exec(choices, names)
        exec(rest, names)
    names["_said"] = said.getvalue()
    return names, choices + "\n" + rest


def test_the_cut_sweep_notebook_trains_one_persona_from_a_chosen_step():
    from src.experiments import source_adapter

    # the first code cell is the four choices and nothing else, so there is one small place to choose in
    code = _code(_cells("cut_sweep_training.ipynb"))
    chosen = [t.id for node in ast.parse(code[0][1]).body for t in getattr(node, "targets", [])]
    assert chosen == ["PERSONA", "ADAPTER_STEP", "CARD", "MIXES"] and len(ast.parse(code[0][1]).body) == 4, chosen
    names, source = _sweep_settings()
    assert names["PERSONA"] == "a_inverse" and names["ADAPTER_RUN"] is None and names["ADAPTER_STEP"] == 1500
    assert "persona      a_inverse" in names["_said"] and "step 1500" in names["_said"] and "9: w75_c25" in names["_said"]
    for bad in (dict(persona="a-inverse"), dict(card="L4"), dict(step="1500")):      # a mistyped choice says the options
        try:
            _sweep_settings(**bad)
            raise RuntimeError(f"{bad} was accepted")
        except AssertionError as err:
            assert "is not" in str(err), str(err)
    assert len(names["CONFIG_FILES"]) == len(names["MIXES"]) == 9
    assert all("persona_a_inverse/cut_sweep_a_inverse_" in f for f in names["CONFIG_FILES"]), "not A-inverse alone"
    assert names["SWEEP"] == "cut_sweep_a_inverse_from1500"
    # the source runs the cell's comment names, one per persona
    named = dict(re.findall(r"^#   (\w+) +(\d{8}-\d{6}_\S+)$", source, re.M))
    personas = sorted(p.name[len("persona_"):] for p in (ROOT / "configs/qwen/minimum_threshold_one_persona/cut_sweep").glob("persona_*"))
    assert sorted(named) == personas and len(personas) == 8, (sorted(named), personas)
    for persona in personas:
        for card in ("16gb", "24gb", "40gb", "80gb"):
            names, _ = _sweep_settings(persona, card=card)
            files = names["CONFIG_FILES"]
            assert all((ROOT / f).exists() for f in files), (persona, card, [f for f in files if not (ROOT / f).exists()])
            assert source_adapter(files) == (named[persona], 1500), (persona, card)
        names, _ = _sweep_settings(persona, step=1000)
        assert source_adapter(names["CONFIG_FILES"], names["ADAPTER_RUN"], names["ADAPTER_STEP"]) == (named[persona], 1000)
        assert names["SWEEP"] == f"cut_sweep_{persona}_from1000"
        assert source_adapter(names["CONFIG_FILES"], "20261106-152354", None) == ("20261106-152354", 1500)
    # two personas in one list have two source runs: refused unless the run is named
    a, _ = _sweep_settings("a_inverse")
    b, _ = _sweep_settings("b_inverse")
    try:
        source_adapter(a["CONFIG_FILES"] + b["CONFIG_FILES"])
        raise AssertionError("two personas' sweeps were given one adapter")
    except ValueError as err:
        assert "ADAPTER_RUN" in str(err)
    # the adapter is named and fetched before the check and the run
    code = _code(_cells("cut_sweep_training.ipynb"))
    adapter = _first(code, lambda s: "ADAPTER = {" in s and "DL.fetch_run(HUB_REPO" in s and "source_adapter(" in s,
                     "cut_sweep_training.ipynb", "the adapter cell")
    check = _first(code, lambda s: "branch_checkpoint(cfg)" in s, "cut_sweep_training.ipynb", "the check")
    run = _first(code, lambda s: "from src.pipeline import run" in s, "cut_sweep_training.ipynb", "the run")
    assert adapter < check < run
    print("  eight personas, four cards: one persona's nine files, the source run its comment names, the step asked for")


def test_a_cell_run_out_of_order_says_which_cells_to_run():
    code = _code(_cells("cut_sweep_training.ipynb"))
    settings = next(i for i, s in code if re.search(r"^CONFIG_FILES = ", s, re.M))
    stopped, here = 0, os.getcwd()
    os.chdir(tempfile.mkdtemp())            # a restarted session starts outside the repo folder
    try:
        for i, source in code:
            if i < settings or source.startswith(("!nvidia-smi", "# Confirm the kernel can import")):
                continue                    # the choices, and the two cells that need nothing before them
            plain = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("!", "%")))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(plain, {})
                raise AssertionError(f"cell {i + 1} ran in an empty session")
            except RuntimeError as err:
                assert "restarted session" in str(err), (i + 1, str(err))
                if i == settings:
                    assert "Choose what to run" in str(err) and "PERSONA, ADAPTER_STEP, CARD, MIXES" in str(err), str(err)
                stopped += 1
    finally:
        os.chdir(here)
    assert stopped == len(code) - 3, (stopped, len(code))
    print(f"  {stopped} cells, each run alone in an empty session: every one names the cells to run first")


def _gpu_cell(card, vram_gb):
    """What the GPU cell prints with CARD = `card` on a machine whose card has `vram_gb` GB."""
    names, _ = _sweep_settings(card=card)
    cell = next(s for _, s in _code(_cells("cut_sweep_training.ipynb")) if "get_device_properties" in s)
    fake = types.SimpleNamespace(__version__="test", cuda=types.SimpleNamespace(
        is_available=lambda: True, get_device_name=lambda i: "test card", is_bf16_supported=lambda: True,
        get_device_properties=lambda i: types.SimpleNamespace(total_memory=vram_gb * 1024 ** 3)))
    real, said = sys.modules.get("torch"), io.StringIO()
    sys.modules["torch"] = fake
    try:
        with contextlib.redirect_stdout(said):
            exec(cell, names)
    finally:
        if real is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = real
    return said.getvalue()


def test_the_gpu_cell_checks_card_against_the_machine():
    for card, vram in (("16gb", 15.9), ("24gb", 22.5), ("40gb", 39.6), ("80gb", 79.3)):     # what each card reports
        assert f'CARD = "{card}" is the right choice' in _gpu_cell(card, vram), (card, vram)
    assert 'room for CARD = "40gb"' in _gpu_cell("24gb", 39.6)                               # smaller file: runs, and says so
    for card, vram, wanted in (("80gb", 39.6, 'Set CARD = "40gb" in the first cell'), ("40gb", 22.5, 'Set CARD = "24gb"'),
                               ("16gb", 10.0, "smaller than every card")):
        try:
            _gpu_cell(card, vram)
            raise AssertionError(f"CARD {card} was accepted on a {vram} GB card")
        except RuntimeError as err:
            assert wanted in str(err), str(err)
    print("  the GPU cell: the matching card passes, a smaller file is allowed with a note, a bigger one is refused")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all notebook checks passed")
