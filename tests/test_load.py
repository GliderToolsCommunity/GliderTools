import builtins
import sys
import types

import pandas as pd
import pytest

from pandas.io.formats.style import Styler

from glidertools.load import (
    seaglider_show_variables,
    voto_concat_datasets,
    voto_seaexplorer_nc,
)
from glidertools.load.seaglider import _in_notebook


filename = "./tests/data/voto_nrt.nc"
seaglider_glob = "./tests/data/p54203*.nc"

# import two times to test concat
ds1 = voto_seaexplorer_nc(filename)
ds2 = voto_seaexplorer_nc(filename)


def test_dives_column_addition():
    assert len(ds1.dives) > 1


def test_voto_concat_datasets():
    ds_concat = voto_concat_datasets([ds1, ds2])
    assert 2 * len(ds1.time) == len(ds_concat.time)


def test_seaglider_show_variables_returns_dataframe_in_cli(monkeypatch):
    monkeypatch.setattr("glidertools.load.seaglider._in_notebook", lambda: False)
    result = seaglider_show_variables(seaglider_glob)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["dims", "units", "comment"]
    assert result.index.name == "name"
    assert not result.empty
    assert not result["dims"].str.startswith("str_").any()


def test_seaglider_show_variables_accepts_file_list(monkeypatch):
    monkeypatch.setattr("glidertools.load.seaglider._in_notebook", lambda: False)
    result = seaglider_show_variables(
        ["./tests/data/p5420304.nc", "./tests/data/p5420305.nc"]
    )
    assert isinstance(result, pd.DataFrame)
    assert not result.empty


def test_seaglider_show_variables_missing_path():
    with pytest.raises(FileNotFoundError):
        seaglider_show_variables("./tests/data/does_not_exist_*.nc")


def test_seaglider_show_variables_returns_styler_in_notebook(monkeypatch):
    monkeypatch.setattr("glidertools.load.seaglider._in_notebook", lambda: True)
    styled = seaglider_show_variables(seaglider_glob)
    plain = seaglider_show_variables(seaglider_glob, style=False)

    assert isinstance(styled, Styler)
    assert isinstance(plain, pd.DataFrame)
    pd.testing.assert_frame_equal(styled.data, plain)


def test_seaglider_show_variables_explicit_style_override(monkeypatch):
    monkeypatch.setattr("glidertools.load.seaglider._in_notebook", lambda: False)
    styled = seaglider_show_variables(seaglider_glob, style=True)
    assert isinstance(styled, Styler)


def test_in_notebook_detection(monkeypatch):
    class ZMQInteractiveShell:
        pass

    class TerminalInteractiveShell:
        pass

    ColabShell = type("Shell", (), {"__module__": "google.colab._shell"})

    fake_ipython = types.ModuleType("IPython")

    fake_ipython.get_ipython = lambda: ZMQInteractiveShell()
    monkeypatch.setitem(sys.modules, "IPython", fake_ipython)
    assert _in_notebook() is True

    fake_ipython.get_ipython = lambda: ColabShell()
    assert _in_notebook() is True

    fake_ipython.get_ipython = lambda: TerminalInteractiveShell()
    assert _in_notebook() is False

    fake_ipython.get_ipython = lambda: None
    assert _in_notebook() is False

    monkeypatch.delitem(sys.modules, "IPython", raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "IPython":
            raise ImportError("IPython not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert _in_notebook() is False
