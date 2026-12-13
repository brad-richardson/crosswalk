"""The engine's numba decorator and its disk-cache opt-in (``crosswalk_engine._jit``).

``test_package.py`` runs the opt-in end to end in fresh processes; these check its rules
in this one: where numba could write, and what happens when it can't.
"""

import os
import sys
import warnings

import pytest
from numba.core import config

from crosswalk_engine import _jit

needs_permissions = pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs POSIX permissions, not root",
)


@pytest.fixture
def places(tmp_path, monkeypatch):
    """No NUMBA_CACHE_DIR, no deployment locators, and a user cache folder under tmp_path."""
    _jit._cache_usable.cache_clear()
    monkeypatch.setattr(config, "CACHE_DIR", "")
    monkeypatch.setattr(config, "CACHE_LOCATOR_CLASSES", "")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "user-cache"))
    yield tmp_path
    _jit._cache_usable.cache_clear()


def _read_only(folder):
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o500)
    return folder


def _module_in(folder):
    folder.mkdir(parents=True, exist_ok=True)
    module = folder / "module.py"
    module.write_text("")
    return str(module)


def test_the_engine_sets_the_cache_itself():
    with pytest.raises(TypeError, match="sets numba's cache itself"):
        _jit.njit(cache=True)


def test_a_compiled_function_gives_the_same_answer_cached_or_not(places, monkeypatch):
    def add_one(x):
        return x + 1

    monkeypatch.setenv(_jit.CACHE_ENV, "1")
    monkeypatch.setattr(config, "CACHE_DIR", str(places / "numba"))
    assert _jit.njit(add_one)(1) == _jit.njit(fastmath=False)(add_one)(1) == 2
    monkeypatch.delenv(_jit.CACHE_ENV)
    assert _jit.njit(add_one)(1) == 2


def test_locators_the_deployment_chose_are_trusted(places, monkeypatch):
    monkeypatch.setattr(config, "CACHE_LOCATOR_CLASSES", "a.Locator")
    assert _jit._cache_usable(str(places / "nowhere" / "module.py"))


def test_numba_cache_dir_is_used_when_writable(places, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", str(places / "numba"))
    assert _jit._cache_usable(_module_in(places / "code"))
    assert (places / "numba").is_dir()


@needs_permissions
def test_a_module_on_disk_may_cache_beside_itself(places):
    _read_only(places / "user-cache")
    module = _module_in(places / "code")
    assert _jit._cache_usable(module)
    assert (places / "code" / "__pycache__").is_dir()


@needs_permissions
def test_nowhere_to_write_warns_once_and_compiles_in_memory(places):
    _read_only(places / "user-cache")
    module = _module_in(places / "code")
    _read_only(places / "code")
    with pytest.warns(RuntimeWarning, match="compiling module.py in memory instead"):
        assert not _jit._cache_usable(module)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not _jit._cache_usable(module)  # remembered: no second warning


@needs_permissions
def test_a_zipped_module_uses_only_the_users_cache_folder(places, monkeypatch):
    """numba ignores NUMBA_CACHE_DIR for code imported from a zip."""
    monkeypatch.setattr(config, "CACHE_DIR", str(places / "numba"))
    in_zip = str(places / "engine.zip" / "crosswalk_engine" / "module.py")
    _read_only(places / "user-cache")
    with pytest.warns(RuntimeWarning, match="can write none of"):
        assert not _jit._cache_usable(in_zip)
    assert not (places / "numba").exists()
    _jit._cache_usable.cache_clear()
    (places / "user-cache").chmod(0o700)
    assert _jit._cache_usable(in_zip)
