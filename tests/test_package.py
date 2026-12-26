from importlib.metadata import version

import neurocore


def test_installed():
    assert version("neurocore") == neurocore.__version__
