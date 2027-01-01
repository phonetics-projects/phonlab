import warnings
from pathlib import Path

import pytest

import phonlab as phon

AUDIO = Path(phon.__file__).parent / "data" / "example_audio"


@pytest.fixture(scope="module")
def speech():
    return phon.loadsig(str(AUDIO / "im_twelve.wav"), chansel=[0])


def test_rlpc_warns_above_8000(speech):
    with pytest.warns(UserWarning, match="shouldn't be higher than 8000 Hz") as record:
        phon.RLPC_formants(*speech, tf=9000)
    assert record[0].filename == __file__


def test_rlpc_no_warning_at_8000(speech):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        phon.RLPC_formants(*speech, tf=8000)
