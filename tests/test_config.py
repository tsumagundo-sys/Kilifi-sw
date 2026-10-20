import pytest
from swi.config import validate, ConfigError


def good_flow():
    return {
        "problem": "flow",
        "mesh": {"dimension": 2, "lengths": [100.0, 20.0], "cells": [40, 8]},
        "conductivity": {"type": "layers_x", "interfaces": [50.0], "values": [1e-3, 1e-4]},
        "boundary": {"head": {"left": 5.0, "right": 2.0}},
    }


def test_good_config_passes():
    assert validate(good_flow())["mesh"]["dimension"] == 2


def test_numbers_written_as_text_are_accepted():
    c = good_flow()
    c["conductivity"]["values"] = ["1e-3", "1e-4"]      # how YAML reads 1e-3
    assert validate(c)["conductivity"]["values"] == [1e-3, 1e-4]


def test_unknown_problem_is_rejected():
    c = good_flow(); c["problem"] = "banana"
    with pytest.raises(ConfigError, match="problem"):
        validate(c)


def test_face_that_does_not_exist_in_1d_is_rejected():
    c = good_flow()
    c["mesh"] = {"dimension": 1, "lengths": [100.0], "cells": [40]}
    c["boundary"] = {"head": {"left": 5.0, "top": 2.0}}
    with pytest.raises(ConfigError, match="top"):
        validate(c)


def test_interface_off_a_mesh_line_is_rejected():
    c = good_flow(); c["mesh"]["cells"] = [41, 8]       # 50 / (100/41) = 20.5
    with pytest.raises(ConfigError, match="mesh line"):
        validate(c)


def test_all_errors_are_reported_together():
    c = good_flow(); c["mesh"]["lengths"] = [100.0]; c["mesh"]["cells"] = [40]
    with pytest.raises(ConfigError) as err:
        validate(c)
    assert "mesh.lengths" in str(err.value) and "mesh.cells" in str(err.value)

def test_mixed_formulation_is_accepted_in_2d():
    c = good_flow(); c["formulation"] = "mixed"
    assert validate(c)["formulation"] == "mixed"


def test_mixed_formulation_is_rejected_in_1d():
    c = good_flow(); c["formulation"] = "mixed"
    c["mesh"] = {"dimension": 1, "lengths": [100.0], "cells": [40]}
    with pytest.raises(ConfigError, match="mixed"):
        validate(c)


def test_unknown_formulation_is_rejected():
    c = good_flow(); c["formulation"] = "banana"
    with pytest.raises(ConfigError, match="formulation"):
        validate(c)