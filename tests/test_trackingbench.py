import json

import pytest

from trackingbench import evaluate, prompts

QUERY = {"id": "src/clip/p0001/r00000/f00010", "width": 641, "height": 481,
         "prompt": "Find A.\n* " + prompts.RULES["pixels"].format(width=641, height=481) + "\n\nOutput\n* "
                   + prompts.ANSWERS["pixels"].format() + "\n"}


def truth(x=320.0, y=240.0, occluded=False):
    return {"id": QUERY["id"], "x": x, "y": y, "occluded": occluded, "width": 641, "height": 481}


def test_a_perfect_answer_scores_full_marks_and_a_missing_one_scores_nothing():
    perfect = evaluate.score([truth()], [{"id": QUERY["id"], "x": 320.0, "y": 240.0, "occluded": False}])
    assert (perfect["aj"], perfect["apd"], perfect["oa"], perfect["epe"]) == (100.0, 100.0, 100.0, 0.0)
    missing = evaluate.score([truth()], [])
    assert (missing["aj"], missing["apd"], missing["oa"], missing["epe"], missing["answered"]) == (0.0, 0.0, 0.0, 32.0, 0)


def test_an_occluded_target_answered_occluded_is_right():
    result = evaluate.score([truth(None, None, True)], [{"id": QUERY["id"], "x": None, "y": None, "occluded": True}])
    assert result["oa"] == 100.0


def test_distances_use_the_tapvid_256_scale():
    # 2.5 px right on a 641-px-wide frame is 2.5 * 255 / 640 = 0.996 px at the metric scale: within 1 px
    result = evaluate.score([truth()], [{"id": QUERY["id"], "x": 322.5, "y": 240.0, "occluded": False}])
    assert result["d_1"] == 100.0


def test_pixel_answers_are_read_from_json_in_a_code_fence():
    text = "Reasoning first.\n```json\n" + json.dumps({"targets": [{"id": QUERY["id"], "x": 10, "y": 20, "occluded": False}]}) + "\n```"
    assert prompts.parse(text, QUERY) == {"id": QUERY["id"], "x": 10.0, "y": 20.0, "occluded": False}


def test_norm1000_answers_become_pixels_and_the_prompt_asks_for_them():
    text = json.dumps({"targets": [{"id": QUERY["id"], "point_2d": [500, 250], "occluded": False}]})
    assert prompts.parse(text, QUERY, "norm1000") == {"id": QUERY["id"], "x": 320.5, "y": 120.25, "occluded": False}
    asked = prompts.prompt(QUERY, "norm1000")
    assert "point_2d" in asked and "native target-image pixels" not in asked


def test_a_malformed_answer_is_never_read_as_occluded():
    for text in ("no json here", json.dumps({"x": 1, "y": 2}), json.dumps({"id": QUERY["id"], "x": None, "y": 2, "occluded": False})):
        with pytest.raises(ValueError):
            prompts.parse(text, QUERY)
