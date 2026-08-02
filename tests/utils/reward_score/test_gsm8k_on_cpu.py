# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re

import pytest

from verl.utils.reward_score.gsm8k import _SOLUTION_CLIP_CHARS, compute_score, extract_solution

SOLUTION = "Janet sells 16 - 3 - 4 = 9 duck eggs a day.\nShe makes 9 * 2 = $18 every day.\n#### 18"

# Text a policy keeps emitting after it has already produced '#### N'.
CHATTER = "Let me double-check the arithmetic once more to be sure the total is right. "


def _reference_extract(solution_str, method):
    """Windowless reference implementation, i.e. the semantics before the clip was introduced."""
    if method == "strict":
        solutions = re.findall("#### (\\-?[0-9\\.\\,]+)", solution_str)
        if len(solutions) == 0:
            return None
        return solutions[-1].replace(",", "").replace("$", "")

    for candidate in reversed(re.findall("(\\-?[0-9\\.\\,]+)", solution_str)):
        if candidate not in ("", "."):
            return candidate
    return None


@pytest.mark.parametrize("method", ["strict", "flexible"])
@pytest.mark.parametrize("trailing", [0, 1, _SOLUTION_CLIP_CHARS - 1, _SOLUTION_CLIP_CHARS, 4 * _SOLUTION_CLIP_CHARS])
def test_answer_survives_trailing_text(method, trailing):
    """A correct answer must stay correct no matter how much the model rambles afterwards."""
    solution_str = SOLUTION + "\n" + (CHATTER * (trailing // len(CHATTER) + 1))[:trailing]
    assert extract_solution(solution_str, method=method) == "18"
    assert compute_score(solution_str, "18", method=method) == 1.0


def test_long_trailing_text_is_not_a_false_negative():
    """Regression test for the 300-char clip silently scoring correct answers as wrong."""
    solution_str = SOLUTION + "\n" + CHATTER * 20
    assert len(solution_str) > _SOLUTION_CLIP_CHARS
    assert compute_score(solution_str, "18") == 1.0


def test_window_boundary_does_not_split_a_number():
    """Flexible mode must not return a number that the window cut in half."""
    # Lay the answer out so the window boundary falls inside '57500', leaving only '00' visible.
    tail = "z" * (_SOLUTION_CLIP_CHARS - 2)
    solution_str = "The running total is " + "y" * _SOLUTION_CLIP_CHARS + "57500" + tail
    assert solution_str[-_SOLUTION_CLIP_CHARS:].startswith("00")
    assert extract_solution(solution_str, method="flexible") == "57500"


@pytest.mark.parametrize("method", ["strict", "flexible"])
@pytest.mark.parametrize(
    "solution_str",
    [
        "",
        "no answer at all",
        SOLUTION,
        "#### 1,234",
        "#### -7.5",
        "##### 5",
        "#### 1#### 2",
        "#### 42\nOn reflection #### is not a number",
        "#### 42\n" + "filler " * 100,
        "the total is 987654321" + " ok" * 200,
        "." * 400,
    ],
)
def test_matches_windowless_reference(method, solution_str):
    """The window is an optimization only: results must equal the windowless implementation."""
    assert extract_solution(solution_str, method=method) == _reference_extract(solution_str, method)


# Note: only '' and '.' are treated as invalid answers. Other non-numeric matches such as '..'
# are still returned; widening that check is a separate behavior change and is out of scope here.
@pytest.mark.parametrize("solution_str", [".", "a . b", "  .  ", "x.y"])
def test_flexible_rejects_answers_that_are_only_punctuation(solution_str):
    """'.' is an invalid answer, so the loop must not fall through and return it."""
    assert extract_solution(solution_str, method="flexible") is None
    assert compute_score(solution_str, "42", method="flexible", format_score=0.2) == 0


def test_wrong_answer_still_scores_zero():
    """The fix must not turn wrong answers into rewards."""
    assert compute_score(SOLUTION + "\n" + CHATTER * 20, "19") == 0.0
    assert compute_score("no answer here", "18") == 0
