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

_SOLUTION_CLIP_CHARS = 300

_STRICT_PATTERN = re.compile("#### (\\-?[0-9\\.\\,]+)")
_FLEXIBLE_PATTERN = re.compile("(\\-?[0-9\\.\\,]+)")
_INVALID_ANSWERS = ("", ".")


def _last_answer(solution_str, method):
    """Extract the last answer from ``solution_str``, returning ``(answer, start_offset)``.

    ``start_offset`` is the index the answer was matched at, or -1 when there is no answer.
    """
    if method == "strict":
        # this also tests the formatting of the model
        match = None
        for match in _STRICT_PATTERN.finditer(solution_str):
            pass
        if match is None:
            return None, -1
        # take the last solution
        return match.group(1).replace(",", "").replace("$", ""), match.start()

    match = None
    # find the last number that is not '.'
    for candidate in _FLEXIBLE_PATTERN.finditer(solution_str):
        if candidate.group(1) not in _INVALID_ANSWERS:
            match = candidate
    if match is None:
        # no reward is there is no answer
        return None, -1
    return match.group(1), match.start()


def extract_solution(solution_str, method="strict"):
    assert method in ["strict", "flexible"]

    # Optimization: regular expression matching on very long strings can be slow, and for math
    # problems the final answer is usually at the end, so match the last _SOLUTION_CLIP_CHARS
    # characters first. This is only a FAST PATH, never a truncation: a model that keeps
    # generating after its answer would otherwise be scored as wrong, and a match sitting on the
    # left edge of the window may have been cut in half. Both cases fall back to the full string,
    # which makes the result identical to matching without the window.
    if len(solution_str) > _SOLUTION_CLIP_CHARS:
        final_answer, start = _last_answer(solution_str[-_SOLUTION_CLIP_CHARS:], method)
        if final_answer is not None and start > 0:
            return final_answer

    final_answer, _ = _last_answer(solution_str, method)
    return final_answer


def compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0):
    """The scoring function for GSM8k.

    Reference: Trung, Luong, et al. "Reft: Reasoning with reinforced fine-tuning." Proceedings of the 62nd Annual
    Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 2024.

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    answer = extract_solution(solution_str=solution_str, method=method)
    if answer is None:
        return 0
    else:
        if answer == ground_truth:
            return score
        else:
            return format_score
