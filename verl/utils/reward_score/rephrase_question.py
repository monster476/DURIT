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

def extract_solution(solution_str):
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution

def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    ori_question = extra_info["question"]
    # answer = extract_solution(extra_info["answer"])
    answer = extra_info["answer"]
    reward1 = float(ground_truth)
    
    cheat_keywords = [
        '\\box{', '\\fbox{', 'answer', str(answer)
    ]

    # 检查是否有关键词出现在 solution_str 中，但不在 ori_question 中
    def has_cheating_keywords(keywords, solution, original):
        for key in keywords:
            if (key in solution) and (key not in original):
                return True
        return False

    if has_cheating_keywords(cheat_keywords, solution_str, ori_question):
        reward1 = 0.0  # 作弊惩罚

    return reward1
