# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

MY_ENV=paper_orchestra

# As shipped this runs the included example in datasets/example/raw_materials.
# Point these at your own materials to write your own paper.
RUN_ID="example"
RAW_MATERIALS_DIR="datasets/example/raw_materials"
TEMPLATE_DIR="templates/acs"

PYTHONUNBUFFERED=1 nohup conda run --no-capture-output -n $MY_ENV python paper_writing_cli.py \
--raw_materials_dir ${RAW_MATERIALS_DIR} \
--latex_template_dir ${TEMPLATE_DIR} \
--output_dir ./paper_output_${RUN_ID} \
--use_plotting true \
> ./paper_writing_${RUN_ID}.log 2>&1 &


