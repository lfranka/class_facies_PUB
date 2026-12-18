#!/usr/bin/env bash
# Train and test the reference model of Alaudah et al. (2019) with their official code
# (yalaudah/facies_classification_benchmark, commit aa01736), ported to PyTorch 2.7.
#
# The model is the paper's best section-based variant, "section-based + aug + skip":
#     section_train.py --arch section_deconvnet_skip --aug True   (other flags at their defaults)
# and it is tested on both test sets, inlines and crosslines (section_test.py defaults).
#
# Usage, from the project root, in any shell (the script calls the facies-ref env directly):
#     bash scripts/run_reference_benchmark.sh /path/to/facies_classification_benchmark
#
# The clone must contain data/train and data/test_once (links to data/raw/f3_benchmark/data)
# and an empty data/splits folder. The only code change is torch.load(..., weights_only=False)
# in section_test.py; the exact diff is saved with the logs.

set -euo pipefail

BENCHMARK_DIR="$(realpath "$1")"
PROJECT_DIR="$(pwd)"
PYTHON="$HOME/miniconda3/envs/facies-ref/bin/python"
EXPECTED_COMMIT="aa01736"
RUN_DIR="$PROJECT_DIR/results/reference_alaudah/$(date +%Y-%m-%d_%H%M%S)_section_deconvnet_skip"

if [ -e "$RUN_DIR" ]; then
    echo "Run folder $RUN_DIR exists; results are never overwritten." >&2
    exit 1
fi
mkdir -p "$RUN_DIR"

cd "$BENCHMARK_DIR"
commit="$(git rev-parse --short=7 HEAD)"
if [ "$commit" != "$EXPECTED_COMMIT" ]; then
    echo "Benchmark clone is at $commit, expected $EXPECTED_COMMIT." >&2
    exit 1
fi
# record exactly what was run: commit, local patch and environment
echo "$commit" > "$RUN_DIR/benchmark_commit.txt"
git diff > "$RUN_DIR/benchmark_torch27.patch"
"$PYTHON" -c "import torch, torchvision, PIL, numpy; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| Pillow', PIL.__version__, '| numpy', numpy.__version__, '| gpu', torch.cuda.get_device_name(0))" > "$RUN_DIR/environment.txt"

echo "$(date '+%F %T') training started" | tee "$RUN_DIR/train.log"
"$PYTHON" -u section_train.py --arch section_deconvnet_skip --aug True 2>&1 | tee -a "$RUN_DIR/train.log"
echo "$(date '+%F %T') training finished" | tee -a "$RUN_DIR/train.log"

# the training script saves the best-validation model in the newest runs/<time>_<arch>/ folder
model_dir="$(ls -dt runs/*_section_deconvnet_skip | head -n 1)"
model_path="$model_dir/section_deconvnet_skip_model.pkl"
echo "$BENCHMARK_DIR/$model_path" > "$RUN_DIR/model_path.txt"
cp data/splits/section_train.txt data/splits/section_val.txt "$RUN_DIR/"

echo "$(date '+%F %T') testing $model_path" | tee "$RUN_DIR/test.log"
"$PYTHON" -u section_test.py --model_path "$model_path" 2>&1 | tee -a "$RUN_DIR/test.log"
cp "$model_dir/confusion.csv" "$RUN_DIR/confusion_test1_test2_both_directions.csv"
echo "$(date '+%F %T') done" | tee -a "$RUN_DIR/test.log"
