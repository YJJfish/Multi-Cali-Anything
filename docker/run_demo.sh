#!/usr/bin/env bash
# Runs the README pipeline on /data and compares the errors with Table I and II of the paper.
# STAGES selects the steps; every step keeps its results in $OUT, so they can be run one by one.
# The exit code covers the parts that work in our tests: every step ends without an error and the
# refined multi-frame focal error is at least 10 times below the input. STRICT=1 asks for all criteria.
set -eo pipefail
DATA=${DATA:-/data}
OUT=${OUT:-/out}
INPUT=${INPUT:-pixelsfm}            # pixelsfm | colmap
STAGES=${STAGES:-"gather sfm dense multi single ablation evaluate"}
# FRAMES: the frames refined one by one; by default all the frames found in $DATA/images
FRAMES=${FRAMES:-$(find "$DATA/images" -name '*.png' -printf '%f\n' 2>/dev/null | sed 's/^0*//; s/\.png$//' | sort -un || true)}
BIN=/opt/multicali/src/build/calibration
MODE=1; [ "$INPUT" = colmap ] && MODE=0
W="$OUT/$INPUT"
mkdir -p "$W/log"

# calibrate <name> <options...>
calibrate() {
    local name=$1; shift
    "$BIN" "$W/sfm" "$W/dense_features.sqlite" "$DATA/KRT" --mode "$MODE" \
        --output "$W/result/$name" "$@" > "$W/log/calib_$name.log" 2>&1
    echo "[demo] $name done"
}

for stage in $STAGES; do
    echo "[demo] stage $stage ($INPUT) $(date +%T)"
    case $stage in
        gather) python3 script/gather_images.py "$DATA/images" "$OUT/dataset" ;;
        sfm)    python3 "script/${INPUT}_batch.py" "$OUT/dataset" "$W/sfm" > "$W/log/sfm.log" 2>&1 ;;
        dense)  python3 script/extract_dense_features.py "$OUT/dataset" "$W/sfm" \
                    "$W/dense_features.sqlite" --mode "$INPUT" --overwrite 1 > "$W/log/dense.log" 2>&1 ;;
        multi)  calibrate multi ;;
        single) for f in $FRAMES; do calibrate "single_$f" --frameNames "$f"; done ;;
        ablation)
            calibrate multi_nodense --lambda3 0
            for f in $FRAMES; do calibrate "nodense_$f" --lambda3 0 --frameNames "$f"; done ;;
        evaluate) python3 docker/evaluate.py "$W" ;;
        *) echo "unknown stage $stage"; exit 2 ;;
    esac
done
