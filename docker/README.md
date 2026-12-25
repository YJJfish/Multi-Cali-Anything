# Demo in Docker

`Dockerfile.demo` adds a compiled `calibration`, the scripts and the S2DNet weights to the image of the
`Dockerfile` in the root of the repository. It then runs the README pipeline on eight frames without a screen
and compares the errors with Tables I and II of the paper.

```
docker build -t calibration:1.0 .                                # about 30 minutes
docker build -f docker/Dockerfile.demo -t multicali:demo .
python3 docker/fetch_multiface.py <data>                         # 0.95 GB
mkdir -p <out>                                                   # about 6 GB, about one hour
docker run --rm --gpus all --shm-size=8g --user "$(id -u):$(id -g)" \
    -v <data>:/data:ro -v <out>:/out multicali:demo
```

- `-e STAGES="multi evaluate"` runs only some steps (`gather sfm dense multi single ablation evaluate`).
- `-e INPUT=colmap` uses COLMAP models. Check first that `sparse/0` is the large model of each frame.
- `python3 docker/fetch_multiface.py <data> 021900 021921 ...` fetches other frames.
- The demo prints each criterion and `PASS` or `FAIL`. Its exit code only covers the working part: every step
  ends without an error, and (c) is met. `-e STRICT=1` asks for all criteria.

## Data

The images and the KRT file come from the [Multiface dataset](https://github.com/facebookresearch/multiface)
(subject 6795937, expression E057), licence CC BY-NC 4.0. They show a real person: neither the repository nor the
Docker image contains any of them, and they should not be published with results.

The S2DNet weights ([S2DNet-Minimal](https://github.com/germain-hug/S2DNet-Minimal), MIT) are read from a public
Kaggle copy, because the original link is not available any more. The SHA-256 is checked. The SuperPoint and
SuperGlue weights come with hloc and are for non-commercial research only.
