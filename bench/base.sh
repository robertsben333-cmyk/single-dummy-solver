#!/data/data/com.termux/files/usr/bin/bash
# Inside termux-docker: Python and its packages as they run on Android, the ones that Termux does not have built from source. Nothing of ours is in here,
# so the result may be kept in the cache of a public repository; the name of that cache follows from this file.
set -eo pipefail; export DEBIAN_FRONTEND=noninteractive
for i in 1 2 3; do apt-get update -q && break; sleep 5; done
O='-o Dpkg::Options::=--force-confnew'; apt-get -y -q $O upgrade 2>&1 | tail -2
apt-get -y -q $O install python python-pip python-numpy python-scipy python-torch python-pandas 2>&1 | tail -2
apt-get -y -q $O install clang cmake ninja rust maturin binutils openssl-tool vulkan-loader-generic 2>&1 | tail -2
export ANDROID_API_LEVEL=24 PIP_DISABLE_PIP_VERSION_CHECK=1
pip install -q setuptools wheel scikit-build-core pathspec pyproject-metadata setuptools-scm hatchling 2>&1 | tail -2
pip install lightgbm==4.7.0 --no-binary lightgbm --no-build-isolation --config-settings=cmake.define.USE_OPENMP=OFF 2>&1 | tail -3
pip install pydantic==2.13.4 pydantic-core==2.46.4 fastapi==0.168.3 starlette==1.11.2 uvicorn==0.58.0 python-multipart==0.0.37 PyYAML==6.0.5 2>&1 | tail -25          # pydantic-core is Rust: this takes five minutes
python -c 'import sys, torch, numpy, pandas, lightgbm, pydantic, fastapi, uvicorn, yaml, multipart; print(sys.version, torch.__version__, numpy.__version__, pandas.__version__, lightgbm.__version__, pydantic.VERSION)'
# torch carries its own OpenMP: a second one in the same program ends it at once, hence lightgbm without
python -c 'import torch, numpy as np, lightgbm as l; torch.rand(900, 900) @ torch.rand(900, 900); x = np.random.rand(500, 4); b = l.train(dict(verbose=-1), l.Dataset(x, x[:, 0]), 5); print("together", l.Booster(model_str=b.model_to_string()).predict(x[:2]))'
