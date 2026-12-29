# OpenBLAS as Termux has it, against one built here with threads
set -o pipefail; export DEBIAN_FRONTEND=noninteractive; L=$PREFIX/lib
(apt update; apt install -y python python-torch vulkan-loader-generic clang cmake ninja binutils) > $HOME/i 2>&1; tail -1 $HOME/i
echo needed; for f in $L/python3*/site-packages/torch/lib/libtorch_cpu.so $L/libtorch_cpu.so $L/libopenblas.so; do [ -f $f ] && { echo $f; readelf -d $f | grep NEEDED | tr -s ' ' | cut -d'[' -f2 | tr '\n' ' '; echo; }; done; nm -D $L/libtorch_cpu.so 2>/dev/null | grep -c kmpc
cat > $HOME/cfg.py <<'P'
import ctypes, sys; l = ctypes.CDLL(sys.argv[1]); l.openblas_get_config.restype = l.openblas_get_corename.restype = ctypes.c_char_p; print(l.openblas_get_config(), l.openblas_get_corename(), l.openblas_get_num_threads(), l.openblas_get_parallel())
P
python $HOME/cfg.py $L/libopenblas.so; export OMP_NUM_THREADS=4; cp $L/libopenblas.so $HOME/was.so; F=$(readlink -f $L/libopenblas.so)
echo "== as it is"; KMP_BLOCKTIME=5 python /b/small.py
curl -sL -o o.tgz https://github.com/OpenMathLib/OpenBLAS/archive/refs/tags/v0.3.34.tar.gz; echo "cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed  o.tgz" | sha256sum -c; tar xf o.tgz
[ $(uname -m) = aarch64 ] && V="ARMV8 NEOVERSEN1" || V="CORE2 HASWELL"
for t in $V; do for omp in 0 1; do S=$SECONDS; B=b$t$omp
 cmake -G Ninja -S OpenBLAS-0.3.34 -B $B -DCMAKE_BUILD_TYPE=Release -DTARGET=$t -DBUILD_SHARED_LIBS=ON -DBUILD_STATIC_LIBS=OFF -DC_LAPACK=ON -DUSE_THREAD=1 -DNUM_THREADS=16 -DUSE_OPENMP=$omp -DBUILD_TESTING=OFF -DBUILD_WITHOUT_CBLAS=OFF > $B.txt 2>&1 && ninja -C $B >> $B.txt 2>&1 || { tail -20 $B.txt; continue; }
 N=$(find $B -name 'libopenblas*.so*' -type f | head -1); echo "== $t omp=$omp built in $((SECONDS - S)) s $(ls -l $N | cut -c20-60)"; readelf -d $N | grep NEEDED | cut -d'[' -f2 | tr '\n' ' '; cp $N $F; python $HOME/cfg.py $F || continue
 for c in "5 26" "5 16" "1 16" "0 16" "0 12"; do set -- $c; echo "blocktime $1 timeout $2"; KMP_BLOCKTIME=$1 OPENBLAS_NUM_THREADS=4 OPENBLAS_THREAD_TIMEOUT=$2 timeout 120 python /b/small.py; [ $omp = 1 ] && [ "$1" = 1 ] && break; done; done; done
