set -eu
export OPENBLAS_NUM_THREADS=1
mkdir -p out
g++ -O3 -shared -fPIC sim.cpp -o sim.so
python large.py
python bounds.py
python exact.py
python joint.py
python audit.py
python verify.py
bash replay.sh
python plot.py
