sed 's/int \*Y){$/int *Y,int shift){/;s/seed+uint64_t(s)/seed+uint64_t(s+shift)/;s/uint64_t(s+1)/uint64_t(s+shift+1)/' sim.cpp > detail.cpp
g++ -O3 -shared -fPIC detail.cpp -o detail.so
python detail.py > intervals.txt
