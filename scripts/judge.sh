echo "========== Thread number = 4 =========="
for c in 7 8 9 11
do
    echo "========== Case: $c =========="

    OMP_DYNAMIC=FALSE \
    OMP_PROC_BIND=close \
    OMP_PLACES=cores \
    OMP_NUM_THREADS=4 \
    ./parallel_bfs data/G$c.txt 0
done
