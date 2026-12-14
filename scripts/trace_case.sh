OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
OMP_PROC_BIND=close OMP_PLACES=cores \
./parallel_bfs_trace data/$1.txt 0