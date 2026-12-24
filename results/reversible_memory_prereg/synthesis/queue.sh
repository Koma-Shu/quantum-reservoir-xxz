# Registered order: R1 R2 R4 R5 R6, then R3 and R7. Two worker processes at most.
export OMP_NUM_THREADS=1
cd "$(dirname "$0")"; mkdir -p runs
if [ "$1" = a ]; then
 (cd ../numerics; python3 run.py pb --L 1024 2048 --out pb2048) > runs/R1.log 2>&1
 python3 prereg_chain.py runs/anchor.json 0.5 64 > runs/anchor_chain.log 2>&1
 for g in 0.2 0.5 1 2; do python3 prereg_chain.py runs/R2_g$g.json $g 256 > runs/R2_g$g.log 2>&1; done
 python3 prereg_chain.py runs/R4.json 0.02 192 216 240 264 288 312 336 360 384 408 432 > runs/R4.log 2>&1
 python3 prereg_chain.py runs/R5.json 0.01 320 352 384 416 448 480 > runs/R5.log 2>&1
 for g in 0.2 0.5 1 2; do python3 prereg_chain.py runs/R3_g$g.json $g 512 > runs/R3_g$g.log 2>&1; done
else
 python3 prereg_mb.py 6 1 A > runs/anchor_mb.log 2>&1
 for s in 2 3; do python3 prereg_mb.py 8 $s A,WA,W > runs/R6_s$s.log 2>&1; done
 python3 prereg_mb.py 10 1 A,WA,W > runs/R7.log 2>&1
fi
echo finished $1
