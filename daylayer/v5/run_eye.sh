#!/bin/sh
# resumable: four pieces, two at a time
export B0=225
piece(){ [ -f eye/$3.mp4 ] || python3 dv_eye.py $1 $2 $3 > eye/$3.log 2>&1; }
(piece 0 180 s1; piece 360 540 s3) & (piece 180 360 s2; piece 540 717 s4) & wait
