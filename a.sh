#!/bin/bash
python3 networking/yolo_zmq_detector.py \
    --host 192.168.191.99 \
    --classes "backup umbrella box " \
    --conf 0.1 \
    --show
