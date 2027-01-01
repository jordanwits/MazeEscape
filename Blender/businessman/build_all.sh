#!/bin/bash
# Everything from the CC0 base body to the finished high-detail model, in the order the parts need each other (about 45 minutes).
#   bash build_all.sh            needs cache/male_L*.npz, base_eye_*.npz, base_weights.npz, ../nurse/cache/hand_steps.npz, ../drifter/cache/hand_hi.npz and $SUIT_SCRATCH (steps of the clothes)
set -e; cd "$(dirname "$0")"; export OMP_NUM_THREADS=2; N="nice -n 10 python"; export SUIT_SCRATCH=${SUIT_SCRATCH:-"$PWD/cache/steps"}; mkdir -p "$SUIT_SCRATCH/r"
$N soft.py; $N body.py; $N stance.py                                   # body, A-pose and standing pose
$N face.py; echo final > cache/face_done.txt; $N hair.py; $N head_skin.py 4096     # head_skin reads the hairline hair.py writes
$N hands.py; $N hand_skin.py 4096; $N gadgets.py 2048                  # hands, watch, ring, earpiece
$N shoes.py; $N shoes_tex.py                                           # shoes_a.npz is what the trousers fall on
$N trousers.py all; $N belt.py mesh tex; $N slim.py; $N tools/legs_clear.py        # slim.py takes the flare out of the legs
$N shirt.py; $N tie.py; $N shirt.py collar parts --coarse; $N tie.py --coarse
$N jacket.py; $N check_layers.py trousers shirt tie jacket             # again after every change to shirt, tie or trousers
bash assemble.sh 4096 paint
