#!/bin/bash
# copyin.sh <fbx dir> <texture dir>
A="/h/Unity/Maze Escape/Assets/Characters/Jailor"
for f in "$1/"*.fbx; do b=$(basename "$f"); if [[ "$b" == *@* ]]; then cp "$f" "$A/Animations/"; else cp "$f" "$A/Models/"; fi; done
cp "$1/JailorClips.json" "$A/Animations/"; [ -n "$2" ] && cp "$2/"Jailor_*_{BaseColor,Normal,MetallicSmoothness}.png "$A/Textures/"; ls "$A"/* | wc -l
