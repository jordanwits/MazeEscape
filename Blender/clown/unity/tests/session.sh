#!/bin/bash
# session.sh : from an editor that nobody uses to a hosted Level02. Ends with stop.cs (python run.py stop.cs).
. "$(dirname "$0")/common.sh"; free
ask 'asked\|ours is running' 20 play.cs SCENE=Assets/Scenes/Menu.unity || exit 1
ask "hosting True" 90 host1.cs || exit 1; sleep 2
ask "asked for" 60 host2.cs
