#!/bin/bash
# the sculpt from the garments, head and hands as they are now -> ../Drifter_HighPoly.blend, about 5 minutes. present.py build shows it
cd "$(dirname "$0")"; set -e; V=$(python -c "import view; print(view.level())"); N="nice -n $V python"; T0=$SECONDS
$N posed.py; $N parts.py trim; $N hipoly_skin.py; $N hipoly_fine.py
nice -n $V /h/blender/blender.exe --background --factory-startup --threads 2 --python hipoly.py -- "${1:-$(pwd -W)/../Drifter_HighPoly.blend}" 2>&1 | grep -E "HIPOLY|Error|Traceback"; echo "sculpt $((SECONDS-T0))s"
