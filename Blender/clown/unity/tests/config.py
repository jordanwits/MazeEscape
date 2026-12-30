"""The one place that says where the Clown's tests write (films, logs, backups). Everything else asks here.
Never a folder of another session. "python config.py" prints it, for the shell scripts."""
import os

SCRATCH = os.environ.get("CLOWN_SCRATCH", "C:/Users/jorda/AppData/Local/Temp/claude/s/575029535153/scratchpad/unity")
PROJECT = "H:/Unity/Maze Escape"

if __name__ == "__main__":
    os.makedirs(SCRATCH, exist_ok=True)
    print(SCRATCH)
