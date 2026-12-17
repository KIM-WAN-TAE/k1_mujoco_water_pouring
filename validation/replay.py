"""Replay released commands and check sensor frames and task completion."""
import runpy
import sys
import policy
from policy.common.paths import DATASET


def main():
    tools = DATASET / 'tools'
    sys.path.insert(0, str(tools))
    runpy.run_path(str(tools / 'check_replay.py'), run_name='__main__')


if __name__ == '__main__':
    main()
