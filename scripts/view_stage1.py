"""Compatibility shortcut; the debug viewer now lives entirely in experiments."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    from experiments.view_stage1 import main as debug_main
    return debug_main()


if __name__ == '__main__':
    raise SystemExit(main())
