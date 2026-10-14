"""Compatibility entry point; the viewer is distributed inside the package."""

import _bootstrap  # noqa: F401
from cleaning_robots_gym.viewer import PolicyViewer, main


if __name__ == "__main__":
    main()
