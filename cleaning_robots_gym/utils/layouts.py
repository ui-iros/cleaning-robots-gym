"""Validation and seeded generation of static, connected grid layouts."""

from numbers import Integral


def grid_size(rows, cols):
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1
           for value in (rows, cols)):
        raise ValueError("Grid rows and columns must be positive integers.")
    return int(rows), int(cols)


def coordinate(value, rows, cols):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(part, bool) or not isinstance(part, Integral) for part in value)):
        raise ValueError("Coordinates must be integer (row, column) pairs.")
    row, col = map(int, value)
    if not (1 <= row <= rows and 1 <= col <= cols):
        raise ValueError(f"Cell {(row, col)} is outside the {rows}x{cols} grid.")
    return row, col


def neighbors(cell, rows, cols):
    row, col = cell
    return [(r, c) for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
            if 1 <= r <= rows and 1 <= c <= cols]


def validate_layout(rows, cols, dock, obstacles):
    rows, cols = grid_size(rows, cols)
    dock = coordinate(dock, rows, cols)
    cells = [coordinate(cell, rows, cols) for cell in obstacles]
    blocked = set(cells)
    if len(blocked) != len(cells):
        raise ValueError("Obstacle positions must be unique.")
    if dock in blocked:
        raise ValueError("An obstacle cannot overlap the dock.")
    reached, pending = {dock}, [dock]
    while pending:
        for cell in neighbors(pending.pop(), rows, cols):
            if cell not in blocked and cell not in reached:
                reached.add(cell)
                pending.append(cell)
    if len(reached) != rows * cols - len(blocked):
        raise ValueError("Every free cell must be reachable from the dock.")
    return tuple(sorted(blocked))


def random_layout(rows, cols, dock, count, rng):
    """Sample connected layouts without enumerating obstacle combinations.

    Try direct subsets first, then grow a connected free region for dense maps.
    The resulting distribution is not uniform over connected layouts.
    """
    rows, cols = grid_size(rows, cols)
    dock = coordinate(dock, rows, cols)
    if isinstance(count, bool) or not isinstance(count, Integral) or not 0 <= count < rows * cols:
        raise ValueError("Obstacle count must be between zero and grid area minus one.")
    candidates = [(r, c) for r in range(1, rows + 1) for c in range(1, cols + 1) if (r, c) != dock]
    for _ in range(64):
        blocked = [candidates[int(i)] for i in rng.choice(len(candidates), size=count, replace=False)]
        try:
            return validate_layout(rows, cols, dock, blocked)
        except ValueError:
            continue
    free = {dock}
    frontier = set(neighbors(dock, rows, cols))
    while len(free) < rows * cols - count:
        options = sorted(frontier)
        cell = options[int(rng.integers(len(options)))]
        frontier.remove(cell)
        free.add(cell)
        frontier.update(pos for pos in neighbors(cell, rows, cols) if pos not in free)
    return tuple(cell for cell in candidates if cell not in free)
