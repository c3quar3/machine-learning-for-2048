from enum import Enum
from random import choice, random


class GameState(Enum):
    RUNNING = 0
    FINISHED = 1


class Core_2048:
    BOARD_SIZE = 4

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = GameState.RUNNING
        self._tiles = [[0 for _ in range(self.BOARD_SIZE)] for _ in range(self.BOARD_SIZE)]
        self._score = 0
        self.add_tile()
        self.add_tile()
        return self._tiles

    @staticmethod
    def collapse(line):
        non_zero = [value for value in line if value != 0]
        collapsed = []
        points = 0

        i = 0
        while i < len(non_zero):
            if i + 1 < len(non_zero) and non_zero[i] == non_zero[i + 1]:
                merged = non_zero[i] * 2
                collapsed.append(merged)
                points += merged
                i += 2
            else:
                collapsed.append(non_zero[i])
                i += 1

        collapsed.extend([0] * (len(line) - len(collapsed)))
        return collapsed, points

    def _get_row(self, row_index):
        return self._tiles[row_index]

    def _set_row(self, row_index, row):
        self._tiles[row_index] = row

    def _get_col(self, col_index):
        return [self._tiles[row][col_index] for row in range(self.BOARD_SIZE)]

    def _set_col(self, col_index, col):
        for row in range(self.BOARD_SIZE):
            self._tiles[row][col_index] = col[row]

    def _get_empty_cells(self):
        empty = []
        for row in range(self.BOARD_SIZE):
            for col in range(self.BOARD_SIZE):
                if self._tiles[row][col] == 0:
                    empty.append((row, col))
        return empty

    def left(self):
        moved = False
        total_points = 0
        for row_index in range(self.BOARD_SIZE):
            old_row = self._get_row(row_index)
            new_row, points = self.collapse(old_row)
            if old_row != new_row:
                moved = True
            total_points += points
            self._set_row(row_index, new_row)
        return moved, total_points

    def right(self):
        moved = False
        total_points = 0
        for row_index in range(self.BOARD_SIZE):
            old_row = self._get_row(row_index)
            reversed_row, points = self.collapse(old_row[::-1])
            new_row = reversed_row[::-1]
            if old_row != new_row:
                moved = True
            total_points += points
            self._set_row(row_index, new_row)
        return moved, total_points

    def up(self):
        moved = False
        total_points = 0
        for col_index in range(self.BOARD_SIZE):
            old_col = self._get_col(col_index)
            new_col, points = self.collapse(old_col)
            if old_col != new_col:
                moved = True
            total_points += points
            self._set_col(col_index, new_col)
        return moved, total_points

    def down(self):
        moved = False
        total_points = 0
        for col_index in range(self.BOARD_SIZE):
            old_col = self._get_col(col_index)
            reversed_col, points = self.collapse(old_col[::-1])
            new_col = reversed_col[::-1]
            if old_col != new_col:
                moved = True
            total_points += points
            self._set_col(col_index, new_col)
        return moved, total_points

    def step(self, action):
        if action not in (0, 1, 2, 3):
            raise ValueError(f"Invalid action: {action}")

        move_functions = (self.up, self.right, self.down, self.left)
        moved, reward = move_functions[action]()
        self._score += reward

        if moved:
            self.add_tile()

        self.check_finished()
        is_over = self.state == GameState.FINISHED
        return moved, reward, is_over

    def add_tile(self):
        empty_cells = self._get_empty_cells()
        if not empty_cells:
            return

        row, col = choice(empty_cells)
        self._tiles[row][col] = 2 if random() < 0.9 else 4

    def check_finished(self):
        if self._get_empty_cells():
            self.state = GameState.RUNNING
            return

        for row in range(self.BOARD_SIZE):
            for col in range(self.BOARD_SIZE - 1):
                if self._tiles[row][col] == self._tiles[row][col + 1]:
                    self.state = GameState.RUNNING
                    return

        for col in range(self.BOARD_SIZE):
            for row in range(self.BOARD_SIZE - 1):
                if self._tiles[row][col] == self._tiles[row + 1][col]:
                    self.state = GameState.RUNNING
                    return

        self.state = GameState.FINISHED

    def get_board(self):
        return self._tiles

