# 文件名: tiles.py
from random import randint
from enum import Enum
import copy

# --- 定义游戏状态 ---
class GameState(Enum):
    RUNNING = 0
    FINISHED = 1

# --- 核心类 ---
class Core_2048:
    def __init__(self):
        # 初始化放在 reset 里，方便 RL 调用
        self.reset()
    
    def reset(self):
        """重置游戏状态，专为 Gym 设计"""
        self.state = GameState.RUNNING
        # 关键修改：用 0 代替 ""，神经网络只能处理数字
        self._tiles = [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0]
        ]
        self._score = 0
        
        # 游戏开始通常随机生成两个数字
        self.add_tile()
        self.add_tile()
        return self._tiles

    @staticmethod
    def collapse(lst):
        """处理一行的合并逻辑 (重构为静态方法)"""
        add_points = 0
        
        l = [element for element in lst if element != 0]

        list_processed = []
        skip = False
        
        if len(l) > 0:
            i = 0
            while i < len(l):
                if i + 1 < len(l) and l[i] == l[i+1]:
                    new_val = l[i] * 2
                    add_points += new_val
                    list_processed.append(new_val)
                    i += 2 # 跳过下一个，因为已经合并了
                else:
                    list_processed.append(l[i])
                    i += 1
        
        # 补齐 0
        list_filled = list_processed + [0] * (4 - len(list_processed))
        return list_filled, add_points

    # --- 辅助方法 ---
    def _get_row(self, row_num):
        return self._tiles[row_num] # 返回引用，修改会生效
    
    def _set_row(self, row_num, row):
        self._tiles[row_num] = row
    
    def _get_col(self, col_num):
        return [self._tiles[r][col_num] for r in range(4)]
    
    def _set_col(self, col_num, col):
        for r in range(4):
            self._tiles[r][col_num] = col[r]
    
    def _get_empty_cells(self):
        cells = []
        for r in range(4):
            for c in range(4):
                if self._tiles[r][c] == 0:
                    cells.append((r, c))
        return cells

    # --- 动作逻辑 ---
    def left(self):
        moved = False
        total_points = 0
        for row_num in range(4):
            old_row = self._get_row(row_num)
            new_row, p = self.collapse(old_row)
            if old_row != new_row:
                moved = True
            total_points += p
            self._set_row(row_num, new_row)
        return moved, total_points
    
    def right(self):
        moved = False
        total_points = 0
        for row_num in range(4):
            old_row = self._get_row(row_num)
            # 翻转 -> 处理 -> 翻转回来
            new_row, p = self.collapse(old_row[::-1])
            new_row = new_row[::-1]
            if old_row != new_row:
                moved = True
            total_points += p
            self._set_row(row_num, new_row)
        return moved, total_points

    def up(self):
        moved = False
        total_points = 0
        for col_num in range(4):
            old_col = self._get_col(col_num)
            new_col, p = self.collapse(old_col)
            if old_col != new_col:
                moved = True
            total_points += p
            self._set_col(col_num, new_col)
        return moved, total_points
    
    def down(self):
        moved = False
        total_points = 0
        for col_num in range(4):
            old_col = self._get_col(col_num)
            new_col, p = self.collapse(old_col[::-1])
            new_col = new_col[::-1]
            if old_col != new_col:
                moved = True
            total_points += p
            self._set_col(col_num, new_col)
        return moved, total_points

    # --- 核心接口：Gym 对接专用 ---
    def step(self, action):
        """
        统一动作接口
        Action: 0=Up, 1=Right, 2=Down, 3=Left (符合一般习惯)
        Return: (moved, reward, is_game_over)
        """
        assert 0 <= action <= 3
        
        moved = False
        reward = 0
        
        if action == 0:   # Up
            moved, reward = self.up()
        elif action == 1: # Right
            moved, reward = self.right()
        elif action == 2: # Down
            moved, reward = self.down()
        elif action == 3: # Left
            moved, reward = self.left()
            
        self._score += reward

        # 只有移动了才生成新数字
        if moved:
            self.add_tile()
        
        # 检查游戏是否结束
        self.check_finished()
        is_over = (self.state == GameState.FINISHED)
        
        return moved, reward, is_over

    def add_tile(self):
        empty_cells = self._get_empty_cells()
        if not empty_cells: return
        
        # 90% 概率生成 2, 10% 概率生成 4 (标准规则)
        tile_value = 2 if randint(1, 10) <= 9 else 4
        
        idx = randint(0, len(empty_cells)-1)
        r, c = empty_cells[idx]
        self._tiles[r][c] = tile_value
    
    def check_finished(self):
        # 1. 还有空格，没死
        if len(self._get_empty_cells()) > 0:
            self.state = GameState.RUNNING
            return

        # 2. 没有空格，检查能否合并
        # 检查行
        for r in range(4):
            for c in range(3):
                if self._tiles[r][c] == self._tiles[r][c+1]:
                    self.state = GameState.RUNNING
                    return
        # 检查列
        for c in range(4):
            for r in range(3):
                if self._tiles[r][c] == self._tiles[r+1][c]:
                    self.state = GameState.RUNNING
                    return

        # 3. 确实死了
        self.state = GameState.FINISHED

    def get_board(self):
        return self._tiles