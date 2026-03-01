import pygame
import math
import random
import time
from queue import PriorityQueue

# --- Configuration & Colors ---
WIDTH = 800
HEIGHT = 900  # Extra space for UI
GRID_SIZE = 600
ROWS = 30
NODE_WIDTH = GRID_SIZE // ROWS

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)         # Visited
GREEN = (0, 255, 0)       # Path
BLUE = (0, 0, 255)        # Start
YELLOW = (255, 255, 0)    # Frontier
PURPLE = (128, 0, 128)    # Goal
ORANGE = (255, 165, 0)    # Agent
GREY = (128, 128, 128)    # Grid lines
DARK_GREY = (50, 50, 50)  # Walls

# --- Node Class ---
class Node:
    def __init__(self, row, col, width, total_rows):
        self.row = row
        self.col = col
        self.x = col * width
        self.y = row * width
        self.color = WHITE
        self.neighbors = []
        self.width = width
        self.total_rows = total_rows

    def get_pos(self):
        return self.row, self.col

    def is_wall(self):
        return self.color == DARK_GREY

    def reset(self):
        self.color = WHITE

    def make_start(self):
        self.color = BLUE

    def make_wall(self):
        self.color = DARK_GREY

    def make_goal(self):
        self.color = PURPLE

    def make_visited(self):
        if self.color not in [BLUE, PURPLE, ORANGE]:
            self.color = RED

    def make_frontier(self):
        if self.color not in [BLUE, PURPLE, ORANGE, RED]:
            self.color = YELLOW

    def make_path(self):
        if self.color not in [BLUE, PURPLE, ORANGE]:
            self.color = GREEN

    def draw(self, win):
        pygame.draw.rect(win, self.color, (self.x, self.y, self.width, self.width))

    def update_neighbors(self, grid):
        self.neighbors = []
        # Check Up, Down, Left, Right
        if self.row < self.total_rows - 1 and not grid[self.row + 1][self.col].is_wall():
            self.neighbors.append(grid[self.row + 1][self.col])
        if self.row > 0 and not grid[self.row - 1][self.col].is_wall():
            self.neighbors.append(grid[self.row - 1][self.col])
        if self.col < self.total_rows - 1 and not grid[self.row][self.col + 1].is_wall():
            self.neighbors.append(grid[self.row][self.col + 1])
        if self.col > 0 and not grid[self.row][self.col - 1].is_wall():
            self.neighbors.append(grid[self.row][self.col - 1])

# --- Heuristics ---
def h_manhattan(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    return abs(x1 - x2) + abs(y1 - y2)

def h_euclidean(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)

# --- Pathfinding Logic ---
def reconstruct_path(came_from, current, draw):
    path = []
    while current in came_from:
        current = came_from[current]
        path.append(current)
        current.make_path()
        draw()
    return path

def search(grid, start, goal, draw, algorithm="A*", heuristic="Manhattan"):
    count = 0
    open_set = PriorityQueue()
    open_set.put((0, count, start))
    came_from = {}
    
    g_score = {node: float("inf") for row in grid for node in row}
    g_score[start] = 0
    f_score = {node: float("inf") for row in grid for node in row}
    
    h_func = h_manhattan if heuristic == "Manhattan" else h_euclidean
    f_score[start] = h_func(start.get_pos(), goal.get_pos())

    open_set_hash = {start}
    nodes_visited = 0
    start_time = time.time()

    while not open_set.empty():
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()

        current = open_set.get()[2]
        open_set_hash.remove(current)
        nodes_visited += 1

        if current == goal:
            execution_time = (time.time() - start_time) * 1000
            path = reconstruct_path(came_from, goal, draw)
            return path[::-1], nodes_visited, execution_time

        for neighbor in current.neighbors:
            temp_g_score = g_score[current] + 1

            if temp_g_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = temp_g_score
                
                h_val = h_func(neighbor.get_pos(), goal.get_pos())
                if algorithm == "A*":
                    f_score[neighbor] = temp_g_score + h_val
                else: # GBFS
                    f_score[neighbor] = h_val
                
                if neighbor not in open_set_hash:
                    count += 1
                    open_set.put((f_score[neighbor], count, neighbor))
                    open_set_hash.add(neighbor)
                    neighbor.make_frontier()

        draw()
        if current != start:
            current.make_visited()

    return None, nodes_visited, (time.time() - start_time) * 1000

# --- Environment Helpers ---
def make_grid(rows, width):
    grid = []
    gap = width // rows
    for i in range(rows):
        grid.append([])
        for j in range(rows):
            node = Node(i, j, gap, rows)
            grid[i].append(node)
    return grid

def draw_grid(win, rows, width):
    gap = width // rows
    for i in range(rows):
        pygame.draw.line(win, GREY, (0, i * gap), (width, i * gap))
        for j in range(rows):
            pygame.draw.line(win, GREY, (j * gap, 0), (j * gap, width))

def draw(win, grid, rows, width, metrics, algo_name, heur_name, dynamic):
    win.fill(WHITE)
    for row in grid:
        for node in row:
            node.draw(win)

    draw_grid(win, rows, width)
    
    # UI Overlay
    font = pygame.font.SysFont('Arial', 18)
    y_offset = width + 10
    
    ui_text = [
        f"Algorithm: {algo_name} | Heuristic: {heur_name} | Dynamic: {'ON' if dynamic else 'OFF'}",
        f"Nodes Visited: {metrics['nodes']}",
        f"Path Cost: {metrics['cost']}",
        f"Execution Time: {metrics['time']:.2f} ms",
        "Controls: SPACE: Start | R: Reset | D: Toggle Dynamic | M: Toggle Manhattan/Euclidean | A: Toggle A*/GBFS"
    ]
    
    for line in ui_text:
        text_surf = font.render(line, True, BLACK)
        win.blit(text_surf, (10, y_offset))
        y_offset += 25
        
    pygame.display.update()

def get_clicked_pos(pos, rows, width):
    gap = width // rows
    y, x = pos
    row = y // gap
    col = x // gap
    return row, col

# --- Main Loop ---
def main():
    win = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Dynamic Pathfinding Agent")
    pygame.font.init()

    grid = make_grid(ROWS, GRID_SIZE)
    start = None
    goal = None
    path = []
    agent_pos_idx = 0
    
    metrics = {"nodes": 0, "cost": 0, "time": 0.0}
    algo_name = "A*"
    heur_name = "Manhattan"
    dynamic_mode = False
    run = True
    moving = False

    while run:
        draw(win, grid, ROWS, GRID_SIZE, metrics, algo_name, heur_name, dynamic_mode)
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False

            if pygame.mouse.get_pressed()[0]: # Left Click
                pos = pygame.mouse.get_pos()
                if pos[1] < GRID_SIZE:
                    row, col = get_clicked_pos(pos, ROWS, GRID_SIZE)
                    node = grid[row][col]
                    if not start and node != goal:
                        start = node
                        start.make_start()
                    elif not goal and node != start:
                        goal = node
                        goal.make_goal()
                    elif node != goal and node != start:
                        node.make_wall()

            elif pygame.mouse.get_pressed()[2]: # Right Click
                pos = pygame.mouse.get_pos()
                if pos[1] < GRID_SIZE:
                    row, col = get_clicked_pos(pos, ROWS, GRID_SIZE)
                    node = grid[row][col]
                    node.reset()
                    if node == start: start = None
                    if node == goal: goal = None

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE and start and goal:
                    for row in grid:
                        for node in row:
                            node.update_neighbors(grid)
                    
                    res_path, v_nodes, e_time = search(grid, start, goal, 
                        lambda: draw(win, grid, ROWS, GRID_SIZE, metrics, algo_name, heur_name, dynamic_mode),
                        algo_name, heur_name)
                    
                    if res_path:
                        path = res_path
                        metrics["nodes"] = v_nodes
                        metrics["time"] = e_time
                        metrics["cost"] = len(path)
                        moving = True
                        agent_pos_idx = 0

                if event.key == pygame.K_a:
                    algo_name = "GBFS" if algo_name == "A*" else "A*"
                if event.key == pygame.K_m:
                    heur_name = "Euclidean" if heur_name == "Manhattan" else "Manhattan"
                if event.key == pygame.K_d:
                    dynamic_mode = not dynamic_mode
                if event.key == pygame.K_r:
                    start = None
                    goal = None
                    path = []
                    moving = False
                    grid = make_grid(ROWS, GRID_SIZE)
                    metrics = {"nodes": 0, "cost": 0, "time": 0.0}

        # --- Dynamic Movement & Re-planning ---
        if moving and agent_pos_idx < len(path):
            current_node = path[agent_pos_idx]
            
            # 1. Check for dynamic obstacle spawning
            if dynamic_mode and random.random() < 0.15: # 15% chance per step
                r_row, r_col = random.randint(0, ROWS-1), random.randint(0, ROWS-1)
                obs_node = grid[r_row][r_col]
                if obs_node not in [current_node, goal] and obs_node in path:
                    obs_node.make_wall()

            # 2. Check if current path is blocked
            path_blocked = False
            for step in path[agent_pos_idx:]:
                if step.is_wall():
                    path_blocked = True
                    break
            
            # 3. Re-plan if blocked
            if path_blocked:
                for row in grid:
                    for node in row:
                        if node.color in [RED, YELLOW, GREEN]: node.reset()
                        node.update_neighbors(grid)
                
                new_path, v_nodes, e_time = search(grid, current_node, goal,
                    lambda: draw(win, grid, ROWS, GRID_SIZE, metrics, algo_name, heur_name, dynamic_mode),
                    algo_name, heur_name)
                
                if new_path:
                    path = new_path
                    agent_pos_idx = 0
                    metrics["nodes"] += v_nodes
                else:
                    moving = False # Trapped!

            # 4. Move Agent
            if moving:
                # Visual cleanup of old agent pos
                if agent_pos_idx > 0:
                    path[agent_pos_idx-1].make_path()
                
                current_node.color = ORANGE
                agent_pos_idx += 1
                time.sleep(0.05) # Slow down for visibility
            
            if current_node == goal:
                moving = False
                goal.make_goal()

    pygame.quit()

if __name__ == "__main__":
    main()