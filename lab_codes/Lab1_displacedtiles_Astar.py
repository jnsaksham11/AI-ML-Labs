import numpy as np
from collections import deque
import heapq
from typing import List, Tuple, Set, Dict
"""
Do not import any other package unless allowed by te TAs in charge of the lab.
Do not change the name of any of the functions below.
"""

def find_zero(state):
    for i in range(3):
        for j in range(3):
            if state[i][j] == 0:
                return i, j

def is_valid_move(x, y):
    return 0 <= x < 3 and 0 <= y < 3

def NeighborsList(state):
    neighbors = []
    x, y = find_zero(state)
    moves = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    # directions = ['R', 'L', 'U', 'D']
    # moves = [(1, 0), (0, -1), (0, 1), (-1, 0)]
    for dx, dy in moves:
        dir = ''
        if dx == 0 and dy == 1:
            dir = 'R'
        elif dx == 0 and dy == -1:
            dir = 'L'
        elif dx == 1 and dy == 0:
            dir = 'D'
        else:
            dir = 'U' 
        nx, ny = x + dx, y + dy
        
        if is_valid_move(nx, ny):
            new_state = [row[:] for row in state]
            new_state[x][y], new_state[nx][ny] = new_state[nx][ny], new_state[x][y]
            neighbors.append((new_state, dir))
    return neighbors

def array_to_tuple(state):
    return(tuple(map(tuple, state)))

def bfs(initial: np.ndarray, goal: np.ndarray) -> Tuple[List[str], int]:
    """
    Implement Breadth-First Search algorithm to solve 8-puzzle problem.
    
    Args:
        initial (np.ndarray): Initial state of the puzzle as a 3x3 numpy array.
                            Example: np.array([[1, 2, 3], [4, 0, 5], [6, 7, 8]])
                            where 0 represents the blank space
        goal (np.ndarray): Goal state of the puzzle as a 3x3 numpy array.
                          Example: np.array([[1, 2, 3], [4, 5, 6], [7, 8, 0]])
    
    Returns:
        Tuple[List[str], int]: A tuple containing:
            - List of moves to reach the goal state. Each move is represented as
              'U' (up), 'D' (down), 'L' (left), or 'R' (right), indicating how
              the blank space should move
            - Number of nodes expanded during the search

    Example return value:
        (['R', 'D', 'R'], 12) # Means blank moved right, down, right; 12 nodes were expanded
              
    """
    # TODO: Implement this function
    open_list = [(0, array_to_tuple(initial), [])]  # (f-score, state, path)
    closed_list = set() # visited
    scores = {array_to_tuple(initial): 0}  # g-scores
    goal_tuple = array_to_tuple(goal)

    while open_list:
        f_score, current_state, path = heapq.heappop(open_list)
        # print(f_score)

        # goal state reached
        if current_state == goal_tuple:
            return (path, len(closed_list))

        if current_state in closed_list:
            continue
        closed_list.add(current_state)

        # getting neighbours
        neighbor_list = NeighborsList([list(row) for row in current_state])
        for neighbor in neighbor_list:
            neighbor_tuple = array_to_tuple(neighbor[0])
            direction = neighbor[1]
            current_g_score = len(path)

            # checking score condition
            # if neighbor_tuple not in scores or current_g_score < scores[neighbor_tuple]:
            if neighbor_tuple not in closed_list:
                scores[neighbor_tuple] = current_g_score
                h_score = 0
                f_score = current_g_score + h_score
                heapq.heappush(open_list, (f_score, neighbor_tuple, path + [direction]))

    # No path found
    return ([], 0)

def dfs(initial: np.ndarray, goal: np.ndarray) -> Tuple[List[str], int]:
    """
    Implement Depth-First Search algorithm to solve 8-puzzle problem.
    
    Args:
        initial (np.ndarray): Initial state of the puzzle as a 3x3 numpy array
        goal (np.ndarray): Goal state of the puzzle as a 3x3 numpy array
    
    Returns:
        Tuple[List[str], int]: A tuple containing:
            - List of moves to reach the goal state
            - Number of nodes expanded during the search
    """
    # TODO: Implement this function
    open_list = [(0, array_to_tuple(initial), [])]  # (f-score, state, path)
    closed_list = set() # visited
    scores = {array_to_tuple(initial): 0}  # g-scores
    goal_tuple = array_to_tuple(goal)

    while open_list:
        f_score, current_state, path = heapq.heappop(open_list)
        # print(f_score)

        # goal state reached
        if current_state == goal_tuple:
            return (path, len(closed_list))

        if current_state in closed_list:
            continue
        closed_list.add(current_state)

        # getting neighbours
        neighbor_list = NeighborsList([list(row) for row in current_state])
        for neighbor in neighbor_list:
            neighbor_tuple = array_to_tuple(neighbor[0])
            direction = neighbor[1]
            current_g_score = 0
            if(len(path) == 0):
                current_g_score = 1
            else:
                current_g_score = 1 / (1 / len(path) + 1)

            # checking score condition
            # if neighbor_tuple not in scores or current_g_score < scores[neighbor_tuple]:
            if neighbor_tuple not in closed_list:
                scores[neighbor_tuple] = current_g_score
                h_score = 0
                f_score = current_g_score + h_score
                heapq.heappush(open_list, (f_score, neighbor_tuple, path + [direction]))

    # No path found
    return ([], 0)

def dijkstra(initial: np.ndarray, goal: np.ndarray) -> Tuple[List[str], int, int]:
    """
    Implement Dijkstra's algorithm to solve 8-puzzle problem.
    
    Args:
        initial (np.ndarray): Initial state of the puzzle as a 3x3 numpy array
        goal (np.ndarray): Goal state of the puzzle as a 3x3 numpy array
    
    Returns:
        Tuple[List[str], int, int]: A tuple containing:
            - List of moves to reach the goal state
            - Number of nodes expanded during the search
            - Total cost of the path for transforming initial into goal configuration
            
    """
    # TODO: Implement this function
    open_list = [(0, array_to_tuple(initial), [])]  # (f-score, state, path)
    closed_list = set() # visited
    scores = {array_to_tuple(initial): 0}  # g-scores
    goal_tuple = array_to_tuple(goal)

    while open_list:
        f_score, current_state, path = heapq.heappop(open_list)
        # print(f_score)

        # goal state reached
        if current_state == goal_tuple:
            return (path, len(closed_list), f_score)

        if current_state in closed_list:
            continue
        closed_list.add(current_state)

        # getting neighbours
        neighbor_list = NeighborsList([list(row) for row in current_state])
        for neighbor in neighbor_list:
            neighbor_tuple = array_to_tuple(neighbor[0])
            direction = neighbor[1]
            current_g_score = scores[current_state] + 1

            # checking score condition
            # if neighbor_tuple not in scores or current_g_score < scores[neighbor_tuple]:
            if neighbor_tuple not in closed_list:
                scores[neighbor_tuple] = current_g_score
                h_score = 0
                f_score = current_g_score + h_score
                heapq.heappush(open_list, (f_score, neighbor_tuple, path + [direction]))

    # No path found
    return ([], 0, 0)

def displaced_tiles(state):
    count = 0
    for i in range(3):
        for j in range(3):
            if state[i][j] != 0 and state[i][j] != goal_state[i][j]:
                count += 1
    return count

def astar_dt(initial: np.ndarray, goal: np.ndarray) -> Tuple[List[str], int, int]:
    """
    Implement A* Search with Displaced Tiles heuristic to solve 8-puzzle problem.
    
    Args:
        initial (np.ndarray): Initial state of the puzzle as a 3x3 numpy array
        goal (np.ndarray): Goal state of the puzzle as a 3x3 numpy array
    
    Returns:
        Tuple[List[str], int, int]: A tuple containing:
            - List of moves to reach the goal state
            - Number of nodes expanded during the search
            - Total cost of the path for transforming initial into goal configuration
              
    
    """
    # TODO: Implement this function
    open_list = [(0, array_to_tuple(initial), [])]  # (f-score, state, path)
    closed_list = set() # visited
    scores = {array_to_tuple(initial): 0}  # g-scores
    goal_tuple = array_to_tuple(goal)

    while open_list:
        f_score, current_state, path = heapq.heappop(open_list)
        # print(f_score)

        # goal state reached
        if current_state == goal_tuple:
            return (path, len(closed_list), f_score)

        if current_state in closed_list:
            continue
        closed_list.add(current_state)

        # getting neighbours
        neighbor_list = NeighborsList([list(row) for row in current_state])
        for neighbor in neighbor_list:
            neighbor_tuple = array_to_tuple(neighbor[0])
            direction = neighbor[1]
            current_g_score = scores[current_state] + 1

            # checking score condition
            # if neighbor_tuple not in scores or current_g_score < scores[neighbor_tuple]:
            if neighbor_tuple not in closed_list:
                scores[neighbor_tuple] = current_g_score
                h_score = displaced_tiles(neighbor_tuple)
                f_score = current_g_score + h_score
                heapq.heappush(open_list, (f_score, neighbor_tuple, path + [direction]))

    # No path found
    return ([], 0, 0)
    
def manhattan_distance(state):
    goal_positions = {}
    for i in range(3):
        for j in range(3):
            goal_positions[goal_state[i][j]] = (i, j)

    distance = 0
    for i in range(3):
        for j in range(3):
            if state[i][j] != 0:
                target_x, target_y = goal_positions[state[i][j]]
                distance += abs(target_x - i) + abs(target_y - j)
    return distance

def astar_md(initial: np.ndarray, goal: np.ndarray) -> Tuple[List[str], int, int]:
    """
    Implement A* Search with Manhattan Distance heuristic to solve 8-puzzle problem.
    
    Args:
        initial (np.ndarray): Initial state of the puzzle as a 3x3 numpy array
        goal (np.ndarray): Goal state of the puzzle as a 3x3 numpy array
    
    Returns:
        Tuple[List[str], int, int]: A tuple containing:
            - List of moves to reach the goal state
            - Number of nodes expanded during the search
            - Total cost of the path for transforming initial into goal configuration
    """
    # TODO: Implement this function
    open_list = [(0, array_to_tuple(initial), [])]  # (f-score, state, path)
    closed_list = set() # visited
    scores = {array_to_tuple(initial): 0}  # g-scores
    goal_tuple = array_to_tuple(goal)

    while open_list:
        f_score, current_state, path = heapq.heappop(open_list)
        # print(f_score)

        # goal state reached
        if current_state == goal_tuple:
            return (path, len(closed_list), f_score)

        if current_state in closed_list:
            continue
        closed_list.add(current_state)

        # getting neighbours
        neighbor_list = NeighborsList([list(row) for row in current_state])
        for neighbor in neighbor_list:
            neighbor_tuple = array_to_tuple(neighbor[0])
            direction = neighbor[1]
            current_g_score = scores[current_state] + 1

            # checking score condition
            # if neighbor_tuple not in scores or current_g_score < scores[neighbor_tuple]:
            if neighbor_tuple not in closed_list:
                scores[neighbor_tuple] = current_g_score
                h_score = manhattan_distance(neighbor_tuple)
                f_score = current_g_score + h_score
                heapq.heappush(open_list, (f_score, neighbor_tuple, path + [direction]))

    # No path found
    return ([], 0, 0)

# Example test case to help verify your implementation
if __name__ == "__main__":
    # Example puzzle configuration
    initial_state = np.array([
        [1, 2, 3],
        [4, 0, 5],
        [6, 7, 8]
    ])
    
    goal_state = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 0]
    ])
    
    # initial_state = np.array([
    #     [1, 2, 3],
    #     [5, 4, 6],
    #     [7, 8, 0]
    # ])
    
    # Test each algorithm
    print("Testing BFS...")
    bfs_moves, bfs_expanded = bfs(initial_state, goal_state)
    print(f"BFS Solution: {bfs_moves}")
    print(f"Nodes expanded: {bfs_expanded}")
    
    print("\nTesting DFS...")
    dfs_moves, dfs_expanded = dfs(initial_state, goal_state)
    print(f"DFS Solution: {dfs_moves}")
    print(f"Nodes expanded: {dfs_expanded}")
    
    print("\nTesting Dijkstra...")
    dijkstra_moves, dijkstra_expanded, dijkstra_cost = dijkstra(initial_state, goal_state)
    print(f"Dijkstra Solution: {dijkstra_moves}")
    print(f"Nodes expanded: {dijkstra_expanded}")
    print(f"Total cost: {dijkstra_cost}")
    
    print("\nTesting A* with Displaced Tiles...")
    dt_moves, dt_expanded, dt_fscore = astar_dt(initial_state, goal_state)
    print(f"A* (DT) Solution: {dt_moves}")
    print(f"Nodes expanded: {dt_expanded}")
    print(f"Total cost: {dt_fscore}")
    
    print("\nTesting A* with Manhattan Distance...")
    md_moves, md_expanded, md_fscore = astar_md(initial_state, goal_state)
    print(f"A* (MD) Solution: {md_moves}")
    print(f"Nodes expanded: {md_expanded}")
    print(f"Total cost: {md_fscore}")