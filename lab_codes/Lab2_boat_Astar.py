import heapq
import json
from typing import List, Tuple


def check_valid(
    state: list, max_missionaries: int, max_cannibals: int
) -> bool:  # 10 marks
    """
    Graded
    Check if a state is valid. State format: [m_left, c_left, boat_position].
    """
    missionaries, cannibals, _ = tuple(state)
    # check for invalid states
    if missionaries < 0 or cannibals < 0 or missionaries > max_missionaries or cannibals > max_cannibals:
        return False
    # missionaries cannot be outnumbered by cannibals on either side
    if (missionaries < cannibals and missionaries > 0) or (max_missionaries - missionaries < max_cannibals - cannibals and max_missionaries - missionaries > 0):
        return False
    return True
    raise ValueError("check_valid not implemented")


def get_neighbours(
    state: list, max_missionaries: int, max_cannibals: int
) -> List[list]:  # 10 marks
    """
    Graded
    Generate all valid neighbouring states.
    """
    missionaries, cannibals, boat = tuple(state)
    neighbours = []
    # all Moves
    if boat == 1:  # boat on the starting side
        moves = [(-1, 0), (0, -1), (-1, -1), (-2, 0), (0, -2)]
    else:  # boat on the other side
        moves = [(1, 0), (0, 1), (1, 1), (2, 0), (0, 2)]

    for m_move, c_move in moves:
        new_state = (missionaries + m_move, cannibals + c_move, 1 - boat)
        if check_valid(new_state, max_missionaries, max_cannibals):
            neighbours.append(new_state)

    return neighbours
    raise ValueError("get_neighbours not implemented")


def gstar(state: list, new_state: list) -> int:  # 5 marks
    """
    Graded
    The weight of the edge between state and new_state, this is the number of people on the boat.
    """
    m1, c1, b1 = tuple(state)
    m2, c2, b2 = tuple(new_state)
    return abs(m1 - m2) + abs(c1 - c2)
    raise ValueError("gstar not implemented")


def h1(state: list) -> int:  # 3 marks
    """
    Graded
    h1 is the number of people on the left bank.
    """
    missionaries, cannibals, boat = tuple(state)
    return missionaries + cannibals
    raise ValueError("h1 not implemented")

def h2(state: list) -> int:  # 3 marks
    """
    Graded
    h2 is the number of missionaries on the left bank. 
    """
    missionaries, cannibals, boat = tuple(state)
    return missionaries
    raise ValueError("h2 not implemented")


def h3(state: list) -> int:  # 3 marks
    """
    Graded
    h3 is the number of cannibals on the left bank.
    """
    missionaries, cannibals, boat = state
    return cannibals
    raise ValueError("h3 not implemented")


def h4(state: list) -> int:  # 3 marks
    """
    Graded
    Weights of missionaries is higher than cannibals.
    h4 = missionaries_left * 1.5 + cannibals_left
    """
    missionaries, cannibals, boat = state
    return missionaries * 1.5 + cannibals
    raise ValueError("h4 not implemented")


def h5(state: list) -> int:  # 3 marks
    """
    Graded
    Weights of missionaries is lower than cannibals.
    h5 = missionaries_left + cannibals_left*1.5
    """
    missionaries, cannibals, boat = state
    return missionaries + cannibals * 1.5
    raise ValueError("h5 not implemented")

""" For monotonocity : h(parent) <= h(child) + cost(parent, child)
    Case 1 : if the boat is going from left bank to right bank
            then h(parent) = h(child) + cost(parent, child)
    Case 2 : if the boat is going from right bank to left bank
            then h(parent) < h(child)
    For both cases, monotonocity is followed
    Therefore, this heuristic is monotonic
"""

def astar_h1(
    init_state: list, final_state: list, max_missionaries: int, max_cannibals: int
) -> Tuple[List[list], bool]:  # 28 marks
    """
    Graded
    Implement A* with h1 heuristic.
    This function must return path obtained and a boolean which says if the heuristic chosen satisfes Monotone restriction property while exploring or not.
    """
    init_state1 = tuple(init_state)
    final_state1 = tuple(final_state)
    # open list(f, g, state, path)
    open_list = []
    closed_list = set() # visited
    heapq.heappush(open_list, (0 + h1(list(init_state1)), 0, init_state1, [init_state1]))
    monotone = True


    while open_list:
        _, g, current_state, path = heapq.heappop(open_list)
        if current_state in closed_list:
            continue
        closed_list.add(current_state)

        # Check goal is reached
        if current_state == final_state1:
            return (path, monotone)

        # Generating Childs
        for successor in get_neighbours(current_state, max_missionaries, max_cannibals):
            if successor not in closed_list:
                new_g = g + gstar(list(current_state), list(successor)) 
                h_parent = h1(list(current_state))
                h_child = h1(list(successor))

                # Checking monotonicity: h(parent) <= c(parent, child) + h(child)
                if h_parent > gstar(list(current_state), list(successor)) + h_child:
                    monotone = False
                heapq.heappush(open_list, (new_g + h1(list(successor)), new_g, successor, path + [successor]))

    return (None, monotone)
    raise ValueError("astar_h1 not implemented")

""" For monotonocity : h(parent) <= h(child) + cost(parent, child)
    Case 1 : if the boat is going from left bank to right bank
             then 
            Subcase 1 : if only missionaries is going on boat
                        then h(parent) = h(child) + cost(parent, child)
            Subcase 2 : else h(parent) < h(child) + cost(parent, child)
    Case 2 : if the boat is going from right bank to left bank
             then
            Subcase 1 : if only missionaries is going on boat
                        then h(parent) = h(child) + cost(parent, child)
            Subcase 2 : else h(parent) < h(child) + cost(parent, child)  
    For both cases, monotonocity is followed
    Therefore, this heuristic is monotonic
"""

def astar_h2(
    init_state: list, final_state: list, max_missionaries: int, max_cannibals: int
) -> Tuple[List[list], bool]:  # 8 marks
    """
    Graded
    Implement A* with h2 heuristic.
    """
    init_state1 = tuple(init_state)
    final_state1 = tuple(final_state)
    # open list(f, g, state, path)
    open_list = []
    closed_list = set() # visited
    heapq.heappush(open_list, (0 + h2(list(init_state1)), 0, init_state1, [init_state1]))
    monotone = True


    while open_list:
        _, g, current_state, path = heapq.heappop(open_list)
        if current_state in closed_list:
            continue
        closed_list.add(current_state)

        # Check goal is reached
        if current_state == final_state1:
            return (path, monotone)

        # Generating Childs
        for successor in get_neighbours(current_state, max_missionaries, max_cannibals):
            if successor not in closed_list:
                new_g = g + gstar(list(current_state), list(successor)) 
                h_parent = h2(list(current_state))
                h_child = h2(list(successor))

                # Checking monotonicity: h(parent) <= c(parent, child) + h(child)
                if h_parent > gstar(list(current_state), list(successor)) + h_child:
                    monotone = False
                heapq.heappush(open_list, (new_g + h2(list(successor)), new_g, successor, path + [successor]))

    return (None, monotone)
    raise ValueError("astar_h2 not implemented")

""" For monotonocity : h(parent) <= h(child) + cost(parent, child)
    Case 1 : if the boat is going from left bank to right bank
             then 
            Subcase 1 : if only cannibals is going on boat
                        then h(parent) = h(child) + cost(parent, child)
            Subcase 2 : else h(parent) < h(child) + cost(parent, child)
    Case 2 : if the boat is going from right bank to left bank
             then
            Subcase 1 : if only cannibals is going on boat
                        then h(parent) = h(child) + cost(parent, child)
            Subcase 2 : else h(parent) < h(child) + cost(parent, child)  
    For both cases, monotonocity is followed
    Therefore, this heuristic is monotonic
"""

def astar_h3(
    init_state: list, final_state: list, max_missionaries: int, max_cannibals: int
) -> Tuple[List[list], bool]:  # 8 marks
    """
    Graded
    Implement A* with h3 heuristic.
    """
    init_state1 = tuple(init_state)
    final_state1 = tuple(final_state)
    # open list(f, g, state, path)
    open_list = []
    closed_list = set() # visited
    heapq.heappush(open_list, (0 + h3(list(init_state1)), 0, init_state1, [init_state1]))
    monotone = True


    while open_list:
        _, g, current_state, path = heapq.heappop(open_list)
        if current_state in closed_list:
            continue
        closed_list.add(current_state)

        # Check goal is reached
        if current_state == final_state1:
            return (path, monotone)

        # Generating Childs
        for successor in get_neighbours(current_state, max_missionaries, max_cannibals):
            if successor not in closed_list:
                new_g = g + gstar(list(current_state), list(successor)) 
                h_parent = h3(list(current_state))
                h_child = h3(list(successor))

                # Checking monotonicity: h(parent) <= c(parent, child) + h(child)
                if h_parent > gstar(list(current_state), list(successor)) + h_child:
                    monotone = False
                heapq.heappush(open_list, (new_g + h3(list(successor)), new_g, successor, path + [successor]))

    return (None, monotone)
    raise ValueError("astar_h3 not implemented")

"""
    For given test case, here is the counter example :
    parent state : [3, 3, 1]
    child state : [2, 2, 0]
"""

def astar_h4(
    init_state: list, final_state: list, max_missionaries: int, max_cannibals: int
) -> Tuple[List[list], bool]:  # 8 marks
    """
    Graded
    Implement A* with h4 heuristic.
    """
    init_state1 = tuple(init_state)
    final_state1 = tuple(final_state)
    # open list(f, g, state, path)
    open_list = []
    closed_list = set() # visited
    heapq.heappush(open_list, (0 + h4(list(init_state1)), 0, init_state1, [init_state1]))
    monotone = True


    while open_list:
        _, g, current_state, path = heapq.heappop(open_list)
        if current_state in closed_list:
            continue
        closed_list.add(current_state)

        # Check goal is reached
        if current_state == final_state1:
            return (path, monotone)

        # Generating Childs
        for successor in get_neighbours(current_state, max_missionaries, max_cannibals):
            if successor not in closed_list:
                new_g = g + gstar(list(current_state), list(successor)) 
                h_parent = h4(list(current_state))
                h_child = h4(list(successor))

                # Checking monotonicity: h(parent) <= c(parent, child) + h(child)
                if h_parent > gstar(list(current_state), list(successor)) + h_child:
                    monotone = False
                heapq.heappush(open_list, (new_g + h4(list(successor)), new_g, successor, path + [successor]))

    return (None, monotone)
    raise ValueError("astar_h4 not implemented")

"""
    For given test case, here is the counter example :
    parent state : [3, 3, 1]
    child state : [2, 2, 0]
"""

def astar_h5(
    init_state: list, final_state: list, max_missionaries: int, max_cannibals: int
) -> Tuple[List[list], bool]:  # 8 marks
    """
    Graded
    Implement A* with h5 heuristic.
    """
    init_state1 = tuple(init_state)
    final_state1 = tuple(final_state)
    # open list(f, g, state, path)
    open_list = []
    closed_list = set() # visited
    heapq.heappush(open_list, (0 + h5(list(init_state1)), 0, init_state1, [init_state1]))
    monotone = True


    while open_list:
        _, g, current_state, path = heapq.heappop(open_list)
        if current_state in closed_list:
            continue
        closed_list.add(current_state)

        # Check goal is reached
        if current_state == final_state1:
            return (path, monotone)

        # Generating Childs
        for successor in get_neighbours(current_state, max_missionaries, max_cannibals):
            if successor not in closed_list:
                new_g = g + gstar(list(current_state), list(successor)) 
                h_parent = h5(list(current_state))
                h_child = h5(list(successor))

                # Checking monotonicity: h(parent) <= c(parent, child) + h(child)
                if h_parent > gstar(list(current_state), list(successor)) + h_child:
                    monotone = False
                heapq.heappush(open_list, (new_g + h5(list(successor)), new_g, successor, path + [successor]))

    return (None, monotone)
    raise ValueError("astar_h5 not implemented")


def print_solution(solution: List[list],max_mis,max_can):
    """
    Prints the solution path. 
    """
    if not solution:
        print("No solution exists for the given parameters.")
        return
        
    print("\nSolution found! Number of steps:", len(solution) - 1)
    print("\nLeft Bank" + " "*20 + "Right Bank")
    print("-" * 50)
    
    for state in solution:
        if state[-1]:
            boat_display = "(B) " + " "*15
        else:
            boat_display = " "*15 + "(B) "
            
        print(f"M: {state[0]}, C: {state[1]}  {boat_display}" 
              f"M: {max_mis-state[0]}, C: {max_can-state[1]}")


def print_mon(ism: bool):
    """
    Prints if the heuristic function is monotone or not.
    """
    if ism:
        print("-" * 10)
        print("|Monotone|")
        print("-" * 10)
    else:
        print("-" * 14)
        print("|Not Monotone|")
        print("-" * 14)


def main():
    try:
        testcases = [{"m": 3, "c": 3}]

        for case in testcases:
            max_missionaries = case["m"]
            max_cannibals = case["c"]
            
            init_state = [max_missionaries, max_cannibals, 1] #initial state 
            final_state = [0, 0, 0] # final state
            
            if not check_valid(init_state, max_missionaries, max_cannibals):
                print(f"Invalid initial state for case: {case}")
                continue
                
            path_h1,ism1 = astar_h1(init_state, final_state, max_missionaries, max_cannibals)
            path_h2,ism2 = astar_h2(init_state, final_state, max_missionaries, max_cannibals)
            path_h3,ism3 = astar_h3(init_state, final_state, max_missionaries, max_cannibals)
            path_h4,ism4 = astar_h4(init_state, final_state, max_missionaries, max_cannibals)
            path_h5,ism5 = astar_h5(init_state, final_state, max_missionaries, max_cannibals)
            print_solution(path_h1,max_missionaries,max_cannibals)
            print_mon(ism1)
            print("-"*50)
            print_solution(path_h2,max_missionaries,max_cannibals)
            print_mon(ism2)
            print("-"*50)
            print_solution(path_h3,max_missionaries,max_cannibals)
            print_mon(ism3)
            print("-"*50)
            print_solution(path_h4,max_missionaries,max_cannibals)
            print_mon(ism4)
            print("-"*50)
            print_solution(path_h5,max_missionaries,max_cannibals)
            print_mon(ism5)
            print("="*50)

    except KeyError as e:
        print(f"Missing required key in test case: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()
