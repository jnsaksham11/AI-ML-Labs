import numpy as np
import heapq

# (i) part
class State:
    def __init__ (self, board, f_score, g_score, parent, valid_positions, queen_count):
        self.board = board              # board is a list of 64 entries (if queen present : 1, else : 0) representing the 64 squares on the chessboard sequencially from [0,0] to [7,7]
        self.queen_count = queen_count  # number of queens on board in current state
        self.valid_positions = valid_positions # list of valid positions (contains list entries of coordinates, eg valid_positions list: [[1,0], [2, 0], [3, 0]]) to keep the next queen on the chessboard
        self.f_score = f_score # cost to reach current state from initial state
        self.g_score = g_score # steps to reach current state from initial state
        self.parent = parent # parent of current state

    # less than defined for priority queue ordering
    def __lt__ (self, other):
        return self.f_score < other.f_score

# checks whether the final configuration of 8 queens on the board is valid or not
def isValid(x : np.ndarray)-> bool:
    for i, j in x :
        if not (0 <= i < 8 and 0 <= j < 8) :
            return False

    i_list = set()
    j_list = set()
    for i, j in x :
        i_list.add(i)
        j_list.add(j)
    if not (len(i_list) == x.shape[0] and len(j_list) == x.shape[0]):
        return False 
    
    for i, j in x :
        i1 = i + 1
        j1 = j + 1
        while 0 <= i1 < 8 and 0 <= j1 < 8 :
            check = 0
            for i2, j2 in x :
                if i2 == i1 and j2 == j1 :
                    check = 1
            if check == 1 :
                return False
            i1 += 1
            j1 += 1
    
    for i, j in x :
        i1 = i - 1
        j1 = j + 1
        while 0 <= i1 < 8 and 0 <= j1 < 8 :
            check = 0
            for i2, j2 in x :
                if i2 == i1 and j2 == j1 :
                    check = 1
            if check == 1 :
                return False
            i1 -= 1
            j1 += 1

    for i, j in x :
        i1 = i + 1
        j1 = j - 1
        while 0 <= i1 < 8 and 0 <= j1 < 8 :
            check = 0
            for i2, j2 in x :
                if i2 == i1 and j2 == j1 :
                    check = 1
            if check == 1 :
                return False
            i1 += 1
            j1 -= 1

    for i, j in x :
        i1 = i - 1
        j1 = j - 1
        while 0 <= i1 < 8 and 0 <= j1 < 8 :
            check = 0
            for i2, j2 in x :
                if i2 == i1 and j2 == j1 :
                    check = 1
            if check == 1 :
                return False
            i1 -= 1
            j1 -= 1
    
    return True

# initializes the valid positions on the board (inititally all are valid)
def initialize() :
    res = []
    for i in range(8) :
        for j in range(8) :
            res.append([i,j])
    return res

# updates the valid postions from parent state to new state
def update_valid_positions(valid_positions, new_queen) :
    res = []
    new_queen_i = new_queen[0]
    new_queen_j = new_queen[1]
    for x in valid_positions :
        i = x[0]
        j = x[1]
        if i == new_queen_i or j == new_queen_j :
            continue
        if abs(i - new_queen_i) == abs(j - new_queen_j) :
            continue
        res.append([i,j])
    return res

# function for getting index of i, j coordinate in board list
def func(pos) :
    i = pos[0]
    j = pos[1]
    return 8 * i + j

# updates the board from parent state to new state
def update_board(board, new_queen) :
    res = []
    i = 0
    for x in board :
        if i == func(new_queen) :
            res.append(1)
        else :
            res.append(int(x))
        i += 1
    return res

# gives the coordinates of all the queens placed on board from the board list
def board_to_queen_positions(board) :
    res = []
    i = 0
    for x in board :
        if x == 1 :
            tmp = []
            tmp.append(i // 8)
            tmp.append(i % 8)
            res.append(tmp)
        i += 1
    return res

# a star without any heuristic
def a_star(init_state : np.ndarray) :
    all_positions = initialize() 
    open_list = []  # open list containing states
    closed_list = set() # closed list with visited states
    init_list = []
    path = []
    for i in init_state :
        init_list.append(int(i))
    # print(init_list)
    initial_state = State(init_list, 0, 16, None, all_positions, 0)
    heapq.heappush(open_list, initial_state)
    iter = 0
    # print(type(initial_state.board))

    while open_list :
        top = heapq.heappop(open_list)
        # if iter > max_iter :
        #     print("here")
        #     return 0
        iter += 1

        if tuple(map(int, top.board)) in closed_list :
            continue
        closed_list.add(tuple(map(int, top.board)))

        if top.queen_count == 8 :
            queen_positions = board_to_queen_positions(top.board)
            print("Queen positions :", queen_positions)
            print(isValid(np.array(queen_positions)))
            curr = top
            while curr != None :
                path.append(board_to_queen_positions(curr.board))
                curr = curr.parent
            print("Path :", path[::-1])
            print("Performance :")
            return iter

        for i in range(len(top.valid_positions)) :
            new_queen = top.valid_positions[i]
            new_valid_positions = update_valid_positions(top.valid_positions, new_queen)
            new_board = update_board(top.board, new_queen)
            
            if tuple(map(int, new_board)) not in closed_list :
                new_state = State(new_board, (top.queen_count + 1 - 4) ** 2, (top.queen_count + 1 - 4) ** 2, top, new_valid_positions, top.queen_count + 1)
                heapq.heappush(open_list, new_state)
    return 0   

# a star with heuristic h1 : number of valid positions to put the new queen on the board
def a_star1(init_state : np.ndarray) :
    all_positions = initialize() 
    open_list = []
    closed_list = set()
    init_list = []
    path = []
    for i in init_state :
        init_list.append(int(i))
    # print(init_list)
    initial_state = State(init_list, 64, 16, None, all_positions, 0)
    heapq.heappush(open_list, initial_state)
    iter = 0
    # print(type(initial_state.board))

    while open_list :
        top = heapq.heappop(open_list)
        # if iter > max_iter :
        #     print("here")
        #     return 0
        iter += 1

        if tuple(map(int, top.board)) in closed_list :
            continue
        closed_list.add(tuple(map(int, top.board)))

        if top.queen_count == 8 :
            queen_positions = board_to_queen_positions(top.board)
            print("Queen positions :", queen_positions)
            print(isValid(np.array(queen_positions)))
            curr = top
            while curr != None :
                path.append(board_to_queen_positions(curr.board))
                curr = curr.parent
            print("Path: ", path[::-1])
            print("Performance: ")
            return iter

        for i in range(len(top.valid_positions)) :
            new_queen = top.valid_positions[i]
            new_valid_positions = update_valid_positions(top.valid_positions, new_queen)
            new_board = update_board(top.board, new_queen)
            
            if tuple(map(int, new_board)) not in closed_list :
                new_state = State(new_board, (top.queen_count + 1 - 4) ** 2 + len(new_valid_positions), (top.queen_count + 1 - 4) ** 2, top, new_valid_positions, top.queen_count + 1)
                heapq.heappush(open_list, new_state)
    return 0 

# a star with heuristic h2 : (1 / number of valid positions to put the new queen on the board)
def a_star2(init_state : np.ndarray) :
    all_positions = initialize() 
    open_list = []
    closed_list = set()
    init_list = []
    path = []
    for i in init_state :
        init_list.append(int(i))
    # print(init_list)
    initial_state = State(init_list, (1 / 64), 16, None, all_positions, 0)
    heapq.heappush(open_list, initial_state)
    iter = 0
    # print(type(initial_state.board))

    while open_list :
        top = heapq.heappop(open_list)
        # if iter > max_iter :
        #     print("here")
        #     return 0
        iter += 1

        if tuple(map(int, top.board)) in closed_list :
            continue
        closed_list.add(tuple(map(int, top.board)))

        if top.queen_count == 8 :
            queen_positions = board_to_queen_positions(top.board)
            print("Queen positions :", queen_positions)
            print(isValid(np.array(queen_positions)))
            curr = top
            while curr != None :
                path.append(board_to_queen_positions(curr.board))
                curr = curr.parent
            print("Path :", path[::-1])
            print("Performance: ")
            return iter

        for i in range(len(top.valid_positions)) :
            new_queen = top.valid_positions[i]
            new_valid_positions = update_valid_positions(top.valid_positions, new_queen)
            new_board = update_board(top.board, new_queen)
            
            if tuple(map(int, new_board)) not in closed_list :
                plus = 0
                if(len(new_valid_positions) == 0) :
                    h_score = 1
                else :
                    h_score = (1 / len(new_valid_positions))
                new_state = State(new_board, (top.queen_count + 1 - 4) ** 2 + h_score, (top.queen_count + 1 - 4) ** 2, top, new_valid_positions, top.queen_count + 1)
                heapq.heappush(open_list, new_state)
    return 0 

# testcase
init_state = np.zeros(64).astype(int)
t1 = a_star(init_state)
print(t1)
t2 = a_star1(init_state)
print(t2)
t3 = a_star2(init_state)
print(t3)

# (ii), (iii), (iv), (v), (vi) part
# operator : add queen on one of the valid_positions
# g-function : (no. of queens on the board - 4) ** 2
# cost function(f_score) : g + h, h is heuristic (0 or h1 : number of valid positions or h2 : (1 / number of valid positions))
# for h = 0, performance = 261517 
# for h = h1, performance = 969
# for h = h2, performance = 322334