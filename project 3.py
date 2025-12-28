import random

# ==========================================
# 1. Project Parameters (Exactly as per PDF)
# ==========================================
GRID_SIZE = 2
LOCATIONS = [(0,0), (0,1), (1,0), (1,1)]

# Actions: N, S, E, W, PICK, DROP [cite: 65]
ACTIONS = ['PICK', 'DROP', 'N', 'S', 'E', 'W']

# Rewards [cite: 58, 60, 73, 74]
REWARD_MOVE = -1           # Cost per move
REWARD_DROP = 10           # Delivery reward (Exact value from PDF)
REWARD_WRONG_ACTION = -5   # Illegal action penalty (Exact value from PDF)
GAMMA = 0.9                # Assumed parameter 

def get_all_states():
    """
    State = (taxi_row, taxi_col, passenger_status)
    Total states < 36 [cite: 63]
    """
    states = []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            # 0: None
            # 1-4: Waiting at loc i
            # 5-8: In taxi to loc j
            for status in range(9):
                states.append((r, c, status))
    return states

def is_in_taxi(status):
    return status >= 5

def get_dest_from_status(status):
    if status < 5: return None
    return LOCATIONS[status - 5]

# ==========================================
# 2. Transition Model (T)
# ==========================================

def get_transitions(state, action):
    """
    Returns list of (probability, next_state, reward).
    Logic follows [cite: 67, 68, 69]
    """
    taxi_r, taxi_c, status = state
    transitions = []
    
    # --- A. Movement (N, S, E, W) ---
    # "Movement deterministic to adjacent cells" [cite: 67]
    if action in ['N', 'S', 'E', 'W']:
        new_r, new_c = taxi_r, taxi_c
        if action == 'N': new_r = max(0, taxi_r - 1)
        if action == 'S': new_r = min(GRID_SIZE - 1, taxi_r + 1)
        if action == 'E': new_c = min(GRID_SIZE - 1, taxi_c + 1)
        if action == 'W': new_c = max(0, taxi_c - 1)
        
        # Deterministic transition, Cost = -1
        transitions.append((1.0, (new_r, new_c, status), REWARD_MOVE))

    # --- B. PICK Action ---
    elif action == 'PICK':
        current_loc_index = -1
        if (taxi_r, taxi_c) in LOCATIONS:
            current_loc_index = LOCATIONS.index((taxi_r, taxi_c))
            
        # "PICK only succeeds if passenger waiting at taxi location" [cite: 65]
        if status == current_loc_index + 1:
            # "Passenger moves to in_taxi_to_dest" [cite: 68]
            # Since origin != dest, we distribute prob equally among other locations
            possible_dests = [i for i in range(4) if i != current_loc_index]
            prob = 1.0 / len(possible_dests)
            
            for dest_idx in possible_dests:
                new_status = 5 + dest_idx
                # Reward is 0 for pickup itself, but we count the step cost (-1)
                transitions.append((prob, (taxi_r, taxi_c, new_status), REWARD_MOVE))
        else:
            # Illegal PICK
            transitions.append((1.0, state, REWARD_WRONG_ACTION))

    # --- C. DROP Action ---
    elif action == 'DROP':
        # "DROP only valid if in taxi at destination" [cite: 65]
        if is_in_taxi(status):
            dest_loc = get_dest_from_status(status)
            if (taxi_r, taxi_c) == dest_loc:
                # "Passenger removed (state back to none)" [cite: 69]
                # Reward = +10 [cite: 73]
                transitions.append((1.0, (taxi_r, taxi_c, 0), REWARD_DROP))
            else:
                transitions.append((1.0, state, REWARD_WRONG_ACTION))
        else:
            transitions.append((1.0, state, REWARD_WRONG_ACTION))
            
    return transitions

# ==========================================
# 3. Solver: Value Iteration
# ==========================================
def solve_mdp():
    states = get_all_states()
    V = {s: 0 for s in states}
    Policy = {s: 'N' for s in states}
    
    print("Starting Value Iteration...")
    
    for i in range(100):
        delta = 0
        for s in states:
            old_v = V[s]
            best_action_value = -float('inf')
            best_action = None
            
            for a in ACTIONS:
                # Bellman Equation
                transitions = get_transitions(s, a)
                action_value = 0
                for prob, next_s, r in transitions:
                    action_value += prob * (r + GAMMA * V[next_s])
                
                if action_value > best_action_value:
                    best_action_value = action_value
                    best_action = a
            
            V[s] = best_action_value
            Policy[s] = best_action
            delta = max(delta, abs(old_v - V[s]))
            
        if delta < 0.001:
            print(f"Converged after {i} iterations.")
            break
    return Policy

# ==========================================
# 4. Simulation / Test
# ==========================================
def play_game(policy):
    # Goal: "Minimizes steps to handle the request" 
    # بدل الأرقام الثابتة، نختار أماكن عشوائية
  #   taxi_pos = random.choice(LOCATIONS)
 #    passenger_loc = random.choice(LOCATIONS)
# نضمن ان الراكب مش في نفس مكان التاكسي (اختياري)
#while passenger_loc == taxi_pos:
 #   passenger_loc = random.choice(LOCATIONS)
    
# ونختار وجهة عشوائية غير مكان الراكب
#passenger_dest = random.choice(LOCATIONS)
#while passenger_dest == passenger_loc:
#    passenger_dest = random.choice(LOCATIONS)     


    
    # Scenario: Taxi at (0,0), Passenger at (0,1) going to (1,0)
    
    taxi_pos = (0,0)
    passenger_loc = (0,1)  # Index 1
    passenger_dest = (1,0) # Index 2
    
    # Initial State: Passenger waiting at (0,1) -> Status = 2
    current_state = (taxi_pos[0], taxi_pos[1], 2)
    
    print("\n--- Simulation (One Request) ---")
    print(f"Taxi Start: {taxi_pos}, Passenger At: {passenger_loc}, Dest: {passenger_dest}")

    for step in range(20):
        r, c, status = current_state
        action = policy[current_state]
        
        status_str = "Waiting" if status < 5 else "In Taxi"
        if status == 0: status_str = "Done"
        
        print(f"Step {step}: Loc={(r,c)}, {status_str} -> Action: {action}")
        
        if action == 'DROP' and status == 7: # 7 = In taxi to (1,0)
            if (r,c) == get_dest_from_status(status):
                print(f">>> Delivered! Reward: {REWARD_DROP}")
                break

        # Execute Transition
        if action == 'PICK' and (r,c) == passenger_loc:
            # Force logic for this specific scenario
            current_state = (r, c, 7) # 7 means in taxi to (1,0)
            print(">>> Picked up passenger.")
        else:
            transitions = get_transitions(current_state, action)
            _, next_s, _ = transitions[0] # Deterministic move
            current_state = next_s

if __name__ == "__main__":
    policy = solve_mdp()
    play_game(policy)