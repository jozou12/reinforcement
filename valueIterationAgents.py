# valueIterationAgents.py
# -----------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


import mdp, util

from learningAgents import ValueEstimationAgent

class ValueIterationAgent(ValueEstimationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A ValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp: mdp.MarkovDecisionProcess, discount = 0.9, iterations = 100):
        """
          Your value iteration agent should take an mdp on
          construction, run the indicated number of iterations
          and then act according to the resulting policy.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state, action, nextState)
              mdp.isTerminal(state)
        """
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter() # A Counter is a dict with default 0
        self.runValueIteration()

    def runValueIteration(self):
        """
          Run the value iteration algorithm. Note that in standard
          value iteration, V_k+1(...) depends on V_k(...)'s.
        """
        "*** YOUR CODE HERE ***"
        all_states = self.mdp.getStates() # getting all states in MDP
        total_iterations = self.iterations # getting the total number of iterations 

        # going through the total iterations 
        for i in range(total_iterations): 
            new_values = util.Counter() # storing all the new state values 

            # going through each state in MDP 
            for state in all_states: 
                is_terminal = self.mdp.isTerminal(state) # checking if the current state is a terminal state 

                if is_terminal: 
                    new_values[state] = 0 # if it is a terminal state then the value would be 0 
                else:  
                    best_action = self.computeActionFromValues(state) # getting the best action for the current state 
                    
                    # checking if there is no best action (no legal move)
                    if best_action is None: 
                        new_values[state] = 0 # setting the value to 0 if there are no legal moves
                    else: 
                        best_q_value = self.computeQValueFromValues(state, best_action) # calculating the q_value of the best action 
                        new_values[state] = best_q_value # storing the new value of the current state 

            self.values = new_values # updating the state values after completing the entire iteration 

    def getValue(self, state):
        """
          Return the value of the state (computed in __init__).
        """
        return self.values[state]

    def computeQValueFromValues(self, state, action):
        """
          Compute the Q-value of action in state from the
          value function stored in self.values.
        """
        q_value = 0 # storing the q_value
        all_transitions_probs = self.mdp.getTransitionStatesAndProbs(state, action) # getting all possible next transition states and probabilites
        
        # going through all the transition states and probabilities 
        for next_state, probability in all_transitions_probs: 
            reward = self.mdp.getReward(state, action, next_state) # getting the reward for going to the next state 
            next_value = self.values[next_state] # getting the current value of the next state 
            discounted_value = self.discount * next_value # getting the discounted value by applying the discount factor 
            total_value = reward + discounted_value # adding the reward and discounted future value
            expected_value = probability * total_value # multiplying total value by the probability of the transition 
            q_value += expected_value # updating the overall q_value

        return q_value

    def computeActionFromValues(self, state):
        """
          The policy is the best action in the given state
          according to the values currently stored in self.values.

          You may break ties any way you see fit.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return None.
        """
        possible_actions = self.mdp.getPossibleActions(state) # getting all the possible actions for the current state 
        total_possible_actions = len(possible_actions) # getting the total number of possible actions 
        
        # checking if there are any possible/legal actions 
        if total_possible_actions == 0: 
            return None

        best_action = None # initializing the best action  
        best_q_value = float('-inf') # initializing the best q value 

        # going through all possible actions 
        for action in possible_actions: 
            current_q_value = self.computeQValueFromValues(state, action) # calculating the q value of the current action 
            
            # checking if the current action has a higher q_value
            if best_q_value < current_q_value: 
                best_q_value = current_q_value # updating best q_value to the higher q_value
                best_action = action # updating the best action so far
        
        return best_action # returning the action that has the best q_value

    def getPolicy(self, state):
        return self.computeActionFromValues(state)

    def getAction(self, state):
        "Returns the policy at the state (no exploration)."
        return self.computeActionFromValues(state)

    def getQValue(self, state, action):
        return self.computeQValueFromValues(state, action)
