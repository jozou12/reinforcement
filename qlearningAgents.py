# qlearningAgents.py
# ------------------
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


from learningAgents import ReinforcementAgent
import random
import util

class QLearningAgent(ReinforcementAgent):
    """
      Q-Learning Agent
      Functions you should fill in:
        - computeValueFromQValues
        - computeActionFromQValues
        - getQValue
        - update
      Instance variables you have access to
        - self.epsilon (exploration prob)
        - self.alpha (learning rate)
        - self.discount (discount rate)
      Functions you should use
        - self.getLegalActions(state)
          which returns legal actions for a state
    """
    def __init__(self, **args):
        "You can initialize Q-values here..."
        ReinforcementAgent.__init__(self, **args)
        self.q_values = util.Counter() # initializing q-values for each state action pair 

    def getQValue(self, state, action):
        """
          Returns Q(state,action)
          Should return 0.0 if we have never seen a state
          or the Q node value otherwise
        """
        state_action_pair = (state, action) # creating a state action pair 
        q_value = self.q_values[state_action_pair] # getting the q_value of the state action pair 
        return q_value # returning the q_value

    def computeValueFromQValues(self, state):
        """
          Returns max_action Q(state,action)
          where the max is over legal actions.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return a value of 0.0.
        """
        possible_actions = self.getLegalActions(state) # getting all possible legal actions for the current state 
        total_possible_actions = len(possible_actions) # getting the total number of possible actions 

        # checking if there are no legal moves then return 0.0
        if total_possible_actions == 0: 
          return 0.0 

        best_q_value = float('-inf') # initializing the best q_value 

        # going through all the possible actions 
        for action in possible_actions: 
          current_q_value = self.getQValue(state, action) # getting the q_value of the current action 

          # checking if the current action q_value is higher than the best q_value 
          if best_q_value < current_q_value: 
            best_q_value = current_q_value # updating the best q_value found so far 
      
        return best_q_value # returning the max q_value 

    def computeActionFromQValues(self, state):
        """
          Compute the best action to take in a state.  Note that if there
          are no legal actions, which is the case at the terminal state,
          you should return None.
        """
        possible_actions = self.getLegalActions(state) # getting all possible legal actions for the current state 
        total_possible_actions = len(possible_actions) # getting the total number of possible actions 

        # checking if there are no legal moves then return None
        if total_possible_actions == 0: 
            return None 
        
        best_q_value = self.computeValueFromQValues(state)
        best_actions = []

        for action in possible_actions:
            current_q_Value = self.getQValue(state, action)
            # checking if the current action q_value matches the best q_value 
            if current_q_Value >= best_q_value:
                best_actions.append(action) # adding the current action to the list of best actions 
        best_action = random.choice(best_actions) # breaking ties randomly among the best actions 
        return best_action

    def getAction(self, state):
        """Provided action selection for Gridworld and Crawler.

        This helper explores using self.epsilon and otherwise calls your
        computeActionFromQValues implementation. It is not a student task.
        """
        legalActions = self.getLegalActions(state)
        if not legalActions:
            return None
        if util.flipCoin(self.epsilon):
            return random.choice(legalActions)
        return self.computeActionFromQValues(state)

    def update(self, state, action, nextState, reward: float):
        """
          The parent class calls this to observe a
          state = action => nextState and reward transition.
          You should do your Q-Value update here
          NOTE: You should never call this function,
          it will be called on your behalf
        """
        old_q_value = self.getQValue(state,action) # getting the current q_value of the state action pair 
        next_value = self.computeValueFromQValues(nextState) # getting the max q_value of the next state 
        discounted_value = self.discount * next_value # getting the discounted value by applying the discount factor 
        sample = reward + discounted_value # adding the reward and discounted future value 
        new_q_value = (1 - self.alpha) * old_q_value + self.alpha * sample # blending the old q_value and the sample using the learning rate 
        state_action_pair = (state, action) # creating a state action pair 
        self.q_values[state_action_pair] = new_q_value # storing the updated q_value

    def getPolicy(self, state):
        return self.computeActionFromQValues(state)

    def getValue(self, state):
        return self.computeValueFromQValues(state)
