# multiAgents.py
# --------------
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

from util import manhattanDistance
from game import Directions
import random, util
import sys
from game import Agent
from smartGhosts import getSmartGhost

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """

    def getAction(self, gameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        "*** YOUR CODE HERE ***"
        ghostpos = successorGameState.getGhostPosition(1)
        ghostdis = util.manhattanDistance(ghostpos, newPos)
        score = successorGameState.getScore()
        foods = newFood.asList()
        capsules = currentGameState.getCapsules()
        
        shortestDistance = 1000
        for food in foods:
            distance = util.manhattanDistance(food, newPos)
            if distance < shortestDistance:
                shortestDistance = distance
        score += max(ghostdis, 3)
        if len(foods) < len(currentGameState.getFood().asList()):
            score += 100
        score += 100 / shortestDistance
        if newPos in capsules:
            score += 200
        if action == Directions.STOP:
            score -= 10
        return score

def scoreEvaluationFunction(currentGameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState):
        return self.minimax(gameState, 0, self.depth)[1]

    def maxValue(self, gameState, agentIndex, depth):
        if depth == 0 or gameState.isWin() or gameState.isLose():
            return self.evaluationFunction(gameState), None
        bestValue = float('-inf')
        bestAction = None
        for action in gameState.getLegalActions(agentIndex):
            value, _ = self.minimax(gameState.generateSuccessor(agentIndex, action), (agentIndex + 1) % gameState.getNumAgents(), depth - (agentIndex + 1) // gameState.getNumAgents())
            if value > bestValue:
                bestValue = value
                bestAction = action
        return bestValue, bestAction

    def minValue(self, gameState, agentIndex, depth):
        if depth == 0 or gameState.isWin() or gameState.isLose():
            return self.evaluationFunction(gameState), None
        bestValue = float('inf')
        bestAction = None
        for action in gameState.getLegalActions(agentIndex):
            value, _ = self.minimax(gameState.generateSuccessor(agentIndex, action), (agentIndex + 1) % gameState.getNumAgents(), depth - (agentIndex + 1) // gameState.getNumAgents())
            if value < bestValue:
                bestValue = value
                bestAction = action
        return bestValue, bestAction

    def minimax(self, gameState, agentIndex, depth):
        if depth == 0 or gameState.isWin() or gameState.isLose():
            return self.evaluationFunction(gameState), None
        numAgents = gameState.getNumAgents()
        nextAgent = (agentIndex + 1) % numAgents
        nextDepth = depth - 1 if nextAgent == 0 else depth
        if agentIndex == 0:  # Pacman (Max)
            return self.maxValue(gameState, agentIndex, nextDepth)
        else:  # Ghost (Min)
            return self.minValue(gameState, agentIndex, nextDepth)

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** YOUR CODE HERE ***"
        return self.minimax(gameState, 0, self.depth)[1]

    def maxValue(self, gameState, agentIndex, depth, alpha, beta):
        if depth == 0 or gameState.isWin() or gameState.isLose():
            return self.evaluationFunction(gameState), None
        bestValue = float('-inf')
        bestAction = None
        for action in gameState.getLegalActions(agentIndex):
            value, _ = self.minimax(gameState.generateSuccessor(agentIndex, action), (agentIndex + 1) % gameState.getNumAgents(), depth - (agentIndex + 1) // gameState.getNumAgents(), alpha, beta)
            if value > bestValue:
                bestValue = value
                bestAction = action
            if bestValue > beta:
                return bestValue, bestAction
            alpha = max(alpha, bestValue)
        return bestValue, bestAction

    def minValue(self, gameState, agentIndex, depth, alpha, beta):
        if depth == 0 or gameState.isWin() or gameState.isLose():
            return self.evaluationFunction(gameState), None
        bestValue = float('inf')
        bestAction = None
        for action in gameState.getLegalActions(agentIndex):
            value, _ = self.minimax(gameState.generateSuccessor(agentIndex, action), (agentIndex + 1) % gameState.getNumAgents(), depth - (agentIndex + 1) // gameState.getNumAgents(), alpha, beta)
            if value < bestValue:
                bestValue = value
                bestAction = action
            if bestValue < alpha:
                return bestValue, bestAction
            beta = min(beta, bestValue)
        return bestValue, bestAction

    def minimax(self, gameState, agentIndex, depth, alpha = -999999, beta = 999999):
        if gameState.isWin() or gameState.isLose() or depth == 0:
            return self.evaluationFunction(gameState), "Stop"
        
        agentsNum = gameState.getNumAgents()
        agentIndex %= agentsNum
        if agentIndex == agentsNum - 1:
            depth -= 1

        if agentIndex == 0:
            return self.maxValue(gameState, agentIndex, depth, alpha, beta)
        else:
            return self.minValue(gameState, agentIndex, depth, alpha, beta)

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** YOUR CODE HERE ***"
        return self.Expectimax(gameState, 0, self.depth)[1]

    def maxValue(self, gameState, agentIndex, depth):
        if depth == 0 or gameState.isWin() or gameState.isLose():
            return self.evaluationFunction(gameState), None
        bestValue = float('-inf')
        bestAction = None
        for action in gameState.getLegalActions(agentIndex):
            value, _ = self.Expectimax(gameState.generateSuccessor(agentIndex, action), (agentIndex + 1) % gameState.getNumAgents(), depth - (agentIndex + 1) // gameState.getNumAgents())
            if value > bestValue:
                bestValue = value
                bestAction = action
        return bestValue, bestAction

    def minValue(self, gameState, agentIndex, depth):
        if depth == 0 or gameState.isWin() or gameState.isLose():
            return self.evaluationFunction(gameState), None
        total = 0
        legalActions = gameState.getLegalActions(agentIndex)
        if not legalActions:
            return self.evaluationFunction(gameState), None
        for action in legalActions:
            value, _ = self.Expectimax(gameState.generateSuccessor(agentIndex, action), (agentIndex + 1) % gameState.getNumAgents(), depth - (agentIndex + 1) // gameState.getNumAgents())
            total += value
        return total / len(legalActions), None

    def Expectimax(self, gameState, agentIndex, depth):
        if gameState.isWin() or gameState.isLose() or depth == 0:
            return self.evaluationFunction(gameState), "Stop"
        
        agentsNum = gameState.getNumAgents()
        agentIndex %= agentsNum
        if agentIndex == agentsNum - 1:
            depth -= 1

        if agentIndex == 0:
            return self.maxValue(gameState, agentIndex, depth)
        else:
            return self.minValue(gameState, agentIndex, depth)

def betterEvaluationFunction(currentGameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>
    """
    "*** YOUR CODE HERE ***"
    #pacman
    pos = currentGameState.getPacmanPosition()
    #food
    foodList = currentGameState.getFood().asList()
    #ghost
    ghostPos = currentGameState.getGhostPosition(1)
    ghostTimer = currentGameState.getGhostStates()[0].scaredTimer
    ghostDis = manhattanDistance(ghostPos, pos)
    #Capsules
    capsules = currentGameState.getCapsules()
    
    #food
    #distance to eat all food.
    foodDis = 99
    for food in foodList:
        foodDis = min(manhattanDistance(pos, food), foodDis)
    foodScore = 530 - len(foodList) * 10 - foodDis
    
    #ghost
    if ghostTimer > 0:
        ghostScore = max(70 - ghostDis, 62) 
    else:
        ghostScore = -max(70 - ghostDis, 63)

    #Capsules
    capDis = 99
    for c in capsules:
        capDis = min(manhattanDistance(pos, c), capDis)
    capScore = 160 - len(capsules) * 80 - capDis
    score = currentGameState.getScore() + foodScore + ghostScore + capScore

    return score

def createTeam(firstIndex, secondIndex, isRed=False, ghostArgs=None):
    return [getSmartGhost(firstIndex), getSmartGhost(secondIndex)]

def manhattanDistance(xy1, xy2):
    "Returns the Manhattan distance between points xy1 and xy2"
    return abs(xy1[0] - xy2[0]) + abs(xy1[1] - xy2[1])

# Abbreviation
better = betterEvaluationFunction