v2.3.0

Working

Initially as part of CS50p I produced a program where a neural network is trained add two binary numbers. Starting from a single perceptron node, to generating a population of networks with a variable number of hidden layers.

As of right now, and as of how this projet will be handed in, it will work by reproducing copies of the best performing networks with slights mutations

There are potential plans in the future to change this elite-dreg system into a royalty, upper, and lower classification system with different ways of producing the next generation to better prevent getting stuck in local minima or losing needed variation

However, if this will be done in python using different libraries, or another language is yet to be determined



Elitist Algorithm to Train Neural-Networks to Add Two N-Bit Binary Numbers


# Overview
This project initially started as an experiment to see how well a single neural, in particular, a single perceptron could perform adding two N-bit binary numbers.
Since adding binary numbers, high performance scores were limited to inputs of 4-bits (summing two 2-bit operands).

In order to potentially sum a greater numbers of bits, we instead used a multilayered aproach where, if for example we wanted to sum two 4-bit numbers,
we would create a network object that has an input layer with 8 nodes, each representing a bit, 0 or 1,
with an output layer of 9 nodes, each representing the bits of the answer,
with some amount of hidden layers inbetween

The shape of the neural network object would be determined by this list that's used to initialise the object

layer_sizes = [input_bit_size, 64, 32, output_bit_size]

Doing it like this means increasing, or changing the number of layers/ nodes within a particular layer, is as easy as changing this list,
for example:

layer_sizes = [input_bit_size, 32, 16, 8, 4, 2, output_bit_size]


# Flow of program
In short, the algorithm works like this:

- A population object creates several neural network objects
- And tests their ability to add two n-bit binary numbers

- This testing is performed over several generations
- Where the top x% of elite performers, survive to the next generation
- And replace the bottom (100-x)% of network objects performers with clones of the elites
- With mutations applied to some percentage of the weights and biases of the original elite they're "inheriting" from


- Before generating, we're given the option to include signed numbers
- Meaning that if we want our network to add two 3-bit numbers
- An example imput of 010 111 would represent 2 + -3

- At the end we're shown the performance of every network every generation, using a graph from matplotlib

# My findings
The results I found are as follows:
- While the gradient of the performance is decreasing
- Increasing test size and generations
- Has shown continued improvement despite initially creating concerns of levelling off

- Leading me to believe that given enough time it would approach a perfect score


# Network parameters I allow the user to change
At the start of the program, you are prompted using a tkinter GUI to choose certain network parameters:

- Generations: integer representing the number of generations to simulate
- Population Size: integer representing number of network objects to create
- Bits per operand: integer representing number of bits each operand can take
- Test Size: integer representing number of randomly generated test questions for use testing each network each generation
- Elite Percentage: float representing decimal percentage of population that gets to survive and "reproduce" each generation
- Signed: bool representing whether or not to allow for negative numbers to be included in testing data

# Network parameter I do not allow the user to change
Based on the current model I use to create new network objects there exists one primary problem.
Despite the use of Elitism, which was used as a replacement for a single survivor each generation,
Keeping the top x% of survivors and mutating their clones still leads to reducing variation in the population as generations go by.

This means that I have found it best to allow certain network parameters to remain fairly fixed.

The main two being the chances and strength of weight and bias mutation. For example here we mutate 95% of the weights and biases, at between -15% and +15%.
This is as, with lower rates, variation in the population decreases too rapidly, leading in drastic slow downs of performance growth

current_layer.node_biases[n] = mutate(other.layers[layer].node_biases[n],
                                      chance  = 0.95,
                                      strength = 0.15)

Secondly, is the number of hidden layers, and number of nodes in any particular hidden layers.
I decided on an even 64 node, 32 node, hidden layer arrangement,
As it was enough to allow for the algorithm to take on sufficient complexity needed to solve the problem it is attempting to solve


Simply put, changing these parameters, mainly increasing them, would lead to no significant benefit in performance of the algorithm
Namely, the limiting factor for algorthithm performance, I found throuhg testing, was much more likely to be the number of generations I ran the program for
Followed by the number population size, followed by the testing size, i.e. all things that increase the time requirement of the program
Which is why I made it a priority to make those aspects of the program variable by the user





current bugs:

Low population sizes and certain elite percentages cause:

Start
Exception in Tkinter callback
Traceback (most recent call last):
  File "C:\Users\AdamC\pyver\py312\Lib\tkinter\__init__.py", line 1968, in __call__
    return self.func(*args)
           ^^^^^^^^^^^^^^^^
  File "c:\Users\AdamC\Desktop\Programming\Python Work\CS50p_final_python_project\project.py", line 326, in evolve_generations
    population = Population(bits_per_operand.get(),
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "c:\Users\AdamC\Desktop\Programming\Python Work\CS50p_final_python_project\project.py", line 18, in __init__
    self.species_size: int = self.dregs_size // self.elite_size         # Species = 9
                             ~~~~~~~~~~~~~~~~^^~~~~~~~~~~~~~~~~
ZeroDivisionError: integer division or modulo by zero
Start
Exception in Tkinter callback
Traceback (most recent call last):
  File "C:\Users\AdamC\pyver\py312\Lib\tkinter\__init__.py", line 1968, in __call__
    return self.func(*args)
           ^^^^^^^^^^^^^^^^

I can have a mutation rate greater than 1

At most: 2^(n * 2)
Those with 0:
	- -0 + operand_b (2^n cases)
	- operand_a + -0 (2^n cases)
	- subtract one, as 0 + 0 is double counted

At most - Those with 0 =
	= 2^(2n) - 2(2^n) + 1 # Let 2^n = x
	= x^2 - 2x + 1
	= (x - 1)(x - 1)
	= (2^n - 1)^2


SHOW GENERATE TEST DATA proof