# Elitist Algorithm to Train Neural Networks to Add Two (Optionally) Signed N-Bit Binary Numbers
#### Video Demo: <URL HERE>
#### Description: I use a self-designed evolutionary algorithm to train user-configurable neural networks to sum two binary numbers

## Overview
This project began as an experiment to determine how well a single neuron, specifically a perceptron, could perform the task of adding two n-bit binary numbers.
Since adding binary numbers isn't linearly separable, performance was limited to 4-bit inputs (summing two 2-bit operands).
This algorithm was my best guess at how a neural network would learn.


After a few rewrites, I discovered that to potentially sum a greater number of bits, we instead used a multilayered approach where, if, for example, we wanted to sum two 4-bit numbers, we would create a network object that has an input layer with 8 nodes, each representing a bit, 0 or 1, enough for two 4-bit numbers.
It would also need an output layer of 5 nodes, each representing the bits of the answer, as the sum of two four-digit numbers can have, at most, 5 digits.

Finally, we would need some hidden layers in between. Each layer (apart from the input layer) would need some activation function applied.

At the cost of having rewritten the program several times, I managed to allow the user to use a tkinter GUI to enter virtually every network parameter they would like access to. This includes:
- The number of digits for the input (Bits Per Operand)
- The size of the training data (Test Size)
- The population size of the network objects (Population Size)
- The number of generations to run the simulation (Generations)
- The shape of the hidden layers, i.e how many hidden layers and how many nodes in each layer (Hidden Layers Sizes)
- The chance of a mutation occurring for a particular weight or bias when a low-performing network object inherits from a high performer (Mutation Chance)
- The strength of a mutation, i.e. the percentage change a particular weight or bias can experience when a mutation occurs (Max Mutation Strength)
- The proportion of the population you will keep the same each generation, both to preserve the high-performing weights and biases, and to allow the lower-performing networks to inherit from (Elite Percentage)
- Whether or not the bits are signed, which gives the capacity for both addition and subtraction (Signed)

## Algorithm

So how does the program actually work, and what does it aim to do?

At the start of the program, the user can select a population number. This creates several neural-network object instances with randomised weights and biases. The shape of each network is determined by the number of input bits and the hidden layer shape the user chose.

Already, each of these objects, when provided an input question, will output an answer. If we decide the elite (decimal) percentage to be 0.1, the top 10% of the network objects survive into the next generation, whereas the remaining 90% are distributed equally among those top 10% and inherit the weights and biases of those top 10%, with the chance of a mutation occurring that results in a (typically) small percentage change to particular weights and biases.

This is repeated across several generations, as selected by the user, and as we keep the best performers each generation while injecting variation, we will find the performance to, on average, improve as time goes on.

At the end, we display a graph showing the performance of every single network, every generation.

## Determining Fitness

We already know the top performers are kept each generation, but how is this determined?

We score each network primarily (80%) on how many answers it gets perfectly correct. The remaining 20% is based on how frequently each bit was correct, to allow for more gradual improvements.
Thus, the maximum fitness score is 100.00

## My Raw Findings
The biggest pattern I found was that the overall performance works in steps. There will be a period of little change, then a short period where jumps in performance occur. In an older variant of the algorithm, this would occur roughly every few hundred steps, though this is dependent on the network parameters decided on by the user.

One of the larger surprises was when I tested changing the activation function each layer uses. Initially I used a sigmoid function for the hidden layers, and a rounded sigmoid function for the output layer. Under an older formula for fitness (split evenly between perfect accuracy and bit frequency), several runs showed this network to plateau in the mid to late 40s. When I moved to make all layers use the rounded sigmoid function, performance immediately showed fewer signs of plateauing, and within 1000 generations, the fitness would always be at least in the high 50s and low 60s.

1) The graph displayed at the end also helped me evaluate the latter to be less prone to plateaus, as it visually showed the gradient not reducing nearly as much

2) This was initially surprising as, through rounding, intuitively I thought information would be lost, though having the values rounded to a strict 0 or 1 perhaps may have been better suited to summing binary numbers, particularly in mimicking the binary operations of certain gates

## Program Findings & Potential Improvements
Even when the best performers would reach high levels of accuracy, the graph showed the non-elite members to be much more evenly disbursed in terms of performance below that.

I suspect this is because inheritance does not maintain any of the old weights and biases of the low performers, and as a result it can't save its progress to the next generation as frequently. As a result, if it doesn't become an elite member, and no elite member is overtaken, it once again fully copies an elite member with some mutation.

In (hopefully) less confusing words:
```
If:
(the mutation in one round doesn't result in a low-performing member becoming an elite member)
and
(the current elite members do not change much)

Then:
It hasn't made any progress, and whatever values it currently has will just be overwritten by the next elite member it inherits from
```
The potential solution is to use crossover. The theory is two-fold:

1) it should solve the issue of overriding all progress, as it allows the lower-performing networks to keep some of the weights between rounds
2) it also helps keep variation in the population high (which was a much larger issue in earlier iterations of my program)
In the debugging of this program, there came several points where it would have been helpful to receive some visual representation of each network. Now it has long since been a major issue (as I wrote the vast majority of this program in May/June of 2025), but starting with a network visualiser the next time I perform a project like this would be a cool addition that would also help in performing experiments in these programs.

I mentioned earlier that maintaining variation used to be an issue, which resulted in me opting for larger mutation chances and rates; however, this is less of a problem.

 
#### These next few improvements I am going to combine into one:
As networks approach fitnesses of 60 and above, despite benefiting from high mutation rates and strengths early on, it's very well possible that smaller changes would be better suited for maintaining progress while being stricter about the changes we make. Additionally, it would be useful to pause and continue runs, or extend runs that have ended. Furthermore, we could certainly also use file management to save networks between sessions.

Perhaps a GUI option that combined all of this, with buttons for selecting how many generations to run for, buttons to save a population of networks, being able to pause and change certain parameters like rates of mutation, and some way to record a timeline of all this happening in the background, could be useful for both tracking variables and maximising the performance of your network.

  
An extra feature I added was to allow the user to enter as large a number as they want for test questions, and the program will automatically determine whether to use that number or the maximum number of questions for any given number of input bits. To do so, I had to calculate the number of question combinations that exist for a given number of bits. As this number is different depending on whether or not the numbers are signed, and I didn't want to use an if statement, I spent some time working out a one-line operation to determine this number. A rough version of my working for that is below:

#### At most there will be 2^(n * 2) bits, and I need to remove the cases where negative zeros are included
#### Those with - 0:
- -0 + operand_b (2^n cases)
- operand_a + -0 (2^n cases)
- subtract one, as 0 + 0 is double counted
- In total, 2(2^n) - 1
#### Subtract the the number of cases with zero from the total
```
At most - Those with -0 =
	= 2^(2n) - 2(2^n) + 1 # Let 2^n = x
	= x^2 - 2x + 1
	= (x - 1)(x - 1)
	= (2^n - 1)^2

Total number of variations = (2^n - 1)^2

If there are 2^(2n) = (2^n)^2 unsigned variations
And there are 2^(2n - 1) signed variations

Then let:
	bool signed = 0 or False when unsigned
	bool signed = 1 or True when signed

Then regardless of if the bits are signed or unsigned:
There are 2^(2n - signed)^2 variations
  ```

Previous versions of the program, including the initial perceptron versions, can be found in the branches of this GitHub repository:
https://github.com/AYTechSpace/Evolutionary_neural_net_python


I'd show some data points I found when playing around with the fitness function, though the word count is already quite high. I might add it to the README for v2.4.x or v2.5.x 