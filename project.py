# assert self.networks[net_id].id == net_id
import numpy as np
from math import e
import matplotlib.pyplot as plt
import tkinter as tk
import ttkbootstrap as ttk


class Population:
    def __init__(
        self,
        bits_per_operand: int,
        signed: bool,
        population_size: int,
        layer_sizes: list,
        elites_chance: float,
    ):

        self.networks: list = []
        self.population_size: int = population_size  # Example: Pop = 100

        self.elite_size: int = int(
            elites_chance * population_size
        )  # Example: Elite = 10
        self.dregs_size: int = (
            population_size - self.elite_size
        )  # Example: Sorry!   # Dreg = 90
        self.species_size: int = (
            self.dregs_size // self.elite_size
        )  # Example: Species = 9
        # self.remainder_size: int =  self.dregs_size % self.species_size     # Remainder = 0 Redundant line as of now

        self.layer_sizes: list = layer_sizes
        self.best_fitnesses: list = []

        for net_id in range(population_size):
            current_network = Network(bits_per_operand, signed, layer_sizes, net_id)
            self.networks.append(current_network)

    def evolve(
        self,
        _generations: int,
        test_data: list,
        mutation_chance,
        mutation_rate,
        print_results: bool = True,
    ):

        # gen_start = 0
        # gen_delta = int(generations/self.population_size)

        for gen in range(_generations):
            unique_weights = set()
            for net in self.networks:
                unique_weights.add(str(net.layers[1].node_weights))
            print(f"Unique genomes: {len(unique_weights)}")

            fitness_data = []
            fitnesses = []
            gens = []

            for network in self.networks:
                fitness_result = network.test_fitness(
                    test_data
                )  # test_fitness should return a tuple (str, id)
                fitness_data.append(fitness_result)
                fitnesses.append(fitness_result[0])
                gens.append(gen)

            plt.scatter(gens[:], fitnesses[:])
            # plt.scatter(gens[:self.elite_size], fitnesses[:self.elite_size])
            # gen_start += gen_delta

            fitness_data.sort(reverse=True)
            sorted_ids = list(fitness_tuple[1] for fitness_tuple in fitness_data)

            elite_ids = sorted_ids[0 : self.elite_size]  # [:-self.elite_size:-1]
            elites = list(self.networks[net_id] for net_id in elite_ids)

            current_elite_rank = 0
            print("Elite size:", len(elites))
            for elite in elites:
                child_min = (
                    self.elite_size + current_elite_rank * self.species_size
                )  # (10 + 0 * 9) = 10, (10 + 1 * 9) = 19, (10 + 2 * 9) = 28
                child_max = (
                    child_min + self.species_size
                )  # (10 + 9) = 19, (19 + 9) = 28, (28 + 9) = 37

                if print_results:
                    print(
                        elite.data(
                            gen, elite.layer_sizes[-1], elites.index(elite), elite.id
                        )
                    )

                for rank in range(child_min, child_max):
                    net_id = fitness_data[rank][1]
                    (
                        self.networks[net_id].inherit(
                            elite, mutation_chance, mutation_rate
                        )
                    )

                current_elite_rank += 1
            print("\n----------\n" * print_results)

            self.best_fitnesses.append(fitness_data[0][0])


class Network:
    def __init__(
        self, bits_per_operand: int, signed: bool, layer_sizes: list, net_id: int
    ):
        self.bits_per_operand: int = bits_per_operand
        self.signed: bool = signed
        self.layer_sizes: list = layer_sizes
        self.id: int = net_id

        # Performance Stats
        self.bit_frequency: np.ndarray
        self.weighted_bit_frequency: np.ndarray
        self.acc: float = 0
        self.rank: int

        self.fitness: float = 0.0

        self.layers: list = self.create_layers(self.layer_sizes)

    def create_layers(self, layer_sizes):

        num_of_layers = len(layer_sizes)
        layers = []

        for layer_level in range(num_of_layers):
            num_of_nodes = layer_sizes[layer_level]
            if layer_level != 0:
                num_of_inputs = layer_sizes[layer_level - 1]
            else:
                num_of_inputs = 0

            layers.append(
                Layer(num_of_nodes, layer_level, num_of_layers, num_of_inputs)
            )
            # if layer_level = 0, is input layer, no weights
            # if layer_level = num_of_layers, is output_layer, special function

        return layers

    def find_layer_output(
        self, layer, layer_input, activation_function, final_activation_function
    ):

        layer_output = []

        for weights in layer.node_weights:
            dot_product = np.dot(layer_input, np.array(weights))
            layer_output.append((dot_product))

        # OPTIMISATION POTENTIAL !!!!!!!
        # layer_output = np.array(layer_output)
        # layer.node_biases = np.array(layer.node_biases)

        layer_output = (np.array(layer_output)) + (np.array(layer.node_biases))
        layer_output = np.array(layer_output)

        """
        !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!  NOTICE  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        
        I AM COMING BACK 14 MONTHS LATER AND HAVE REALISED I SHOULD USE THE ACTIVASION FUNCTION ON ALL LAYERS
        
        if layer.type == "output":
            return final_activation_function(layer_output)

        return activation_function(layer_output)
        """

        # Return after the 14 month change
        if layer.type == "output":
            return final_activation_function(layer_output)

        return activation_function(layer_output)

    def test_fitness(self, test_data: list):

        self.fitness = 0
        num_of_output_bits = self.layer_sizes[-1]
        self.weighted_bit_frequency = np.zeros((1, num_of_output_bits))
        self.bit_frequency = np.zeros((1, num_of_output_bits))
        self.acc = 0

        for test_question in test_data:
            current_inputs = np.concatenate((test_question[0], test_question[1]))
            for layer in self.layers:
                if layer.type != "input":
                    current_inputs = self.find_layer_output(
                        layer,
                        current_inputs,
                        vectorised_rounded_sigmoid,
                        vectorised_rounded_sigmoid,
                    )

            output_guess = current_inputs

            matches = output_guess == test_question[2]
            if (output_guess == test_question[2]).all():  # OPTIMISATION AVAILABLE !!!!!
                self.acc += 1
            self.bit_frequency += matches
            self.bit_percentage = self.bit_frequency / len(test_data)

        self.acc = self.acc / len(test_data)
        self.weighted_bit_frequency = (
            100 * self.bit_percentage / (2 * num_of_output_bits)
        )

        self.fitness = (
            (0.4 * np.sum(self.weighted_bit_frequency)) + (80 * self.acc)
        )  # = np.sum(self.weighted_bit_frequency) + (50 * self.acc) // Old fitness function

        return (float(self.fitness), self.id)

    def inherit(self, other, mutation_chance, mutation_rate):

        layer_amount = len(self.layers)

        for layer in range(layer_amount):
            if layer != 0:  # not input layer
                current_layer = self.layers[layer]
                previous_layer = self.layers[layer - 1]

                node_amount = current_layer.num_of_nodes
                input_amount = previous_layer.num_of_nodes

                # print(f"\nStart{current_layer.node_weights}\n")
                for n in range(node_amount):
                    # print(f"\nStart{current_layer.node_weights}\n")
                    for w in range(input_amount):
                        current_layer.node_weights[n][w] = mutate(
                            other.layers[layer].node_weights[n][w],
                            chance=mutation_chance,
                            strength=mutation_rate,
                        )  # Change to self.

                        current_layer.node_biases[n] = mutate(
                            other.layers[layer].node_biases[n],
                            chance=0.85,
                            strength=0.10,
                        )

                # print(f"\nEnd{current_layer.node_weights}\n")
                # self.layers[layer].node_weights = current_layer.node_weights
                # self.layers[layer].node_biases = current_layer.node_biases

    def data(self, gen, output_layer_size, rank, id):
        # Used to format the performance message each generation
        msg = f"Gen: {gen} | Rank: {rank:03} | ID: {id:03} | Fitness: {round(self.fitness, 4): 04} | Accuracy: {round(100 * self.acc, 2):04}"
        for i in range(output_layer_size):
            msg += f" | bit {i}: {round(100 * self.bit_percentage[0][i], 4):04}"

        return msg


class Layer:
    def __init__(self, num_of_nodes, layer_level, num_of_layers, num_of_inputs):

        if layer_level == 0:
            self.type = "input"
        elif layer_level == num_of_layers - 1:
            self.type = "output"
        else:
            self.type = "hidden"

        self.num_of_nodes = num_of_nodes

        self.node_weights = []
        self.node_biases = []

        if self.type != "input":
            for i in range(num_of_nodes):
                self.node_weights.append(np.random.uniform(-1, 1, num_of_inputs))
                self.node_biases.append(np.random.uniform(-1, 1))


def main():

    # Create Main Window and Title
    window = ttk.Window(themename="darkly")
    window.title("AI Binary Sumator")
    window.geometry("1200x800")

    # Declare types of user input (via entry boxes)
    bits_per_operand = tk.IntVar()
    signed: bool = tk.BooleanVar()

    generations: int = tk.IntVar()
    population_size: int = tk.IntVar()
    elites_chance: float = tk.DoubleVar()
    mutation_chance: float = tk.DoubleVar()  # (No longer) Currently redundant as mutation model doesn't (not) allow for enough variation to let lower m_rates thrive
    mutation_rate: float = tk.DoubleVar()
    layers_sizes: str = tk.StringVar()
    num_of_tests: int = tk.IntVar()

    # Create title at top of program
    header = tk.Label(
        master=window,
        text="Enter Neural Network Population Parameters",
        font="Calibri 42 bold",
    )

    # Create Input Frame
    input_frame = ttk.Frame(master=window)

    # Create entry boxes and labels
    label_gens, entry_gens = setup_input_field(
        "Generations (int)", "calibri 20 bold", input_frame, generations
    )

    label_pop, entry_pop = setup_input_field(
        "Population Size (int)", "calibri 20 bold", input_frame, population_size
    )

    label_bits, entry_bits = setup_input_field(
        "Bits Per Operand (int):", "calibri 20 bold", input_frame, bits_per_operand
    )

    label_tests, entry_tests = setup_input_field(
        "Test Size (int)", "calibri 20 bold", input_frame, num_of_tests
    )

    label_layers, entry_layers = setup_input_field(
        "Hidden Layers Sizes (int list, e.g. '16, 8')",
        "calibri 20 bold",
        input_frame,
        layers_sizes,
    )

    label_mutate_chance, entry_mutate_chance = setup_input_field(
        "Mutation Chance (float 0.00 - 1.00)",
        "calibri 20 bold",
        input_frame,
        mutation_chance,
    )

    label_mutate_str, entry_mutate_str = setup_input_field(
        "Max Mutation Strength (float 0.00+)",
        "calibri 20 bold",
        input_frame,
        mutation_rate,
    )

    label_elite_chance, entry_elite_chance = setup_input_field(
        "Elite Percentage (float 0.00 - 1.00)",
        "calibri 20 bold",
        input_frame,
        elites_chance,
    )

    label_signed, entry_signed = setup_input_field(
        "Signed (bool)", "calibri 20 bold", input_frame, signed
    )

    def evolve_generations():

        # Ensure the user does not enter unexpected values
        try:
            # Check the range of the integer values are valid (accidental decimal numbers are truncated for convenience of user)
            assert int(bits_per_operand.get()) >= 1
            assert int(num_of_tests.get()) >= 1
            bool(signed.get())
            assert int(population_size.get()) >= 1

            # Check the range of the float values are valid
            assert float(mutation_chance.get()) > 0
            assert 0 < mutation_chance.get() <= 1.0
            assert float(mutation_rate.get()) > 0
            assert 0 < elites_chance.get() <= 1.0

            # Ensure the number of elites is at least 1 in any given population size
            assert (elites_chance.get() * population_size.get()) >= 1.0
            # Ensure the user doesn't ask for signed numbers when only allocating one bit per operand
            assert (bits_per_operand.get() == 1) & (signed.get() == 1) == False

            # Check hidden layer list format
            hidden_layers = []

            check_list_str = layers_sizes.get()
            check_list = check_list_str.split(",")

            for layer in check_list:
                layer_val = int(layer)
                if layer_val <= 0:
                    raise ValueError
                hidden_layers.append(layer_val)

        # These allow us to ensure the entered values from the user are both available to be typecast (Value/TclError)
        # and are within expected boundaries
        except (ValueError, AssertionError, tk.TclError):
            print("\n\nInvalid Input Fields")

        else:
            # The simulation can begin once the inputs are validated
            print("Start")

            # Adding two n-bit numbers, means we need 2n bits as input, n+1 bits as output
            input_bit_size = 2 * bits_per_operand.get()
            output_bit_size = bits_per_operand.get() + 1

            # Officially, he input and output layers are not hidden layers,
            # however that has been abstracted from the user, so to them it is hidden
            hidden_layer_sizes = [input_bit_size] + hidden_layers + [output_bit_size]

            test_data = generate_test_data(
                bits_per_operand.get(), num_of_tests.get(), signed.get()
            )

            population = Population(
                bits_per_operand.get(),
                signed.get(),
                population_size.get(),
                hidden_layer_sizes,
                elites_chance.get(),
            )

            population.evolve(
                generations.get(),
                test_data,
                mutation_chance.get(),
                mutation_rate.get(),
                True,
            )

            print("End")

            plt.xlabel("Generations")
            plt.ylabel("Performance out of 100")
            plt.show()

    ###########

    # Create Generate button
    button_gen = ttk.Button(
        master=input_frame, text="Generate", command=evolve_generations
    )

    # Pack components
    header.pack()

    # Displays all the entry boxes on the screen
    packer(
        (label_gens, entry_gens),
        (label_pop, entry_pop),
        (label_bits, entry_bits),
        (label_tests, entry_tests),
        (label_layers, entry_layers),
        (label_mutate_chance, entry_mutate_chance),
        (label_mutate_str, entry_mutate_str),
        (label_elite_chance, entry_elite_chance),
        (label_signed, entry_signed),
    )

    button_gen.pack()

    input_frame.pack(pady=20)

    window.mainloop()


def packer(*widgets):
    # Display widgets with correct margins on interface
    _ = 0
    for widget in widgets:
        if _ % 2 == 0:
            widget[0].pack()
            widget[1].pack(pady=3)
        else:
            widget[0].pack()
            widget[1].pack(pady=3)

        _ += 1


def setup_input_field(name, _font, _master, _text_variable):
    label = ttk.Label(master=_master, text=name, font=_font)
    entry = ttk.Entry(master=_master, textvariable=_text_variable)

    return label, entry


def generate_test_data(bits_per_operand: int, num_of_tests: int, signed: bool):
    # My favourite function
    test_data = []

    output_bits = bits_per_operand + 1

    # My favourite technique
    _max = 2 ** (bits_per_operand - signed) - 1
    _min = signed * (-_max)

    questions = min(num_of_tests, (2 ** (bits_per_operand) - 1) ** 2)

    _ = 0
    while _ < questions:
        operand_a = np.random.randint(_min, _max + 1)
        operand_b = np.random.randint(_min, _max + 1)
        result = operand_a + operand_b

        question = [
            bin_format(operand_a, bits_per_operand, signed),
            bin_format(operand_b, bits_per_operand, signed),
            bin_format(result, output_bits, signed),
        ]

        unique = True
        for existing_question in test_data:
            if (question[0] == existing_question[0]).all():
                if (question[1] == existing_question[1]).all():
                    unique = False
                    break

        if unique:
            test_data.append(question)
            _ += 1

    return test_data


def bin_format(integer: int, bits, signed: bool):
    # Formats binary numbers such that numpy can work with them, while using my implementation of sign magnitude
    binary = bin(integer).replace("0b", "")

    if signed:
        if binary[0] == "-":
            binary = binary.replace("-", "1")
        else:
            binary = "0" + binary

    missing_0s = bits - len(binary)
    binary = (
        signed * binary[0]
        + ("0" * missing_0s)
        + (not signed) * (binary[0])
        + binary[1:]
    )

    bin_form = np.array(list(int(digit) for digit in binary))

    return bin_form


def sigmoid(x):
    limit = 60  # limiting the size of x ensures there's no OverFlowError, as well as needlessly large numbers being used as sigmoid rounds to 1 at 10 dp with a limit of 25
    x = max((min(x, limit)), (-limit))
    return 1 / (1 + (e**-x))


def vectorised_sigmoid(x):
    return np.vectorize(sigmoid)(x)


def rounded_sigmoid(x):
    if x > 0:
        return 1
    else:
        return 0
    # x = max((min(x, limit)),(-limit))
    # return round((1/ (1 + (e ** -x))))


def vectorised_rounded_sigmoid(x):
    return np.vectorize(rounded_sigmoid)(x)


def mutate(x, chance, strength):
    # Each given weight or bias has a chance of increase or decreases by a certain percentage
    if np.random.uniform(0, chance) <= chance:
        delta = np.random.uniform(-strength, strength)
    else:
        delta = 0

    return x * (1 + delta)


if __name__ == "__main__":
    main()
