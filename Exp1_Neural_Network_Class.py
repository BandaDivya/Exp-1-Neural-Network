#!/usr/bin/env python
# coding: utf-8

# In[3]:


# Cell 1: Install and import NumPy
get_ipython().run_line_magic('pip', 'install numpy')
import numpy as np

# Cell 2: Define the NeuralNetwork class
class NeuralNetwork:
    def __init__(self, sizes):
        # Ensure the network has at least an input layer and an output layer
        if len(sizes) < 2:
            raise ValueError("give at least 2 layer sizes")

        # Set a random seed so you get the exact same random weights every time you run it
        np.random.seed(0)

        self.W = []  # List to store weight matrices for each layer connection
        self.b = []  # List to store bias vectors for each layer

        # Loop through pairs of adjacent layers (e.g., (2, 3), then (3, 1))
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            # He normal initialization: scales random weights by sqrt(2 / n_in) to prevent vanishing/exploding gradients
            self.W.append(np.random.randn(n_in, n_out) * np.sqrt(2 / n_in))

            # Initialize biases as a 1 x n_out row vector of zeros
            self.b.append(np.zeros((1, n_out)))

    def summary(self):
        # Print the shape and values of weights and biases for every layer
        for i in range(len(self.W)):
            print(f"Layer {i+1}: Weights shape {self.W[i].shape}, Biases shape {self.b[i].shape}")
            print("Weights:\n", self.W[i])
            print("Biases:\n", self.b[i], "\n")

# Cell 3: Create an instance (2 inputs -> 3 hidden -> 1 output) and view the summary
nn = NeuralNetwork([2, 3, 1])
nn.summary()


# In[ ]:





# In[ ]:





# In[4]:


# Import the NumPy library for matrix operations and random number generation
import numpy as np

# ==========================================
# Part 1: Building the Network Class
# ==========================================

# Define a blueprint (class) to bundle the neural network's weights and biases
class NeuralNetwork:

    # Constructor method: runs automatically when a new NeuralNetwork object is created
    # Takes the number of neurons in each layer as arguments
    def __init__(self, input_neurons, hidden_neurons, output_neurons):

        # --- Initialize Weights Randomly ---
        # np.random.randn generates random numbers from a standard normal distribution (mean = 0, std = 1).
        # Random initialization breaks symmetry so neurons learn different features during training.

        # W1 connects Input Layer -> Hidden Layer
        # Matrix shape: (input_neurons x hidden_neurons)
        self.W1 = np.random.randn(input_neurons, hidden_neurons)

        # W2 connects Hidden Layer -> Output Layer
        # Matrix shape: (hidden_neurons x output_neurons)
        self.W2 = np.random.randn(hidden_neurons, output_neurons)

        # --- Initialize Biases with Zeros ---
        # Biases shift the activation function output to help the model fit the data better.
        # Double parentheses ((1, n)) pass a tuple defining a 2D row vector shape.

        # b1 stores one bias per hidden neuron -> Matrix shape: (1 x hidden_neurons)
        self.b1 = np.zeros((1, hidden_neurons))

        # b2 stores one bias per output neuron -> Matrix shape: (1 x output_neurons)
        self.b2 = np.zeros((1, output_neurons))


# ==========================================
# Part 2: Creating the Object and Printing
# ==========================================

# Instantiate (create) a neural network object with a specific architecture:
# 2 input neurons, 3 hidden neurons, and 1 output neuron
nn = NeuralNetwork(2, 3, 1)

# Display the initialized weights and biases
# Note: '\n' adds a blank line before the text for cleaner console output

print("Weights between Input and Hidden Layer:")
print(nn.W1)  # Prints a 2x3 matrix of random numbers

print("\nBiases of Hidden Layer:")
print(nn.b1)  # Prints a 1x3 matrix of zeros: [[0. 0. 0.]]

print("\nWeights between Hidden and Output Layer:")
print(nn.W2)  # Prints a 3x1 matrix of random numbers

print("\nBiases of Output Layer:")
print(nn.b2)  # Prints a 1x1 matrix of zero: [[0.]]

