import numpy as np
import random
import logging
import pickle
import matplotlib.pyplot as plt

logging.basicConfig(format='%(levelname)s - %(asctime)s - %(message)s', datefmt='%d-%b-%y %H:%M:%S',
                    level=logging.INFO)


class NeuralNetwork:

    def __init__(self, num_layers, num_neurons_per_layer_list, seed=400):
        logging.info("Creating a NN with {} layers having {} neurons respectively".format(num_layers,
                                                                                          num_neurons_per_layer_list))
        seed_everything(seed)
        self.seed = seed
        self.num_layers = num_layers
        self.num_neurons_per_layer_list = num_neurons_per_layer_list
        # The following self.weights and self.biases list contains layer-by-layer weights and biases as numpy arrays
        # For example, if we have an input layer with 784 neurons, two hidden layer with 8 neurons, and an output layer
        # with 10 neurons:
        # self.biases = [numpy array (8, 1), numpy array (8, 1), numpy array (10, 1)]
        # self.weights = [numpy array (784, 8), numpy array (8, 8), numpy array (8, 10)]
        self.biases = [np.random.randn(i, 1) for i in num_neurons_per_layer_list[1:]]
        self.weights = [np.random.randn(i, j)
                        for i, j in zip(num_neurons_per_layer_list[:-1], num_neurons_per_layer_list[1:])]
        pass

    @staticmethod
    def sigmoid(z):
        """
        :param z: numpy array (number of neurons, 1)
        :return: numpy array (number of neurons, 1)
        """
        sigmoid_z = np.zeros(z.shape)
        # TODO implement sigmoid
        sigmoid_z = 1/(1+np.exp(-z))
        # TODO implement sigmoid
        return sigmoid_z

    @staticmethod
    def cost_derivative(output_activations, y):
        """
        Derivative of cost w.r.t final activations
        :param output_activations: numpy array (number of neurons in output layer, 1)
        :param y: numpy array (number of neurons in output layer, 1)
        :return: numpy array (number of neurons in output layer, 1)
        """
        derivative_cost = np.zeros(output_activations.shape)
        # TODO calculate Derivative of cost w.r.t final activation
        derivative_cost = output_activations - y
        # TODO calculate Derivative of cost w.r.t final activation
        return derivative_cost

    def cost(self, training_data):
        """ Calculate cost (sum of squared differences) over training data for the current weights and biases
        :param training_data:
        list of 50000 samples, each item of the list is a tuple (x, y)
        x - input numpy array (784, 1)  y - labelled output numpy array (10, 1)
        :return: cost - float
        """
        logging.info("Calcuting costs...")
        cost = 0
        # m = len(training_data)
        # TODO calculate costs
        # calc costs
        for training_set in training_data:
            error = (self.forward_pass(training_set[0]) - training_set[1])**2
            cost = cost + np.sum(error)
        # TODO calculate costs
        cost = cost/2
        logging.info("Calcuting costs complete...")
        return cost

    def sigmoid_derivative(self, z):
        """Derivative of the sigmoid function."""
        derivative_sigmoid = np.zeros(z.shape)
        # TODO calculate derivative of sigmoid function
        derivative_sigmoid = self.sigmoid(z)*(1-self.sigmoid(z))
        # TODO calculate derivative of sigmoid function
        return derivative_sigmoid

    def forward_pass(self, x):
        """
        Perform forward pass and return the output of the NN.
        :param x: numpy array (784, 1)
        :return: numpy array (10, 1)
        """
        nn_output = np.zeros((self.num_neurons_per_layer_list[-1], 1))
        # TODO do a forward pass of the NN and return the final output
        # Here
        x_train = x
        for i in range(self.num_layers-1):
            z = np.matmul(np.transpose(self.weights[i]),x_train) + self.biases[i]
            a = self.sigmoid(z)
            x_train = a
        nn_output = x_train
        # TODO do a forward pass of the NN and return the final output
        return nn_output

    def mini_batch_GD(self, training_data, epochs, mini_batch_size, eta, test_data):
        """ Train the neural network using mini batch gradient descent
        :param training_data: list of tuples, where each tuple is a single labelled data point as follows.
         "(x - numpy array (784, 1), y (10, 1))"
        :param epochs: int
        :param mini_batch_size: int
        :param eta: learning rate float
        :param test_data: test data
        :return: cost_history - list (append cost after every epoch to this list, this will used to reward marks for
        gradient descent update step)
        """
        logging.info("Running mini_batch_GD")
        num_samples = len(training_data)
        costs_history = []
        test_accuract_history = []

        for j in range(epochs):
            random.Random(self.seed).shuffle(training_data)
            mini_batches = [training_data[k:k + mini_batch_size] for k in range(0, num_samples, mini_batch_size)]
            for mini_batch in mini_batches:
                # TODO (1) Compute gradients for every data point in the mini batch using your implemented
                #  "back_propagation" function. Note that the above backward pass is for a single data point.
                
                total_dc_db = [np.zeros(b.shape) for b in self.biases]
                total_dc_dw = [np.zeros(w.shape) for w in self.weights]
                x_train = [mini_batch[i][0].reshape(-1,1) for i in range(len(mini_batch))]
                y_train = [mini_batch[i][1].reshape(-1,1) for i in range(len(mini_batch))]

                for iter in range(len(mini_batch)):
                    x_train_j = x_train[iter]
                    y_train_j = y_train[iter]
                    dc_db,dc_dw = self.back_propagation(x_train_j,y_train_j)

                #  We'll need to calculate this for all examples in a mini batch and then sum the gradients over this
                #  batch to do the gradient update step for all weights and biases.
                    for i in range(len(self.biases)):
                        total_dc_db[i] += dc_db[i]
                        total_dc_dw[i] += dc_dw[i]

                # TODO (2) Update biases and weights using the computed gradients
                for m in range(len(self.weights)):
                    self.weights[m] = self.weights[m] - (eta/mini_batch_size)*total_dc_dw[m]
                    self.biases[m] = self.biases[m] - (eta/mini_batch_size)*total_dc_db[m]
                

            logging.info("After Epoch {}".format(j + 1))
            test_accuract_history.append(self.test_accuracy(test_data))
            cost_curr = self.cost(training_data)
            costs_history.append(cost_curr)
            logging.info("Cost: {}".format(cost_curr))
        return costs_history,test_accuract_history

    def back_propagation(self, x, y):
        """Compute gradients
        :param x: Input to the NN - numpy array (784, 1)
        :param y: Labelled output data - numpy array (10, 1)
        :return: tuple (dC_db, dC_dw) - list of numpy arrays, similar to self.biases and self.weights
        """
        # These list contain layer-by-layer gradients as numpy arrays, similar to self.biases and self.weights
        # For example, if we have an input layer with 784 neurons, two hidden layer with 8 neurons, and an output layer
        # with 10 neurons:
        # dC_db = [numpy array (8, 1), numpy array (8, 1), numpy array (10, 1)]
        # dC_dw = [numpy array (784, 8), numpy array (8, 8), numpy array (8, 10)]
        dC_db = [np.zeros(b.shape) for b in self.biases]
        dC_dw = [np.zeros(w.shape) for w in self.weights]

        # TODO (1) forward pass - calculate layer by layer z's and activations which will be used to calculate gradients
        
        func_z = []
        activation = []
        z = x
        activation.append(x)
        for i in range(self.num_layers-1):
            z = np.matmul(np.transpose(self.weights[i]),z) + self.biases[i]
            a = self.sigmoid(z)
            activation.append(a)
            func_z.append(z)
            z = a

        # TODO (2) backward pass - calculate gradients starting with the output layer and then the hidden layers

        dz_dW = np.array([activation[-2].reshape(-1) for j in range(dC_dw[-1].shape[1])]) #dC_dw[-1].shape[1] = 10 so dz_dw dimenstion is 10*8 because A[-2] dimension is (8,1) so reshape function converts it into one d, dim(dz_dw) = 10*8
        midterm = self.cost_derivative(activation[-1],y)*self.sigmoid_derivative(func_z[-1]) #midterm is matrix whose dim is 10*1
        dC_dw[-1] = (midterm*dz_dW).T #dC_dw[-1](last lyer gradient) dimension is (10*1 10*8) then transpose is taken so dimension is 8*10
        dC_db[-1] = midterm

        for j in range(self.num_layers-3,-1,-1):
            midterm = midterm.reshape(1,-1) 
            temp = np.matmul(midterm,self.weights[j+1].T).reshape(-1,1) #dc_da2 then dc_da1
            midterm = temp*(self.sigmoid_derivative(func_z[j]))
            dz_dW = np.array([activation[j].reshape(-1) for i in range(dC_dw[j].shape[1])])
            dC_dw[j] = (midterm*dz_dW).T
            dC_db[j] = midterm

        # TODO (3) Return the graduents in lists dC_db, dC_dw
        return dC_db, dC_dw

    def test_accuracy(self, test_data):
        acc_val = 0
        for x, y in test_data:
            if y == np.argmax(self.forward_pass(x)):
                acc_val += 1
        logging.info("Test accuracy {}".format(round(acc_val / len(test_data) * 100, 2)))
        return round(acc_val / len(test_data) * 100, 2)


def load_data(file="data.pkl"):
    def vectorize(j):
        y = np.zeros((10, 1))
        y[j] = 1.0
        return y

    logging.info("loading data...")
    with open(file, 'rb') as f:
        training_data, validation_data, test_data = pickle.load(f, encoding='latin1')
        training_inputs = [np.reshape(x, (784, 1)) for x in training_data[0]]
        training_outputs = [vectorize(y) for y in training_data[1]]
        training_data = list(zip(training_inputs, training_outputs))
        test_inputs = [np.reshape(x, (784, 1)) for x in test_data[0]]
        test_data = list(zip(test_inputs, test_data[1]))
    logging.info("loaded data...")
    return training_data, test_data


def seed_everything(seed=0):
    np.random.seed(seed)


if __name__ == "__main__":
    data_training, data_test = load_data()
    net = NeuralNetwork(num_layers=4, num_neurons_per_layer_list=[784, 8, 8, 10])
    # print(net.mini_batch_GD(data_training, 40, 40, 1, data_test))
    cost_func,test_accuracy = net.mini_batch_GD(data_training, 40, 40, 1, data_test)
    iteration = np.linspace(1,40,40)
    plt.plot(iteration,cost_func)
    plt.xlabel('no. of iteration')
    plt.ylabel('cost function')
    plt.title("learning curve")
    plt.show()
    plt.plot(iteration,test_accuracy)
    plt.xlabel('no. of iteration')
    plt.ylabel('test_accuracy')
    plt.title("learning curve")
    plt.show()
