import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

class ClassificationPipeline:
    """
    Two-stage classification pipeline: SVM followed by FFNN.
    
    The SVM classifier determines the likelihood of one class from the rest.
    The FFNN determines probabilities for the remaining two classes.
    """
    
    def __init__(self, svm_target=0):
        """
        Initialize the classification pipeline.
        
        Parameters:
        -----------
        svm_target : int
            Specifies the target class for the SVM (0, 1, or 2).
        """
        # Store the target class for the SVM
        self.svm_target = svm_target
        
        # TODO: Initialize the SVM classifier
        self.svm = SVC(kernel='rbf', C = 1.0, probability = True)
        
        # TODO: Initialize attributes for FFNN
        # You may add additional attributes as needed for your implementation
        if self.svm_target == 0:
            self.p1,self.p2 = 1,2
        elif self.svm_target == 1:
            self.p1,self.p2 = 0,2
        else:
            self.p1,self.p2 = 0,1

        self.num_layers = 3
        self.neurons_per_layer = [4,3,3]
        self.epochs = 100
        self.eta = 1
        self.loss_list = []

        self.biases = [np.zeros((i,1)) for i in self.neurons_per_layer[1:]]
        self.weights = [np.zeros((j,i)) for i,j in zip(self.neurons_per_layer[:-1], self.neurons_per_layer[1:])]
        
        
    def fitSVM(self, X, y):
        """
        Convert the original labels into binary labels and fit the SVM.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Training feature data
        y : numpy.ndarray
            Training labels
        """
        # TODO: Convert labels to binary (1 for target class, 0 for others)
        y_temp = np.zeros(len(y))
        for i in range(len(y)):
            if y[i] == self.svm_target:
                y_temp[i] = 1
        
        # and fit the SVM model
        self.svm.fit(X,y_temp)

        
    def probsSVM(self, X):
        """
        Return the probability estimates from SVM.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Input feature data
            
        Returns:
        --------
        numpy.ndarray
            Probability that each input belongs to the target class
        """
        # TODO: Return probabilities from SVM

        # print(self.svm.predict(X))
        return self.svm.predict_proba(X)[:,-1]

    def softmax(self, X):
        return np.exp(X)/np.sum(np.exp(X),axis =0, keepdims = True)

    def sigmoid(self, X):
        return 1/(1+ np.exp(-X))

    def sigmoid_derivative(self, X):
        return self.sigmoid(X) * (1 - self.sigmoid(X))
    
    def CE_loss(self, y, output):
        return -np.sum(y* np.log(output))

    def forward(self, X):
        """
        Forward propagation through the network.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Input feature data
            
        Returns:
        --------
        numpy.ndarray
            Output probabilities for each class
        """
        # TODO: Implement forward propagation
        activations = [X]
        zs = []
        for i in range(self.num_layers - 1):
            z = np.dot(self.weights[i], activations[-1]) + self.biases[i]
            zs.append(z)
            if i == self.num_layers -2:
                a = self.softmax(z)
            else:
                a = self.sigmoid(z)
            
            activations.append(a)

        return zs, activations
        
    def backward(self, X, y, output):
        """
        Backward propagation to update weights.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Input feature data
        y : numpy.ndarray
            True labels 
        output : numpy.ndarray
            Output from forward propagation
        """
        # TODO: Implement backpropagation
        dx_db = [np.zeros(b.shape) for b in self.biases]
        dx_dw = [np.zeros(w.shape) for w in self.weights]

        zs, activations = self.forward(X)

        delta = activations[-1] - y
        dx_db[-1] = delta
        dx_dw[-1] = np.dot(delta, activations[-2].T)

        for i in range(2, self.num_layers):
            delta = np.dot(self.weights[-i + 1].T, delta) * self.sigmoid_derivative(zs[-i]) 
            dx_db[-i] = delta
            dx_dw[-i] = np.dot(delta, activations[-i-1].T)       

        return dx_dw, dx_db
        
    def fitFFNN(self, X, y):
        """
        Train the FFNN component of the pipeline.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Training feature data
        y : numpy.ndarray
            Training labels
        """
        # TODO: Implement FFNN training with backpropagation
        y_one_hot = np.zeros((X.shape[0], 3))
        y_one_hot[np.arange(X.shape[0]), y] = 1

        for i in range(self.epochs):
            total_dx_db = [np.zeros(b.shape) for b in self.biases]
            total_dx_dw = [np.zeros(w.shape) for w in self.weights]

            for data_x, data_y in zip(X, y_one_hot):

                _, output = self.forward(data_x.reshape(-1,1))
                w_temp, b_temp = self.backward(data_x.reshape(-1,1), data_y.reshape(-1,1), output[-1])

                total_dx_db = [d1 + d2 for d1,d2 in zip(total_dx_db, b_temp)]
                total_dx_dw = [d1 + d2 for d1,d2 in zip(total_dx_dw, w_temp)]
            
            self.weights = [w - (self.eta/X.shape[0])*nw for w, nw in zip(self.weights, total_dx_dw)]
            self.biases = [b - (self.eta/X.shape[0])*nb for b, nb in zip(self.biases, total_dx_db)]

            loss = np.mean([self.CE_loss(datay.reshape(-1,1), self.forward(datax.reshape(-1,1))[1][-1]) for datax, datay in zip(X, y_one_hot)])
            self.loss_list.append(loss)

            # if i % 100 == 0:
            #     print(loss)
        
    def probsFFNN(self, X):
        """
        Return the probability estimates from FFNN.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Input feature data
            
        Returns:
        --------
        numpy.ndarray
            Probability estimates for the two classes other than the target class
        """
        # TODO: Return probabilities from FFNN for the other two classes
        

        prob_list = []
        for data_x in X:
            _, output = self.forward(data_x.reshape(-1,1))
            output = output[-1].flatten()
            prob_list.append([float(output[self.p1]), float(output[self.p2])])

        return prob_list


    def fit(self, X, y):
        """
        Fit both SVM and FFNN components of the pipeline.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Training feature data
        y : numpy.ndarray
            Training labels
        """
        # TODO: Implement pipeline fitting
        # using the fitSVM and fitFFNN functions
        self.fitSVM(X,y)
        self.fitFFNN(X,y)
        
    def predict(self, X):
        """
        Predict class labels for samples in X.
        
        Parameters:
        -----------
        X : numpy.ndarray(one-hot encoded)
            Input feature data
            
        Returns:
        --------
        numpy.ndarray
            Predicted class labels
        """
        # TODO: Implement prediction using both SVM and FFNN
        # Combine the probabilities and determine the final class prediction
        probs_list_FNN = self.probsFFNN(X)
        probs_list_svm = self.probsSVM(X)
        final_list = np.append(probs_list_FNN, probs_list_svm.reshape(-1,1), axis = 1)
        ouput = []
        for probs in final_list:
            index = int(np.argmax(probs))
            if index == 0:
                ouput.append(self.p1)
            elif index == 1:
                ouput.append(self.p2)
            elif index == 2:
                ouput.append(self.svm_target)

        return ouput
        
class StandardNNClassifier:
    """
    Standard Feed-Forward Neural Network classifier for comparison.
    
    This implements a three-class classifier using a neural network.
    """
    
    def __init__(self, input_size=4, output_size=3):
        """
        Initialize the neural network classifier.
        
        Parameters:
        -----------
        input_size : int
            Number of input features
        output_size : int
            Number of output classes
        """
        # TODO: Initialize network architecture and parameters
        self.input_size = input_size
        self.output_size = output_size
        # Add other necessary attributes for your implementation
        self.num_layers = 3
        self.neurons_per_layer = [self.input_size,10,self.output_size]
        self.epochs = 1000
        self.eta = 1
        self.loss_list = []

        self.biases = [np.zeros((i,1)) for i in self.neurons_per_layer[1:]]
        self.weights = [np.zeros((j,i)) for i,j in zip(self.neurons_per_layer[:-1], self.neurons_per_layer[1:])]
        
    
    def softmax(self, X):
        return np.exp(X)/np.sum(np.exp(X),axis =0, keepdims = True)

    def sigmoid(self, X):
        return 1/(1+ np.exp(-X))

    def sigmoid_derivative(self, X):
        return self.sigmoid(X) * (1 - self.sigmoid(X))
    
    def CE_loss(self, y, output):
        return -np.sum(y* np.log(output))

    def forward(self, X):
        """
        Forward propagation through the network.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Input feature data
            
        Returns:
        --------
        numpy.ndarray
            Output probabilities for each class
        """
        # TODO: Implement forward propagation
        activations = [X]
        zs = []
        for i in range(self.num_layers - 1):
            z = np.dot(self.weights[i], activations[-1]) + self.biases[i]
            zs.append(z)
            if i == self.num_layers -2:
                a = self.softmax(z)
            else:
                a = self.sigmoid(z)
            
            activations.append(a)

        return zs, activations
        
    def backward(self, X, y, output):
        """
        Backward propagation to update weights.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Input feature data
        y : numpy.ndarray
            True labels 
        output : numpy.ndarray
            Output from forward propagation
        """
        # TODO: Implement backpropagation
        dx_db = [np.zeros(b.shape) for b in self.biases]
        dx_dw = [np.zeros(w.shape) for w in self.weights]

        zs, activations = self.forward(X)

        delta = activations[-1] - y
        dx_db[-1] = delta
        dx_dw[-1] = np.dot(delta, activations[-2].T)

        for i in range(2, self.num_layers):
            delta = np.dot(self.weights[-i + 1].T, delta) * self.sigmoid_derivative(zs[-i]) 
            dx_db[-i] = delta
            dx_dw[-i] = np.dot(delta, activations[-i-1].T)       

        return dx_dw, dx_db

    def fit(self, X, y):
        """
        Train the neural network using backpropagation.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Training feature data
        y : numpy.ndarray
            Training labels
        """
        # TODO: Implement network training

        y_one_hot = np.zeros((X.shape[0], 3))
        y_one_hot[np.arange(X.shape[0]), y] = 1

        for i in range(self.epochs):
            total_dx_db = [np.zeros(b.shape) for b in self.biases]
            total_dx_dw = [np.zeros(w.shape) for w in self.weights]

            for data_x, data_y in zip(X, y_one_hot):

                _, output = self.forward(data_x.reshape(-1,1))
                w_temp, b_temp = self.backward(data_x.reshape(-1,1), data_y.reshape(-1,1), output[-1])

                total_dx_db = [d1 + d2 for d1,d2 in zip(total_dx_db, b_temp)]
                total_dx_dw = [d1 + d2 for d1,d2 in zip(total_dx_dw, w_temp)]
            
            self.weights = [w - (self.eta/X.shape[0])*nw for w, nw in zip(self.weights, total_dx_dw)]
            self.biases = [b - (self.eta/X.shape[0])*nb for b, nb in zip(self.biases, total_dx_db)]

            loss = np.mean([self.CE_loss(datay.reshape(-1,1), self.forward(datax.reshape(-1,1))[1][-1]) for datax, datay in zip(X, y_one_hot)])
            self.loss_list.append(loss)

            # if i % 100 == 0:
            #     print(loss)
        
    def predict(self, X):
        """
        Predict class labels for samples in X.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Input feature data
            
        Returns:
        --------
        numpy.ndarray
            Predicted class labels
        """
        # TODO: Implement prediction
        y_predicted = []
        for data_x in X:
            _, output = self.forward(data_x.reshape(-1,1))
            index = np.argmax(output[-1].flatten())
            y_predicted.append(int(index))

        # print(y_predicted)
        return y_predicted