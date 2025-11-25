import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import pickle

def load_data(file="data.pkl"):
    def vectorize(j):
        y = np.zeros((10, 1))
        y[j] = 1.0
        return y

    print("loading data...")
    with open(file, 'rb') as f:
        training_data, validation_data, test_data = pickle.load(f, encoding='latin1')
        training_inputs = [np.reshape(x, (784, 1)) for x in training_data[0]]
        training_outputs = [vectorize(y) for y in training_data[1]]
        training_data = list(zip(training_inputs, training_outputs))
        test_inputs = [np.reshape(x, (784, 1)) for x in test_data[0]]
        test_data = list(zip(test_inputs, test_data[1]))
    print("loaded data...")
    return training_data, test_data

data_training, data_test = load_data()
print(data_training[0][1])
X,Y = [],[]
x_val,y_val= [],[]

for input,output in data_training:
    X.append(input.reshape(784,))
    Y.append(output.reshape(10,))

# Print TensorFlow version
print("TensorFlow version:", tf.__version__)

# Define a simple Sequential model
model = models.Sequential([
    layers.Dense(8, activation='relu', input_shape=(784,)),  # First layer with 64 units, ReLU activation, input shape (784,)
    layers.Dense(8, activation='relu'),  # Second layer with 64 units, ReLU activation
    layers.Dense(10, activation='sigmoid')  # Output layer with 10 units, softmax activation
])

# Compile the model
model.compile(optimizer='adam',  # Use Adam optimizer
              loss='categorical_crossentropy',  # Use sparse categorical crossentropy loss
              metrics=['accuracy'])  # Monitor accuracy during training


# Generate some dummy data for training
# Normally, you would load a real dataset here
num_samples = 1000
num_features = 784
num_classes = 10

# Randomly generate training data
X_train = np.random.random((num_samples, num_features))
y_train = np.random.randint(num_classes, size=num_samples)
print(y_train)

# Split the data into training and validation sets
X_val = X_train[:200]
y_val = y_train[:200]
X_train = X_train[200:]
y_train = y_train[200:]

# Train the model
history = model.fit(X_train, Y, epochs=40, batch_size=40)

# Evaluate the model on validation data
# val_loss, val_accuracy = model.evaluate(X_val, y_val)
# print(f"Validation loss: {val_loss}, Validation accuracy: {val_accuracy}")

# # Generate some dummy data for testing
# X_test = np.random.random((10, num_features))
# y_test = np.random.randint(num_classes, size=10)

# # Evaluate the model on test data
# test_loss, test_accuracy = model.evaluate(X_test, y_test)
# print(f"Test loss: {test_loss}, Test accuracy: {test_accuracy}")
